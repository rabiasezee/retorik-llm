"""Model arka uçları: Transformers (BF16/FP32 + opsiyonel LoRA), OpenVINO INT4 ve Mock."""

from __future__ import annotations

import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from threading import Lock
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
THINK_PATTERN = re.compile(r"<think>.*?</think>", flags=re.S)


def get_process_memory_mb() -> float:
    """Mevcut sürecin RSS bellek kullanımını MB cinsinden döndürür."""
    if psutil is None:
        return 0.0
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024 * 1024), 1)


def strip_thinking(text: str) -> str:
    """Qwen3 thinking etiketlerini temizler."""
    return THINK_PATTERN.sub("", text).strip()


class BaseBackend(ABC):
    """Tüm model arka uçları için ortak arayüz."""

    backend_type: str = "base"

    def __init__(self, model_id: str, adapter_path: str | None = None, max_input_tokens: int = 3072):
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.max_input_tokens = max_input_tokens
        self._lock = Lock()

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.3,
        top_p: float = 0.85,
        top_k: int = 20,
    ) -> dict[str, Any]:
        """Mesaj geçmişinden yanıt üretir ve performans metrikleriyle döndürür."""

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.4,
        top_p: float = 0.85,
        top_k: int = 20,
    ):
        """Varsayılan akış üretici: tam yanıtı parçalara bölerek aktarır."""
        result = self.generate(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        text = result["text"]
        words = text.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield word + suffix

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """Arka uç durum bilgisini döndürür."""


class TransformersBackend(BaseBackend):
    """PyTorch + Transformers arka ucu (BF16/FP32 + opsiyonel PEFT LoRA adaptörü)."""

    backend_type = "transformers"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        adapter_path: str | None = None,
        dtype_name: str = "bfloat16",
        local_files_only: bool = True,
        merge_lora: bool = False,
        num_threads: int = 2,
        max_input_tokens: int = 3072,
    ):
        super().__init__(model_id=model_id, adapter_path=adapter_path, max_input_tokens=max_input_tokens)
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.dtype_name = dtype_name
        self.adapter_loaded = False
        self.adapter_merged = False

        torch.set_num_threads(max(1, num_threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype_name.lower(), torch.bfloat16)

        model_path = snapshot_download(model_id, local_files_only=local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            local_files_only=local_files_only,
        )

        if adapter_path:
            adapter_dir = Path(adapter_path)
            if not adapter_dir.exists():
                raise FileNotFoundError(f"LoRA adaptör dizini bulunamadı: {adapter_dir}")
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
            self.adapter_loaded = True
            if merge_lora:
                model = model.merge_and_unload()
                self.adapter_merged = True

        self.model = model.eval()

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.3,
        top_p: float = 0.85,
        top_k: int = 20,
    ) -> dict[str, Any]:
        started = time.monotonic()
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_len = int(inputs["input_ids"].shape[1])
        if input_len > self.max_input_tokens:
            raise ValueError(f"Girdi çok uzun ({input_len} token; en fazla {self.max_input_tokens} token).")

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": 1.1,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs.update({"temperature": temperature, "top_p": top_p, "top_k": top_k})

        with self._lock, self._torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        output_ids = outputs[0, input_len:]
        answer = strip_thinking(self.tokenizer.decode(output_ids, skip_special_tokens=True))
        elapsed = round(time.monotonic() - started, 3)
        return {
            "text": answer,
            "elapsed_sec": elapsed,
            "input_tokens": input_len,
            "output_tokens": int(output_ids.shape[0]),
            "memory_mb": get_process_memory_mb(),
        }

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.4,
        top_p: float = 0.85,
        top_k: int = 20,
    ):
        """Transformers TextIteratorStreamer ile gerçek token akışı sağlar."""
        from queue import Empty
        from threading import Event, Thread
        from transformers import StoppingCriteria, TextIteratorStreamer

        class _Cancel(StoppingCriteria):
            def __init__(self, event):
                self.event = event

            def __call__(self, input_ids, scores, **kwargs):
                return self._torch_full(input_ids)

            def _torch_full(self, input_ids):
                return torch_mod.full(
                    (input_ids.shape[0],),
                    self.event.is_set(),
                    dtype=torch_mod.bool,
                    device=input_ids.device,
                )

        torch_mod = self._torch
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_len = int(inputs["input_ids"].shape[1])
        if input_len > self.max_input_tokens:
            raise ValueError(f"Girdi çok uzun ({input_len} token; en fazla {self.max_input_tokens} token).")

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs.update({"temperature": temperature, "top_p": top_p, "top_k": top_k})

        stop_event = Event()
        errors: list[Exception] = []
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120)

        def _produce():
            try:
                with self._lock, torch_mod.inference_mode():
                    self.model.generate(
                        **inputs,
                        **gen_kwargs,
                        streamer=streamer,
                        stopping_criteria=[_Cancel(stop_event)],
                    )
            except Exception as exc:
                errors.append(exc)
                streamer.end()

        worker = Thread(target=_produce, daemon=True)
        worker.start()
        try:
            for chunk in streamer:
                if chunk:
                    yield chunk
            if errors:
                raise errors[0]
        except Empty as exc:
            raise TimeoutError("Modelden zamanında yanıt alınamadı.") from exc
        finally:
            stop_event.set()

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend_type,
            "model": self.model_id,
            "dtype": self.dtype_name,
            "adapter_loaded": self.adapter_loaded,
            "adapter_merged": self.adapter_merged,
            "adapter_path": self.adapter_path,
            "memory_mb": get_process_memory_mb(),
        }


class OpenVINOBackend(BaseBackend):
    """OpenVINO INT4 arka ucu (düşük RAM ve hızlı CPU çıkarımı için)."""

    backend_type = "openvino"

    def __init__(
        self,
        model_dir: str,
        model_id: str = DEFAULT_MODEL,
        device: str = "CPU",
        max_input_tokens: int = 3072,
    ):
        super().__init__(model_id=model_id, adapter_path=None, max_input_tokens=max_input_tokens)
        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(
                f"OpenVINO model dizini bulunamadı: {model_path}. "
                "Önce modeli OpenVINO INT4 formatına dönüştürün (optimum-cli export openvino --weight-format int4)."
            )

        from optimum.intel import OVModelForCausalLM
        from transformers import AutoTokenizer

        self.model_dir = str(model_path)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self.model = OVModelForCausalLM.from_pretrained(
            self.model_dir,
            device=device,
            local_files_only=True,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.3,
        top_p: float = 0.85,
        top_k: int = 20,
    ) -> dict[str, Any]:
        started = time.monotonic()
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_len = int(inputs["input_ids"].shape[1])
        if input_len > self.max_input_tokens:
            raise ValueError(f"Girdi çok uzun ({input_len} token; en fazla {self.max_input_tokens} token).")

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": 1.1,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs.update({"temperature": temperature, "top_p": top_p, "top_k": top_k})

        with self._lock:
            outputs = self.model.generate(**inputs, **gen_kwargs)

        output_ids = outputs[0, input_len:]
        answer = strip_thinking(self.tokenizer.decode(output_ids, skip_special_tokens=True))
        elapsed = round(time.monotonic() - started, 3)
        return {
            "text": answer,
            "elapsed_sec": elapsed,
            "input_tokens": input_len,
            "output_tokens": int(output_ids.shape[0]),
            "memory_mb": get_process_memory_mb(),
        }

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend_type,
            "model": self.model_id,
            "model_dir": self.model_dir,
            "dtype": "int4",
            "device": self.device,
            "adapter_loaded": False,
            "adapter_path": None,
            "memory_mb": get_process_memory_mb(),
        }


class GeminiBackend(BaseBackend):
    """Google Gemini API arka ucu (ücretsiz AI Studio API anahtarı ile hızlı Türkçe çıkarım)."""

    backend_type = "gemini"

    def __init__(
        self,
        api_key: str,
        model_id: str = "gemini-2.5-flash",
        max_input_tokens: int = 3072,
    ):
        super().__init__(model_id=model_id, adapter_path=None, max_input_tokens=max_input_tokens)
        if not api_key or not api_key.strip():
            raise ValueError("Gemini arka ucu için GEMINI_API_KEY ortam değişkeni gereklidir.")
        self.api_key = api_key.strip()

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.3,
        top_p: float = 0.85,
        top_k: int = 20,
    ) -> dict[str, Any]:
        import requests

        started = time.monotonic()
        system_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
        contents = []
        for m in messages:
            role = m.get("role")
            if role == "system":
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": m.get("content", "")}]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_new_tokens,
                "temperature": temperature,
                "topP": top_p,
                "topK": top_k,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:generateContent"
        resp = requests.post(url, params={"key": self.api_key}, json=payload, timeout=60)
        if not resp.ok:
            raise RuntimeError(f"Gemini API hatası ({resp.status_code}): {resp.text[:300]}")

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini API boş yanıt döndürdü.")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        usage = data.get("usageMetadata") or {}
        elapsed = round(time.monotonic() - started, 3)
        return {
            "text": text,
            "elapsed_sec": elapsed,
            "input_tokens": int(usage.get("promptTokenCount", 0)),
            "output_tokens": int(usage.get("candidatesTokenCount", len(text.split()))),
            "memory_mb": get_process_memory_mb(),
        }

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend_type,
            "model": self.model_id,
            "dtype": "cloud-api",
            "adapter_loaded": False,
            "adapter_path": None,
            "memory_mb": get_process_memory_mb(),
        }


class MockBackend(BaseBackend):
    """Test ve modelsiz yerel geliştirme için şeffaf örnek arka uç."""

    backend_type = "mock"

    def __init__(self, model_id: str = DEFAULT_MODEL, adapter_path: str | None = None):
        super().__init__(model_id=model_id, adapter_path=adapter_path)

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.3,
        top_p: float = 0.85,
        top_k: int = 20,
    ) -> dict[str, Any]:
        started = time.monotonic()
        user_messages = [m["content"] for m in messages if m.get("role") == "user"]
        system_messages = [m["content"] for m in messages if m.get("role") == "system"]
        last_user = user_messages[-1] if user_messages else ""
        context_block = "\n".join(system_messages)

        # Kaynak bloğundan [Kaynak N] satırlarını ayıkla
        source_lines = [
            line.strip()
            for line in context_block.splitlines()
            if line.strip().startswith("[Kaynak ")
        ]

        turn_count = len(user_messages)
        parts = []
        if source_lines:
            parts.append("İlgili kaynaklara göre özet değerlendirme:")
            for line in source_lines[:3]:
                parts.append(f"- {line}")
            parts.append(
                "\nNot: Bu yanıt yerel test arka ucu (mock) ile oluşturuldu; "
                "gerçek dil modeli çıktısı için Transformers veya OpenVINO INT4 arka ucunu etkinleştirin."
            )
        else:
            parts.append(
                f"Sorunuz alındı (sohbet turu: {turn_count}): \"{last_user[:160]}\".\n"
                "Bu oturumda eşleşen doğrulanmış bir mevzuat veya belge kaynağı bulunamadı. "
                "Bilinmeyen hukuki bilgileri uydurmamak için ek kaynak veya belge sağlamanız önerilir.\n"
                "Not: Yerel test arka ucu (mock) etkindir."
            )

        text = "\n".join(parts)
        elapsed = round(time.monotonic() - started, 4)
        return {
            "text": text,
            "elapsed_sec": elapsed,
            "input_tokens": sum(len(m.get("content", "").split()) for m in messages),
            "output_tokens": len(text.split()),
            "memory_mb": get_process_memory_mb(),
        }

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend_type,
            "model": self.model_id,
            "dtype": "mock",
            "adapter_loaded": bool(self.adapter_path),
            "adapter_path": self.adapter_path,
            "memory_mb": get_process_memory_mb(),
        }


def create_backend_from_env() -> BaseBackend:
    """Ortam değişkenlerine göre uygun model arka ucunu oluşturur."""
    backend_name = os.environ.get("MODEL_BACKEND", "transformers").strip().lower()
    model_id = os.environ.get("MODEL_NAME", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    adapter_path = os.environ.get("LORA_ADAPTER_PATH", "").strip() or None
    max_input_tokens = int(os.environ.get("MAX_INPUT_TOKENS", "3072"))

    if backend_name == "mock":
        return MockBackend(model_id=model_id, adapter_path=adapter_path)

    if backend_name == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        return GeminiBackend(api_key=api_key, model_id=gemini_model, max_input_tokens=max_input_tokens)

    if backend_name == "openvino":
        model_dir = os.environ.get("OPENVINO_MODEL_DIR", "./models/qwen3-1.7b-ov-int4").strip()
        device = os.environ.get("OPENVINO_DEVICE", "CPU").strip() or "CPU"
        return OpenVINOBackend(
            model_dir=model_dir,
            model_id=model_id,
            device=device,
            max_input_tokens=max_input_tokens,
        )

    dtype_name = os.environ.get("MODEL_DTYPE", "bfloat16").strip()
    local_only = os.environ.get("HF_LOCAL_ONLY", "true").strip().lower() not in {"0", "false", "no"}
    merge_lora = os.environ.get("LORA_MERGE", "false").strip().lower() in {"1", "true", "yes"}
    num_threads = int(os.environ.get("TORCH_NUM_THREADS", "2"))

    return TransformersBackend(
        model_id=model_id,
        adapter_path=adapter_path,
        dtype_name=dtype_name,
        local_files_only=local_only,
        merge_lora=merge_lora,
        num_threads=num_threads,
        max_input_tokens=max_input_tokens,
    )
