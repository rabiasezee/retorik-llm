"""BF16 (Transformers) ve OpenVINO INT4 çıkarım hızı ile RAM tüketimini gerçek ölçümle karşılaştırır.

Not: Model ağırlıkları veya gerekli paketler yerel ortamda yoksa sahte sonuç üretmez;
eksik bileşenleri açıkça raporlar.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.backends import OpenVINOBackend, TransformersBackend, get_process_memory_mb


DEFAULT_PROMPTS = [
    "Türk medeni hukukunda hak ehliyeti ile fiil ehliyeti arasındaki farkı kısaca açıkla.",
    "HMK kapsamında dava şartı ile ilk itiraz arasındaki temel fark nedir?",
]


def measure_backend(backend: Any, prompts: list[str], max_new_tokens: int) -> dict[str, Any]:
    """Verilen arka uç üzerinde gerçek yanıt süresi, token/sn ve RAM ölçümü yapar."""
    results: list[dict[str, Any]] = []
    for prompt in prompts:
        messages = [
            {
                "role": "system",
                "content": "Sen Retorik adlı bir Türkçe hukuk araştırma asistanısın. Kısa ve doğru yanıt ver.",
            },
            {"role": "user", "content": prompt},
        ]
        out = backend.generate(messages, max_new_tokens=max_new_tokens, temperature=0.0)
        elapsed = max(out["elapsed_sec"], 1e-6)
        results.append(
            {
                "soru": prompt,
                "sure_sn": out["elapsed_sec"],
                "cikti_token": out["output_tokens"],
                "token_sn": round(out["output_tokens"] / elapsed, 2),
                "bellek_mb": out["memory_mb"],
            }
        )

    avg_sec = round(sum(r["sure_sn"] for r in results) / len(results), 3)
    avg_tps = round(sum(r["token_sn"] for r in results) / len(results), 2)
    peak_mem = max(r["bellek_mb"] for r in results)
    return {
        "backend": backend.info(),
        "ort_sure_sn": avg_sec,
        "ort_token_sn": avg_tps,
        "tepe_bellek_mb": peak_mem,
        "olcumler": results,
    }


def run_benchmark(
    model_id: str,
    openvino_dir: str,
    adapter_path: str | None = None,
    max_new_tokens: int = 64,
    mode: str = "both",
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "model": model_id,
        "baslangic_bellek_mb": get_process_memory_mb(),
        "sonuclar": {},
    }

    if mode in {"both", "bf16"}:
        t0 = time.monotonic()
        try:
            bf16 = TransformersBackend(
                model_id=model_id,
                adapter_path=adapter_path,
                dtype_name="bfloat16",
                local_files_only=True,
            )
            load_sec = round(time.monotonic() - t0, 2)
            res = measure_backend(bf16, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens)
            res["yukleme_sn"] = load_sec
            report["sonuclar"]["transformers_bf16"] = res
        except Exception as exc:
            report["sonuclar"]["transformers_bf16"] = {
                "durum": "calistirilamadi",
                "neden": str(exc),
                "oneri": "Önce 'pip install -r api/requirements-local.txt' kurun ve Qwen/Qwen3-1.7B ağırlıklarını indirin.",
            }

    if mode in {"both", "openvino"}:
        t0 = time.monotonic()
        try:
            ov = OpenVINOBackend(model_dir=openvino_dir, model_id=model_id)
            load_sec = round(time.monotonic() - t0, 2)
            res = measure_backend(ov, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens)
            res["yukleme_sn"] = load_sec
            report["sonuclar"]["openvino_int4"] = res
        except Exception as exc:
            report["sonuclar"]["openvino_int4"] = {
                "durum": "calistirilamadi",
                "neden": str(exc),
                "oneri": (
                    "Önce 'pip install -r api/requirements-openvino.txt' kurun ve modeli dönüştürün: "
                    f"optimum-cli export openvino --model {model_id} --weight-format int4 {openvino_dir}"
                ),
            }

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Retorik BF16 vs OpenVINO INT4 kıyaslama aracı")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B", help="Hugging Face model kimliği")
    parser.add_argument("--openvino-dir", default="./models/qwen3-1.7b-ov-int4", help="OpenVINO INT4 model klasörü")
    parser.add_argument("--adapter", default=None, help="Opsiyonel LoRA adaptör klasörü")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Üretilecek azami token sayısı")
    parser.add_argument("--mode", choices=["both", "bf16", "openvino"], default="both")
    args = parser.parse_args()

    rapor = run_benchmark(
        model_id=args.model,
        openvino_dir=args.openvino_dir,
        adapter_path=args.adapter,
        max_new_tokens=args.max_new_tokens,
        mode=args.mode,
    )
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
