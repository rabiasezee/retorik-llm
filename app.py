from flask import Flask, Response, jsonify, request, stream_with_context
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, StoppingCriteria
from huggingface_hub import snapshot_download
from threading import Lock, Thread, Event
from queue import Empty
import json
import torch

MODEL = "Qwen/Qwen3-1.7B"
LIMITS = {"kisa": 96, "standart": 192, "detayli": 384}
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

print("Model yukleniyor...", flush=True)
model_path = snapshot_download(MODEL, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
).eval()
print("Model hazir.", flush=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32768
model_lock = Lock()

def prepare(data):
    if not isinstance(data, dict) or not isinstance(data.get("soru"), str) or not data["soru"].strip():
        raise ValueError("Geçerli bir soru giriniz.")
    mode = data.get("mod", "standart")
    if mode not in LIMITS:
        raise ValueError("Geçersiz cevap modu.")
    alan = data.get("alan", "genel")
    if alan not in ("genel", "hukuk"):
        raise ValueError("Geçersiz konu alanı.")
    style = {
        "kisa": "Soruyu 2-4 cümlede doğrudan cevapla.",
        "standart": "Önce kısa yanıt ver, ardından nedenini ve önemli ayrıntıları açıkla.",
        "detayli": "Soruyu kapsamlı açıkla. Uygunsa başlıklar, gerekçeler, örnekler ve istisnalar kullan. Gereksiz tekrar yapma."
    }[mode]
    system = "Sen Retorik adlı Türkçe bir araştırma asistanısın. Açık, doğru ve anlaşılır cevap ver. Emin olmadığın bilgiyi uydurma. " + style
    if alan == "hukuk":
        system += " Türk hukuku hakkında genel bilgi ver. Doğrulanmış mevzuat veri tabanın henüz bağlı değil. Kanun maddesi, mahkeme kararı veya kaynak uydurma. Hukuki belirsizlikleri açıkça belirt."
    messages = [{"role": "system", "content": system}]
    history = data.get("gecmis", [])
    if isinstance(history, list):
        for turn in history[-6:]:
            if isinstance(turn, dict) and turn.get("role") in ("user", "assistant") and isinstance(turn.get("content"), str):
                messages.append({"role": turn["role"], "content": turn["content"][:1800]})
    messages.append({"role": "user", "content": data["soru"].strip()})
    while True:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        if inputs["input_ids"].shape[1] <= 3072:
            return inputs, LIMITS[mode]
        if len(messages) > 2:
            del messages[1]
        else:
            raise ValueError("Soru çok uzun. Lütfen kısaltınız.")

def generation_args(inputs, limit):
    return dict(**inputs, max_new_tokens=limit, do_sample=True,
                temperature=0.7, top_p=0.8, top_k=20,
                pad_token_id=tokenizer.eos_token_id, use_cache=True)

@app.get("/saglik")
def saglik():
    return jsonify(durum="hazir", model=MODEL, surum="v3", rag=False)

@app.post("/api/sor")
def sor():
    try:
        inputs, limit = prepare(request.get_json(silent=True))
    except (ValueError, TypeError) as exc:
        return jsonify(hata=str(exc)), 400
    if not model_lock.acquire(blocking=False):
        return jsonify(hata="Model başka bir soruyu yanıtlıyor. Tekrar deneyiniz."), 503
    try:
        with torch.inference_mode():
            output = model.generate(**generation_args(inputs, limit))
        answer = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return jsonify(cevap=answer)
    finally:
        model_lock.release()

class CancelGeneration(StoppingCriteria):
    def __init__(self, event):
        self.event = event
    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), self.event.is_set(), dtype=torch.bool, device=input_ids.device)

@app.post("/api/akis")
def akis():
    try:
        inputs, limit = prepare(request.get_json(silent=True))
    except (ValueError, TypeError) as exc:
        return jsonify(hata=str(exc)), 400

    def events():
        if not model_lock.acquire(blocking=False):
            yield json.dumps({"hata": "Model başka bir soruyu yanıtlıyor. Tekrar deneyiniz."}) + "\n"
            return
        stop = Event()
        errors = []
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120)
        def produce():
            try:
                with torch.inference_mode():
                    model.generate(**generation_args(inputs, limit), streamer=streamer,
                                   stopping_criteria=[CancelGeneration(stop)])
            except Exception:
                app.logger.exception("Generation failed")
                errors.append("Cevap üretimi tamamlanamadı.")
                streamer.end()
            finally:
                model_lock.release()
        worker = Thread(target=produce, daemon=True)
        try:
            worker.start()
        except Exception:
            model_lock.release()
            raise
        try:
            yield json.dumps({"durum": "basladi"}) + "\n"
            for chunk in streamer:
                if chunk:
                    yield json.dumps({"metin": chunk}, ensure_ascii=False) + "\n"
            if errors:
                yield json.dumps({"hata": errors[0]}, ensure_ascii=False) + "\n"
            else:
                yield json.dumps({"durum": "bitti"}) + "\n"
        except Empty:
            yield json.dumps({"hata": "Modelden zamanında yanıt alınamadı."}, ensure_ascii=False) + "\n"
        finally:
            stop.set()
    return Response(stream_with_context(events()), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
