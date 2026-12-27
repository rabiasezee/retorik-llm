from flask import Flask, request, jsonify
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from huggingface_hub import snapshot_download
import re
from threading import Lock

MODEL = "Qwen/Qwen3-1.7B"
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

print("Model yukleniyor...", flush=True)
model_path = snapshot_download(MODEL, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
).eval()
print("Model hazir.", flush=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32768
model_lock = Lock()

@app.get("/saglik")
def saglik():
    return jsonify(durum="hazir", model=MODEL)

@app.post("/api/sor")
def sor():
    veri = request.get_json(silent=True)
    if not isinstance(veri, dict) or not isinstance(veri.get("soru"), str) or not veri["soru"].strip():
        return jsonify(hata="JSON govdesinde gecerli bir soru alani gerekli"), 400

    mesajlar = [
        {"role": "system", "content": "Sen Retorik adli bir asistansin. Turkce, kisa ve dogru cevaplar ver. Bilmedigin konularda bilgi uydurma."},
        {"role": "user", "content": veri["soru"].strip()}
    ]
    metin = tokenizer.apply_chat_template(
        mesajlar, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    girdiler = tokenizer(metin, return_tensors="pt", add_special_tokens=False)
    uzunluk = girdiler["input_ids"].shape[1]
    if uzunluk > 3072:
        return jsonify(hata="Soru cok uzun (en fazla 3072 girdi tokeni)."), 400
    with model_lock, torch.inference_mode():
        cikti = model.generate(
            **girdiler, max_new_tokens=128, do_sample=True,
            temperature=0.7, top_p=0.8, top_k=20,
            pad_token_id=tokenizer.eos_token_id
        )
    cevap = tokenizer.decode(cikti[0, uzunluk:], skip_special_tokens=True).strip()
    cevap = re.sub(r"<think>.*?</think>", "", cevap, flags=re.S).strip()
    return jsonify(cevap=cevap)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
