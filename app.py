

from flask import Flask, request, jsonify
from transformers import pipeline

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

print("Model yukleniyor...")

uretici = pipeline(
    "text-generation",
    model=MODEL,
    device=-1
)

print("Model hazir.")

app = Flask(__name__)


@app.get("/saglik")
def saglik():
    return jsonify(
        durum="hazir",
        model=MODEL
    )


@app.post("/api/sor")
def sor():
    veri = request.get_json(silent=True)

    if not isinstance(veri, dict) or not isinstance(veri.get("soru"), str) or not veri["soru"].strip():
        return jsonify(
            hata="JSON govdesinde gecerli bir soru alani gerekli"
        ), 400

    mesajlar = [
        {
            "role": "system",
            "content": "Turkce, kisa ve dogru cevaplar veren bir asistansin."
        },
        {
            "role": "user",
            "content": veri["soru"]
        }
    ]

    cikti = uretici(
        mesajlar,
        max_new_tokens=64
    )

    cevap = cikti[0]["generated_text"][-1]["content"]

    return jsonify(cevap=cevap)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
