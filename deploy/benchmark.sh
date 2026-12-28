#!/usr/bin/env bash
# Read-only baseline. No image pull, restart or model change.
set -euo pipefail
sudo docker stats --no-stream llm-api bot
sudo docker exec -i llm-api python - <<'PY'
import json
import time
import urllib.request
import urllib.error

base = "http://127.0.0.1:8000"
with urllib.request.urlopen(base + "/saglik", timeout=15) as r:
    print("Model:", json.load(r), flush=True)

questions = [
    "Yapay zekâ nedir? Bir cümleyle açıkla.",
    "RAG ile fine-tuning arasındaki fark nedir? Örneklerle açıkla.",
    "Hak ehliyeti ve fiil ehliyeti arasındaki fark nedir? Gerekçeli bir açıklama yap."
]
for i, q in enumerate(questions, 1):
    print(f"TEST {i}: {q}", flush=True)
    req = urllib.request.Request(base + "/api/sor", data=json.dumps({"soru": q}).encode("utf-8"), headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=330) as r:
            data = json.load(r)
        answer = data.get("cevap", "")
        print(f"Sure: {time.monotonic()-start:.2f} sn | Karakter: {len(answer)}", flush=True)
        print(answer or data, flush=True)
    except (OSError, ValueError) as exc:
        print(f"Test hatasi: {exc}", flush=True)
PY
sudo docker stats --no-stream llm-api bot
