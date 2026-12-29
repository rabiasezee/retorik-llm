#!/usr/bin/env bash
# Temporary CPU inference benchmark. Does not replace the production bot or API.
set -euo pipefail
available=$(df -Pk / | awk 'NR==2 {print $4}')
if [ "$available" -lt 4194304 ]; then
  echo "Test iptal: en az 4 GiB bos disk gerekli."; exit 1
fi
echo "=== Mevcut BF16 API ==="
sudo docker exec -i llm-api python - <<'PY'
import urllib.request, json, time
questions = ["Yapay zekâ nedir? Bir cümleyle açıkla.", "RAG ile fine-tuning arasındaki fark nedir? Örneklerle açıkla.", "Hak ehliyeti ve fiil ehliyeti arasındaki fark nedir? Gerekçeli bir açıklama yap."]
for q in questions:
    req = urllib.request.Request("http://127.0.0.1:8000/api/sor", data=json.dumps({"soru":q}).encode(), headers={"Content-Type":"application/json"})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=330) as response:
        answer = json.load(response)["cevap"]
    print(json.dumps({"engine":"BF16","question":q,"seconds":round(time.monotonic()-t,2),"answer":answer},ensure_ascii=False),flush=True)
PY
echo "=== OpenVINO INT4 gecici test konteyneri ==="
sudo docker run --rm -i --cpus=2 --memory=3g --memory-swap=3g -e HF_HUB_DISABLE_XET=1 python:3.12-slim bash -ec 'pip install --no-cache-dir "openvino-genai==2025.4.1.0" "transformers==4.57.3" "huggingface_hub<1" && python -u -' <<'PY'
import json, time
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
import openvino_genai as ov
path = snapshot_download("OpenVINO/Qwen3-1.7B-int4-ov",revision="6f32d81",local_dir="/tmp/ov-model",max_workers=2)
tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
pipe = ov.LLMPipeline(path,"CPU",INFERENCE_NUM_THREADS=2,NUM_STREAMS=1)
def prompt(q):
    return tok.apply_chat_template([{"role":"system","content":"Sen Retorik adli bir asistansin. Turkce, kisa ve dogru cevaplar ver. Bilmedigin konularda bilgi uydurma."},{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
cfg = pipe.get_generation_config()
cfg.apply_chat_template = False
cfg.max_new_tokens = 8
cfg.do_sample = False
pipe.generate(prompt("Merhaba"),cfg)
cfg.max_new_tokens = 128
cfg.do_sample = True
cfg.temperature = 0.7
cfg.top_p = 0.8
cfg.top_k = 20
questions = ["Yapay zekâ nedir? Bir cümleyle açıkla.", "RAG ile fine-tuning arasındaki fark nedir? Örneklerle açıkla.", "Hak ehliyeti ve fiil ehliyeti arasındaki fark nedir? Gerekçeli bir açıklama yap."]
for q in questions:
    t = time.monotonic()
    result = pipe.generate(prompt(q),cfg)
    seconds = time.monotonic()-t
    answer = result if isinstance(result,str) else result.texts[0]
    count = len(tok.encode(answer,add_special_tokens=False))
    print(json.dumps({"engine":"INT4","question":q,"seconds":round(seconds,2),"output_tokens_est":count,"tokens_per_second_est":round(count/max(seconds,.001),2),"answer":answer},ensure_ascii=False),flush=True)
PY
echo "=== Test sonrasi disk ==="
df -h /
