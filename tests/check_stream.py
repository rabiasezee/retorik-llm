"""Exercise the real inference endpoint and enforce the NDJSON contract."""
import json
import time
import urllib.request

base = "http://127.0.0.1:8000"
payload = {"soru": "Yapay zeka nedir? Bir cümleyle açıkla.", "mod": "kisa", "alan": "genel"}
req = urllib.request.Request(base + "/api/akis", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
start = time.monotonic()
chunks = []
done = False
with urllib.request.urlopen(req, timeout=300) as response:
    assert response.headers.get_content_type() == "application/x-ndjson"
    for line in response:
        event = json.loads(line)
        assert not event.get("hata"), event
        if event.get("metin"):
            if not chunks:
                print("First chunk seconds:", round(time.monotonic() - start, 2))
            chunks.append(event["metin"])
        if event.get("durum") == "bitti":
            done = True
assert done and "".join(chunks).strip()
print("Stream complete seconds:", round(time.monotonic() - start, 2))
print("".join(chunks))
