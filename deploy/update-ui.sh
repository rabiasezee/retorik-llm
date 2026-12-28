#!/usr/bin/env bash
# Deploy only Streamlit. Preserve the existing model and Apache configuration.
set -Eeuo pipefail

SOURCE="https://raw.githubusercontent.com/rabiasezee/retorik-llm/bd9e9cfbd38ebe5f62a9843b4c3ee91a453aac52/bot"
WORK="$(mktemp -d)"
BACKUP="bot-before-ui-$(date +%s)"
IMAGE="retorik-ui:20261228-fix1"
SWITCHED=0
SUCCESS=0

cleanup() {
    rc=$?
    trap - EXIT
    if [ "$SWITCHED" = 1 ] && [ "$SUCCESS" = 0 ]; then
        echo "Yeni arayuz baslatilamadi. Eski bot geri yukleniyor."
        sudo docker rm -f bot >/dev/null 2>&1 || true
        sudo docker rename "$BACKUP" bot && sudo docker start bot || echo "Geri yukleme icin manuel kontrol gerekli."
    fi
    rm -rf "$WORK"
    exit "$rc"
}
trap cleanup EXIT

sudo docker inspect -f '{{.State.Running}}' bot | grep -qx true
sudo docker inspect -f '{{.State.Running}}' llm-api | grep -qx true
mkdir -p "$WORK/.streamlit"
curl -fsSL "$SOURCE/app.py" -o "$WORK/app.py"
curl -fsSL "$SOURCE/Dockerfile" -o "$WORK/Dockerfile"
curl -fsSL "$SOURCE/.streamlit/config.toml" -o "$WORK/.streamlit/config.toml"

sudo docker build -t "$IMAGE" "$WORK"
sudo docker run --rm --network yzo-net --entrypoint python "$IMAGE" -c 'from streamlit.testing.v1 import AppTest; import requests; app=AppTest.from_file("/app/app.py").run(timeout=30); assert not app.exception, app.exception; from unittest.mock import patch; from types import SimpleNamespace; fake=SimpleNamespace(ok=True,json=lambda: {"cevap":"Deneme yaniti"}); exec("with patch(\"requests.post\", return_value=fake):\n app.chat_input[0].set_value(\"Test sorusu\").run(timeout=30)\n assert not app.exception, app.exception\n app.run(timeout=30)\n assert not app.exception, app.exception"); r=requests.get("http://llm-api:8000/saglik", timeout=15); r.raise_for_status(); assert r.json()["model"] == "Qwen/Qwen3-1.7B"; print("Arayuz ve mevcut model saglik testi OK")'

sudo docker stop bot
if ! sudo docker rename bot "$BACKUP"; then
    sudo docker start bot
    exit 1
fi
SWITCHED=1
sudo docker run -d --name bot --network yzo-net -p 127.0.0.1:8501:8501 --restart unless-stopped "$IMAGE"

for i in $(seq 1 30); do
    if curl -fsS --max-time 4 http://127.0.0.1:8501/_stcore/health >/dev/null && curl -fsS --max-time 4 http://127.0.0.1/_stcore/health >/dev/null; then
        SUCCESS=1
        echo "RETORIK UI AKTIF"
        echo "Eski arayuz yedegi: $BACKUP"
        sudo docker ps
        exit 0
    fi
    sleep 2
done
sudo docker logs --tail 40 bot || true
exit 1
