"""Retorik · Qwen3-1.7B tabanlı Türkçe Hukuk Araştırma Asistanı (Streamlit Arayüzü)."""

from __future__ import annotations

import json
import os
import time
from uuid import uuid4

import requests
import streamlit as st
import streamlit.components.v1 as components

API = os.environ.get("API_URL", "http://llm-api:8000").rstrip("/")

st.set_page_config(
    page_title="Retorik | Hukuk Araştırma Asistanı",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {color-scheme:light;}
.stApp {background:#f7f6f2;}
[data-testid="stSidebar"] {background:#172d25; border-right:1px solid #304b40;}
[data-testid="stSidebar"] * {color:#f4f0e6;}
[data-testid="stSidebar"] [data-testid="stButton"] button {background:#29463a;border:1px solid #476254;text-align:left;}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {background:#3a594b;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {background:#bda57a;color:#142923;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] * {color:#142923;}
[data-testid="stSidebar"] [data-baseweb="select"] > div {background:#29463a!important;border:1px solid #476254!important;}
[data-testid="stSidebar"] [data-baseweb="select"] *,
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] input {color:#f4f0e6!important;-webkit-text-fill-color:#f4f0e6!important;}
[data-testid="stSidebar"] [data-baseweb="select"] svg {fill:#f4f0e6!important;color:#f4f0e6!important;}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {background:#223c32;border:1px dashed #6a8577;}
[data-testid="stSidebar"] [data-testid="stFileUploader"] button,
[data-testid="stSidebar"] [data-testid="stFileUploader"] button * {background:#29463a!important;color:#f4f0e6!important;border-color:#476254!important;}
.block-container {max-width:1080px;padding-top:3.8rem;padding-bottom:4rem;}
.brand {font:600 1.8rem Georgia,serif;letter-spacing:.16em;margin:.4rem 0 .15rem;}
.brand-sub {font-size:.66rem;letter-spacing:.15em;color:#c4af88!important;margin-bottom:1.4rem;}
.topline {display:flex;align-items:center;justify-content:space-between;gap:1rem;padding-bottom:.9rem;border-bottom:1px solid #cfd4c9;color:#172d25;font-size:.9rem;font-weight:600;}
.topline span:last-child {font-size:.78rem;color:#3d5449;font-weight:500;}
.hero {text-align:center;margin:2rem auto 1.5rem;max-width:640px;}
.hero .mark {display:inline-block;background:#e4e9df;border:1px solid #d8dfd4;color:#254438;font:1.5rem Georgia,serif;border-radius:12px;padding:.65rem 1rem;}
.hero h1 {font:normal clamp(1.75rem,4vw,2.5rem) Georgia,serif;color:#203a30;letter-spacing:-.03em;margin:.9rem 0 .5rem;}
.hero p {color:#657268;font-size:.94rem;line-height:1.65;}
.source-card {background:#f2f3ec;border-left:3px solid #294c3c;border-radius:8px;padding:.65rem .85rem;margin:.35rem 0;font-size:.84rem;color:#203a30;}
.source-card small {color:#5b6b61;}
.status-pill {display:inline-block;padding:.15rem .55rem;border-radius:999px;font-size:.72rem;background:#29463a;color:#e7dfc9!important;border:1px solid #496759;}
[data-testid="stChatMessage"] {background:#fffefa;border:1px solid #e1e3db;border-radius:13px;padding:1rem;margin:.45rem 0;}
[data-testid="stChatInput"] {border:1px solid #b7c2b4;border-radius:12px;}
[data-testid="stChatInput"] textarea {color:#203a30;}
[data-testid="stBottomBlockContainer"] {background:#f7f6f2;}
[data-testid="stButton"] button {border-radius:8px;white-space:normal;min-height:2.6rem;}
@media(max-width:700px){.block-container{padding:1.2rem .9rem 3rem;}.topline{flex-wrap:wrap;}.hero{margin:1.3rem auto;}}
</style>
""",
    unsafe_allow_html=True,
)

AREAS = ["Türk hukuku", "Genel araştırma"]
EXAMPLES = {
    "Türk hukuku": [
        ("Medeni hukuk", "Türk medeni hukukunda hak ehliyeti ve fiil ehliyeti arasındaki fark nedir?"),
        ("Borçlar hukuku", "Sözleşme ile haksız fiilden doğan sorumluluğun farklarını açıkla."),
        ("Usul hukuku", "Dava şartı ile ilk itiraz arasındaki fark nedir?"),
        ("Kira hukuku", "Konut kiralarında 10 yıllık uzama süresi sonunda tahliye koşulları nelerdir?"),
    ],
    "Genel araştırma": [
        ("Yapay zekâ", "Yapay zekâ ile makine öğrenmesi arasındaki farkı örnekle açıkla."),
        ("Teknoloji", "RAG sistemi nasıl çalışır?"),
        ("Araştırma", "Güvenilir bir hukuki araştırma nasıl yapılır?"),
        ("Öğrenme", "Yeni bir hukuk dalını öğrenmek için nasıl çalışma planı oluşturabilirim?"),
    ],
}


def fetch_health() -> dict | None:
    """API sağlık ve model bilgilerini getirir."""
    try:
        resp = requests.get(f"{API}/saglik", timeout=5)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        pass
    return None


def new_chat() -> None:
    key = uuid4().hex
    st.session_state.chats[key] = {"title": "Yeni araştırma", "messages": []}
    st.session_state.active_chat = key


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Kaynaklar ({len(sources)})", expanded=True):
        for idx, src in enumerate(sources, start=1):
            meta = " · ".join(filter(None, [src.get("kanun_no"), src.get("madde")]))
            url = src.get("url")
            link_html = f' · <a href="{url}" target="_blank">Resmî kaynak</a>' if url else ""
            st.markdown(
                f"""
                <div class="source-card">
                    <strong>[Kaynak {idx}] {src.get("baslik", "Kaynak")}</strong><br/>
                    <small>{meta}{link_html}</small><br/>
                    <span>{src.get("alinti", "")}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_voice_widget(last_answer: str = "") -> None:
    """Tarayıcı içi Web Speech API ile Türkçe sesli dikte ve sesli okuma bileşeni."""
    safe_answer = json.dumps(last_answer[:1200] if last_answer else "")
    html = f"""
    <div style="font-family:system-ui,-apple-system,sans-serif;background:#f2f3ec;border:1px solid #d9ddd2;border-radius:10px;padding:10px 12px;color:#203a30;font-size:13px;">
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
        <button id="recBtn" style="background:#294c3c;color:#fff;border:none;border-radius:7px;padding:6px 12px;cursor:pointer;font-size:12px;">🎙️ Sesli Soru Dikte Et</button>
        <button id="ttsBtn" style="background:#bda57a;color:#142923;border:none;border-radius:7px;padding:6px 12px;cursor:pointer;font-size:12px;">🔊 Son Yanıtı Oku</button>
        <button id="stopTtsBtn" style="background:#e4e7de;color:#203a30;border:1px solid #c7cec2;border-radius:7px;padding:6px 10px;cursor:pointer;font-size:12px;">⏹ Durdur</button>
        <span id="voiceStatus" style="color:#5b6b61;font-size:12px;">Türkçe (tr-TR) sesli komut hazır</span>
      </div>
      <div id="transcriptBox" style="margin-top:8px;display:none;">
        <textarea id="transcriptText" rows="2" style="width:100%;border:1px solid #c4ccc0;border-radius:6px;padding:6px;font-size:12px;color:#203a30;"></textarea>
        <div style="margin-top:4px;font-size:11px;color:#5b6b61;">Metni kopyalayıp aşağıdaki soru kutusuna yapıştırabilirsiniz.</div>
      </div>
    </div>
    <script>
      const recBtn = document.getElementById("recBtn");
      const ttsBtn = document.getElementById("ttsBtn");
      const stopTtsBtn = document.getElementById("stopTtsBtn");
      const statusEl = document.getElementById("voiceStatus");
      const boxEl = document.getElementById("transcriptBox");
      const textEl = document.getElementById("transcriptText");
      const lastAnswer = {safe_answer};

      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      let recognition = null;
      let listening = false;

      if (SpeechRecognition) {{
        recognition = new SpeechRecognition();
        recognition.lang = "tr-TR";
        recognition.interimResults = true;
        recognition.continuous = false;
        recognition.onstart = () => {{
          listening = true;
          recBtn.textContent = "⏺ Dinleniyor… (Durdur)";
          statusEl.textContent = "Konuşabilirsiniz…";
        }};
        recognition.onresult = (event) => {{
          let txt = "";
          for (let i = 0; i < event.results.length; i++) {{
            txt += event.results[i][0].transcript;
          }}
          boxEl.style.display = "block";
          textEl.value = txt.trim();
        }};
        recognition.onerror = (e) => {{
          statusEl.textContent = "Sesli dikte hatası: " + e.error;
        }};
        recognition.onend = () => {{
          listening = false;
          recBtn.textContent = "🎙️ Sesli Soru Dikte Et";
          if (textEl.value) statusEl.textContent = "Dikte tamamlandı.";
        }};
      }}

      recBtn.onclick = () => {{
        if (!recognition) {{
          statusEl.textContent = "Bu tarayıcı Web Speech API desteklemiyor (Chrome/Edge önerilir).";
          return;
        }}
        if (listening) {{
          recognition.stop();
        }} else {{
          recognition.start();
        }}
      }};

      ttsBtn.onclick = () => {{
        if (!("speechSynthesis" in window)) {{
          statusEl.textContent = "Tarayıcı sesli okumayı desteklemiyor.";
          return;
        }}
        if (!lastAnswer) {{
          statusEl.textContent = "Okunacak yanıt henüz yok.";
          return;
        }}
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(lastAnswer);
        utter.lang = "tr-TR";
        utter.rate = 1.0;
        window.speechSynthesis.speak(utter);
        statusEl.textContent = "Son yanıt sesli okunuyor…";
      }};

      stopTtsBtn.onclick = () => {{
        if ("speechSynthesis" in window) {{
          window.speechSynthesis.cancel();
          statusEl.textContent = "Sesli okuma durduruldu.";
        }}
      }};
    </script>
    """
    components.html(html, height=130)


if "chats" not in st.session_state:
    st.session_state.chats = {}
    new_chat()
if "uploaded_pdfs" not in st.session_state:
    st.session_state.uploaded_pdfs = {}
if "active_pdf_id" not in st.session_state:
    st.session_state.active_pdf_id = None

health = fetch_health()

with st.sidebar:
    st.markdown(
        '<div class="brand">RETORİK</div><div class="brand-sub">LEGAL INTELLIGENCE · TÜRK HUKUKU</div>',
        unsafe_allow_html=True,
    )
    st.button("＋  Yeni araştırma", type="primary", use_container_width=True, on_click=new_chat)
    st.divider()

    st.caption("ARAŞTIRMA AYARLARI")
    area = st.selectbox("Konu alanı", list(AREAS), index=0)
    mode_map = {"Kısa": "kisa", "Standart": "standart", "Detaylı": "detayli"}
    mode_label = st.selectbox("Yanıt uzunluğu", list(mode_map.keys()), index=1)
    selected_mode = mode_map[mode_label]
    use_rag = st.toggle("Mevzuat/İçtihat RAG (Kaynaklı)", value=True)
    use_history = st.toggle("Çok turlu sohbet geçmişi", value=True)
    st.divider()

    st.caption("PDF BELGE ANALİZİ")
    uploaded_file = st.file_uploader("PDF belge yükle", type=["pdf"], label_visibility="collapsed")
    if uploaded_file is not None:
        file_key = f"{uploaded_file.name}:{uploaded_file.size}"
        if file_key not in st.session_state.uploaded_pdfs:
            with st.spinner("PDF okunuyor…"):
                try:
                    resp = requests.post(
                        f"{API}/api/belge/yukle",
                        files={"dosya": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                        timeout=60,
                    )
                    payload = resp.json()
                    if not resp.ok:
                        st.warning(payload.get("hata", "PDF yüklenemedi."))
                    else:
                        meta = payload["belge"]
                        st.session_state.uploaded_pdfs[file_key] = meta
                        st.session_state.active_pdf_id = meta["belge_id"]
                        st.success(f"Yüklendi: {meta['dosya_adi']} ({meta['sayfa_sayisi']} sayfa)")
                except requests.RequestException:
                    st.warning("PDF yüklenirken API bağlantısı kurulamadı.")

    pdf_options = {"Belge bağlı değil": None}
    for meta in st.session_state.uploaded_pdfs.values():
        label = f"{meta['dosya_adi']} ({meta['sayfa_sayisi']} s.)"
        pdf_options[label] = meta["belge_id"]

    if len(pdf_options) > 1:
        selected_pdf_label = st.selectbox("Aktif PDF belgesi", list(pdf_options.keys()), index=len(pdf_options) - 1)
        st.session_state.active_pdf_id = pdf_options[selected_pdf_label]
    else:
        st.session_state.active_pdf_id = None

    st.divider()
    st.caption("BU OTURUMDAKİ ARAŞTIRMALAR")
    for key, chat_item in reversed(list(st.session_state.chats.items())):
        active = key == st.session_state.active_chat
        if st.button(("• " if active else "") + chat_item["title"], key="chat_" + key, use_container_width=True):
            st.session_state.active_chat = key
            st.rerun()

    st.divider()
    if health:
        backend_label = f"{health.get('model', 'Qwen3-1.7B')} · {health.get('backend', 'transformers').upper()}"
        if health.get("adapter_yuklu"):
            backend_label += " + LoRA"
        st.markdown(f'<span class="status-pill">● API Hazır</span>', unsafe_allow_html=True)
        st.caption(backend_label)
        st.caption(f"RAG kaynağı: {health.get('rag_kaynak_sayisi', 0)} · Bellek: {health.get('bellek_mb', 0)} MB")
    else:
        st.warning("API erişilemiyor. Yerel sunucuyu başlatınız.")


chat = st.session_state.chats[st.session_state.active_chat]
messages = chat["messages"]

header_right = (
    f"{health.get('model', 'Qwen3-1.7B')} · {health.get('backend', 'transformers').upper()}"
    if health
    else "API bağlantısı bekleniyor"
)
st.markdown(
    f'<div class="topline"><strong>Hukuk araştırma asistanı</strong><span>{header_right}</span></div>',
    unsafe_allow_html=True,
)

# Üst aksiyon çubuğu: PDF özetle, PDF rapor indir, sesli araç
col_a, col_b, col_c = st.columns([1, 1, 2])
with col_a:
    if st.session_state.active_pdf_id:
        if st.button("📄 Aktif PDF'i Özetle", use_container_width=True):
            with st.spinner("PDF belgesi özetleniyor…"):
                try:
                    resp = requests.post(
                        f"{API}/api/belge/ozetle",
                        json={"belge_id": st.session_state.active_pdf_id},
                        timeout=300,
                    )
                    data = resp.json()
                    if not resp.ok:
                        st.warning(data.get("hata", "Özetleme başarısız."))
                    else:
                        meta = data["belge"]
                        messages.append({"role": "user", "content": f"📄 Belge özeti isteği: {meta['dosya_adi']}"})
                        messages.append({"role": "assistant", "content": data["ozet"], "kaynaklar": []})
                        st.rerun()
                except requests.RequestException:
                    st.warning("Özetleme sırasında API bağlantısı kesildi.")
with col_b:
    if messages:
        if st.button("⬇️ PDF Rapor Hazırla", use_container_width=True):
            all_sources = []
            for m in messages:
                all_sources.extend(m.get("kaynaklar", []))
            try:
                resp = requests.post(
                    f"{API}/api/rapor/pdf",
                    json={"baslik": chat["title"], "mesajlar": messages, "kaynaklar": all_sources},
                    timeout=60,
                )
                if resp.ok:
                    st.session_state["last_report_pdf"] = resp.content
                else:
                    st.warning("PDF raporu oluşturulamadı.")
            except requests.RequestException:
                st.warning("PDF raporu için API'ye ulaşılamadı.")
        if st.session_state.get("last_report_pdf"):
            st.download_button(
                "📥 Raporu İndir (.pdf)",
                data=st.session_state["last_report_pdf"],
                file_name="retorik-arastirma-raporu.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
with col_c:
    show_voice = st.toggle("🎙️ Sesli komut ve okuma paneli", value=False)

if show_voice:
    last_assistant = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
    render_voice_widget(last_assistant)

if area == "Türk hukuku":
    st.caption(
        "Kaynaklı hukuki araştırma modu · Mevzuat ve içtihat bilgilerini her zaman resmî kaynaklardan (mevzuat.gov.tr, karararama.yargitay.gov.tr) doğrulayınız."
    )
else:
    st.caption("Genel araştırma modu · Bilgileri güvenilir kaynaklardan doğrulayınız.")

question = None
if not messages:
    st.markdown(
        '<div class="hero"><span class="mark">R.</span><h1>Hukuki araştırmaya nereden başlayalım?</h1>'
        "<p>Sorularınızı sorun, mevzuat kaynaklarını inceleyin, PDF belgelerinizi özetleyin ve araştırma raporunuzu dışa aktarın.</p></div>",
        unsafe_allow_html=True,
    )
    for i in range(0, 4, 2):
        columns = st.columns(2)
        for j, column in enumerate(columns):
            label, example = EXAMPLES[area][i + j]
            with column:
                if st.button(label, key="example_" + str(i + j), use_container_width=True, help=example):
                    question = example
                st.caption(example)

for message in messages:
    with st.chat_message(message["role"], avatar="⚖️" if message["role"] == "assistant" else None):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("kaynaklar"):
            render_sources(message["kaynaklar"])

typed = st.chat_input("Hukuki sorunuzu veya aktif PDF hakkındaki sorunuzu yazınız…", max_chars=5000)
question = typed or question

if question:
    if not messages:
        chat["title"] = question[:36] + ("…" if len(question) > 36 else "")

    history_payload = (
        [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] in {"user", "assistant"}]
        if use_history
        else []
    )

    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="⚖️"):
        started = time.monotonic()
        placeholder = st.empty()
        placeholder.markdown("⏳ *Yanıt hazırlanıyor…*")
        try:
            body = {
                "soru": question,
                "alan": area,
                "mod": selected_mode,
                "rag_kullan": use_rag,
                "gecmis": history_payload,
            }
            if st.session_state.active_pdf_id:
                body["belge_id"] = st.session_state.active_pdf_id

            sources = []
            chunks = []
            done = False
            with requests.post(f"{API}/api/akis", json=body, stream=True, timeout=300) as response:
                if not response.ok:
                    try:
                        err_msg = response.json().get("hata", "Model yanıt veremedi.")
                    except ValueError:
                        err_msg = "Model yanıt veremedi."
                    raise RuntimeError(err_msg)

                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    event = json.loads(raw_line)
                    if event.get("hata"):
                        raise RuntimeError(event["hata"])
                    if "kaynaklar" in event:
                        sources = event.get("kaynaklar") or []
                    if event.get("metin"):
                        chunks.append(event["metin"])
                        placeholder.markdown("".join(chunks) + " ▌")
                    if event.get("durum") == "bitti":
                        done = True

            answer = "".join(chunks).strip()
            if not done or not answer:
                raise RuntimeError("Model boş yanıt döndürdü.")

            placeholder.markdown(answer)
            render_sources(sources)
            elapsed = time.monotonic() - started
            turn_no = len([m for m in messages if m["role"] == "user"])
            st.caption(f"Yanıt süresi: {elapsed:.1f} sn · Tur: {turn_no} · Kaynak: {len(sources)}")
            messages.append({"role": "assistant", "content": answer, "kaynaklar": sources})
            st.rerun()
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            placeholder.empty()
            st.warning(
                str(exc)
                if isinstance(exc, RuntimeError)
                else "Model bağlantısı kesildi. Lütfen API sunucusunun çalıştığını kontrol ediniz."
            )
