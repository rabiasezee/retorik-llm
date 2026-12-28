import json
import os
import time
from uuid import uuid4

import requests
import streamlit as st

API = os.environ.get("API_URL", "http://llm-api:8000")
st.set_page_config(page_title="Retorik | Araştırma Asistanı", page_icon="R", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root {color-scheme:light;}
.stApp {background:#f7f6f2;}
[data-testid="stSidebar"] {background:#172d25; border-right:1px solid #304b40;}
[data-testid="stSidebar"] * {color:#f4f0e6;}
[data-testid="stSidebar"] [data-testid="stButton"] button {background:#29463a;border:1px solid #476254;text-align:left;}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {background:#3a594b;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {background:#bda57a;color:#142923;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] * {color:#142923;}
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] * {color:#203a30;}
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div {background:#f7f6f2;}
.block-container {max-width:1050px;padding-top:2.1rem;padding-bottom:4rem;}
.brand {font:600 1.8rem Georgia,serif;letter-spacing:.16em;margin:.4rem 0 .15rem;}
.brand-sub {font-size:.66rem;letter-spacing:.15em;color:#c4af88!important;margin-bottom:1.7rem;}
.topline {display:flex;align-items:center;justify-content:space-between;gap:1rem;padding-bottom:1rem;border-bottom:1px solid #dedfd6;color:#28473a;font-size:.83rem;}
.topline span:last-child {font-size:.72rem;color:#64746a;}
.hero {text-align:center;margin:2.3rem auto 1.8rem;max-width:600px;}
.hero .mark {display:inline-block;background:#e4e9df;border:1px solid #d8dfd4;color:#254438;font:1.5rem Georgia,serif;border-radius:12px;padding:.65rem 1rem;}
.hero h1 {font:normal clamp(1.8rem,4vw,2.65rem) Georgia,serif;color:#203a30;letter-spacing:-.03em;margin:1rem 0 .5rem;}
.hero p {color:#657268;font-size:.95rem;line-height:1.65;}
[data-testid="stChatMessage"] {background:#fffefa;border:1px solid #e1e3db;border-radius:13px;padding:1rem;margin:.45rem 0;}
[data-testid="stChatInput"] {border:1px solid #b7c2b4;border-radius:12px;}
[data-testid="stChatInput"] textarea {color:#203a30;}
[data-testid="stBottomBlockContainer"] {background:#f7f6f2;}
[data-testid="stButton"] button {border-radius:8px;white-space:normal;min-height:2.8rem;}
@media(max-width:700px){.block-container{padding:1.3rem 1rem 3rem;}.topline{flex-wrap:wrap;}.hero{margin:1.4rem auto;}}
</style>
""", unsafe_allow_html=True)

MODES = {"Kısa": "kisa", "Standart": "standart", "Detaylı": "detayli"}
AREAS = {"Genel araştırma": "genel", "Türk hukuku": "hukuk"}
EXAMPLES = {
    "Türk hukuku": [
        ("Medeni hukuk", "Türk medeni hukukunda hak ehliyeti ve fiil ehliyeti arasındaki fark nedir?"),
        ("Borçlar hukuku", "Sözleşme ile haksız fiilden doğan sorumluluğun farklarını açıkla."),
        ("Usul hukuku", "Dava şartı ile ilk itiraz arasındaki fark nedir?"),
        ("Hukuki analiz", "Bir hukuki uyuşmazlığı analiz ederken hangi aşamalar izlenir?")
    ],
    "Genel araştırma": [
        ("Yapay zekâ", "Yapay zekâ ile makine öğrenmesi arasındaki farkı örnekle açıkla."),
        ("Teknoloji", "RAG sistemi nasıl çalışır?"),
        ("Araştırma", "Güvenilir bir araştırma nasıl yapılır?"),
        ("Öğrenme", "Yeni bir konuyu öğrenmek için nasıl çalışma planı oluşturabilirim?")
    ]
}

def new_chat():
    key = uuid4().hex
    st.session_state.chats[key] = {"title": "Yeni araştırma", "messages": []}
    st.session_state.active_chat = key

if "chats" not in st.session_state:
    st.session_state.chats = {}
    new_chat()

with st.sidebar:
    st.markdown('<div class="brand">RETORİK</div><div class="brand-sub">LEGAL INTELLIGENCE · BETA</div>', unsafe_allow_html=True)
    st.button("＋  Yeni araştırma", type="primary", use_container_width=True, on_click=new_chat)
    st.divider()
    st.caption("ARAŞTIRMA AYARLARI")
    area = st.selectbox("Konu alanı", list(AREAS), index=1)
    mode = st.selectbox("Yanıt biçimi", list(MODES), index=1)
    st.caption("Detaylı yanıtlar daha uzun sürebilir.")
    st.divider()
    st.caption("BU OTURUMDAKİ ARAŞTIRMALAR")
    for key, chat in reversed(list(st.session_state.chats.items())):
        active = key == st.session_state.active_chat
        if st.button(("• " if active else "") + chat["title"], key="chat_" + key, use_container_width=True):
            st.session_state.active_chat = key
            st.rerun()
    st.divider()
    st.caption("Qwen3-1.7B · Transformers")
    st.caption("Hukuki kaynak veri tabanı henüz bağlı değil. Geçmiş yalnızca bu tarayıcı oturumunda tutulur.")

chat = st.session_state.chats[st.session_state.active_chat]
messages = chat["messages"]
st.markdown('<div class="topline"><strong>Araştırma asistanı</strong><span>Qwen3-1.7B · Geliştirme sürümü</span></div>', unsafe_allow_html=True)
if area == "Türk hukuku":
    st.caption("Hukuki araştırma modu · RAG henüz etkin değil. Mevzuat ve içtihatları bağımsız kaynaklardan doğrulayınız.")
else:
    st.caption("Genel araştırma modu · Bilgileri güvenilir kaynaklardan doğrulayınız.")

question = None
if not messages:
    st.markdown('<div class="hero"><span class="mark">R.</span><h1>Araştırmaya nereden başlayalım?</h1><p>Sorularınızı sorun, kavramları karşılaştırın ve konuları adım adım inceleyin.</p></div>', unsafe_allow_html=True)
    for i in range(0, 4, 2):
        columns = st.columns(2)
        for j, column in enumerate(columns):
            label, example = EXAMPLES[area][i+j]
            with column:
                if st.button(label, key="example_" + str(i+j), use_container_width=True, help=example):
                    question = example
                st.caption(example)

for message in messages:
    with st.chat_message(message["role"], avatar="R" if message["role"] == "assistant" else None):
        st.markdown(message["content"])

typed = st.chat_input("Sorunuzu yazınız...", max_chars=5000)
question = typed or question

def stream_answer(payload):
    with requests.post(API + "/api/akis", json=payload, stream=True, timeout=(5, 150)) as response:
        if not response.ok:
            try:
                raise RuntimeError(response.json().get("hata", "Model yanıt veremedi."))
            except ValueError:
                raise RuntimeError("Model sunucusunda bir sorun oluştu.")
        ended = False
        for line in response.iter_lines(chunk_size=1):
            if not line:
                continue
            event = json.loads(line.decode("utf-8"))
            if event.get("hata"):
                raise RuntimeError(event["hata"])
            if event.get("metin"):
                yield event["metin"]
            if event.get("durum") == "bitti":
                ended = True
        if not ended:
            raise RuntimeError("Yanıt akışı tamamlanmadan kesildi.")

if question:
    payload = {"soru": question, "mod": MODES[mode], "alan": AREAS[area], "gecmis": messages[-6:]}
    if not messages:
        chat["title"] = question[:36] + ("…" if len(question) > 36 else "")
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="R"):
        status = st.empty()
        result = st.empty()
        status.caption("Yanıt hazırlanıyor…")
        started = time.monotonic()
        answer = ""
        first = None
        try:
            for chunk in stream_answer(payload):
                if first is None:
                    first = time.monotonic() - started
                    status.empty()
                answer += chunk
                result.markdown(answer + " ▌")
            if not answer.strip():
                raise RuntimeError("Model boş yanıt döndürdü.")
            result.markdown(answer)
            status.empty()
            st.caption(f"Yanıt süresi: {time.monotonic() - started:.1f} sn · İlk metin: {first:.1f} sn")
            messages.append({"role": "assistant", "content": answer})
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            status.empty()
            if answer:
                result.markdown(answer)
            st.warning(str(exc) if isinstance(exc, RuntimeError) else "Model bağlantısı kesildi. Tekrar deneyiniz.")
