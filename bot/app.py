import requests
import streamlit as st

API = "http://llm-api:8000"

st.set_page_config(page_title="Retorik", page_icon="⚖️")
st.title("RETORİK")
st.caption("Yapay Zekâ Asistanı")

if "gecmis" not in st.session_state:
    st.session_state.gecmis = []

for mesaj in st.session_state.gecmis:
    with st.chat_message(mesaj["rol"]):
        st.write(mesaj["icerik"])

soru = st.chat_input("Sorunuzu yazınız...")

if soru:
    st.session_state.gecmis.append({"rol": "user", "icerik": soru})
    with st.chat_message("user"):
        st.write(soru)
    with st.chat_message("assistant"):
        with st.spinner("Düşünüyorum..."):
            try:
                y = requests.post(API + "/api/sor", json={"soru": soru}, timeout=300)
                cevap = y.json().get("cevap") or y.json().get("hata") or "Yanıt alınamadı."
            except (requests.RequestException, ValueError):
                cevap = "Model sunucusundan yanıt alınamadı. Lütfen tekrar deneyiniz."
        st.write(cevap)
    st.session_state.gecmis.append({"rol": "assistant", "icerik": cevap})
