"""Retorik Hukuk Araştırma Asistanı — Flask API."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, Response, jsonify, request, stream_with_context

from api.backends import BaseBackend, create_backend_from_env
from api.pdf_service import PdfDocumentManager, generate_report_pdf
from api.rag import LegalRagStore


DEFAULT_RAG_PATH = PROJECT_ROOT / "data" / "mevzuat_kaynaklari.json"

MODE_LIMITS = {"kisa": 160, "standart": 320, "detayli": 512}
MODE_STYLES = {
    "kisa": "Soruyu doğrudan anla ve 3-5 net Türkçe cümleyle özlü şekilde cevapla.",
    "standart": "Soruyu dikkatlice analiz et. Önce net cevabı ver, ardından gerekçesini ve önemli ayrıntıları düzgün Türkçe ile açıkla.",
    "detayli": "Soruyu kapsamlı analiz et. Başlıklar, gerekçeler, örnekler ve varsa istisnalar kullanarak açık ve akıcı Türkçe ile yanıtla.",
}

LEGAL_SYSTEM_PROMPT = (
    "Sen Retorik adlı uzman bir Türkçe hukuk araştırma asistanısın. "
    "Kullanıcının sorusunu dikkatle oku, tam olarak ne sorulduğunu anla ve yalnızca doğal, akıcı, dilbilgisi kurallarına uygun Türkçe ile yanıt ver. "
    "Başka dilde kelime veya alakasız eklemeler yapma. "
    "Emin olmadığın veya verilen kaynaklarda bulunmayan kanun maddesi, tarih ya da Yargıtay/Danıştay karar numarasını ASLA uydurma. "
    "Verilen kaynaklara [Kaynak 1], [Kaynak 2] biçiminde atıf yap; bilgi eksikse bunu açıkça belirt."
)

GENERAL_SYSTEM_PROMPT = (
    "Sen Retorik adlı bir Türkçe araştırma asistanısın. "
    "Kullanıcının sorusunu dikkatle oku, doğrudan soruya odaklan ve yalnızca doğal, akıcı, doğru Türkçe ile yanıt ver. "
    "Bilmediğin konularda bilgi uydurma."
)


def _sanitize_history(raw_history: Any, max_turns: int = 8) -> list[dict[str, str]]:
    """İstemciden gelen sohbet geçmişini doğrular ve son N turu korur."""
    if not isinstance(raw_history, list):
        return []
    cleaned: list[dict[str, str]] = []
    for item in raw_history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()[:2500]})
    return cleaned[-(max_turns * 2) :]


def create_app(
    backend: BaseBackend | None = None,
    rag_store: LegalRagStore | None = None,
    pdf_manager: PdfDocumentManager | None = None,
) -> Flask:
    """Retorik Flask uygulamasını oluşturur (test ve üretim için yapılandırılabilir)."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_CONTENT_LENGTH", str(16 * 1024 * 1024)))

    if rag_store is None:
        rag_store = LegalRagStore()
        rag_path = Path(os.environ.get("RAG_DATA_PATH", str(DEFAULT_RAG_PATH)))
        rag_store.load_from_json(rag_path)

    if pdf_manager is None:
        pdf_manager = PdfDocumentManager()

    state: dict[str, Any] = {
        "backend": backend,
        "rag": rag_store,
        "pdf": pdf_manager,
    }

    def get_backend() -> BaseBackend:
        if state["backend"] is None:
            print("Model arka ucu yükleniyor...", flush=True)
            state["backend"] = create_backend_from_env()
            print("Model arka ucu hazır.", flush=True)
        return state["backend"]

    def _prepare_chat_payload(veri: Any) -> tuple[list[dict[str, str]], list[dict[str, Any]], int]:
        if not isinstance(veri, dict) or not isinstance(veri.get("soru"), str) or not veri["soru"].strip():
            raise ValueError("JSON gövdesinde geçerli bir soru alanı gerekli.")

        soru = veri["soru"].strip()
        alan = str(veri.get("alan", "hukuk")).strip().lower()
        mod = str(veri.get("mod", "standart")).strip().lower()
        if mod not in MODE_LIMITS:
            raise ValueError("Geçersiz cevap modu. 'kisa', 'standart' veya 'detayli' kullanın.")

        rag_kullan = bool(veri.get("rag_kullan", True))
        rag_top_k = max(1, min(int(veri.get("rag_top_k", 3)), 6))
        belge_id = veri.get("belge_id")
        default_tokens = MODE_LIMITS[mod]
        max_new_tokens = max(64, min(int(veri.get("max_new_tokens", default_tokens)), 1024))
        gecmis = _sanitize_history(veri.get("gecmis"))

        kaynaklar: list[dict[str, Any]] = []
        if belge_id:
            doc = state["pdf"].get(str(belge_id))
            if doc is None:
                raise LookupError("Belirtilen PDF belgesi bulunamadı.")
            kaynaklar.extend(doc.rag_store.search(soru, top_k=rag_top_k, min_score=0.05))

        if rag_kullan:
            rag_hits = state["rag"].search(soru, top_k=rag_top_k)
            kaynaklar.extend(rag_hits)

        is_general = alan in {"genel", "genel araştırma", "genel arastirma"}
        base_prompt = GENERAL_SYSTEM_PROMPT if is_general else LEGAL_SYSTEM_PROMPT
        system_prompt = f"{base_prompt} {MODE_STYLES[mod]}"
        context_block = LegalRagStore.build_context_block(kaynaklar)
        if context_block:
            system_prompt = f"{system_prompt}\n\n{context_block}"

        mesajlar: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        mesajlar.extend(gecmis)
        mesajlar.append({"role": "user", "content": soru})
        return mesajlar, kaynaklar, max_new_tokens

    @app.get("/saglik")
    def saglik():
        info = get_backend().info()
        return jsonify(
            durum="hazir",
            surum="v4",
            rag=True,
            model=info.get("model"),
            backend=info.get("backend"),
            dtype=info.get("dtype"),
            adapter_yuklu=info.get("adapter_loaded", False),
            adapter_yolu=info.get("adapter_path"),
            bellek_mb=info.get("memory_mb", 0.0),
            rag_kaynak_sayisi=len(state["rag"].documents),
            yuklu_pdf_sayisi=len(state["pdf"].list_documents()),
        )

    @app.post("/api/sor")
    def sor():
        try:
            mesajlar, kaynaklar, max_new_tokens = _prepare_chat_payload(request.get_json(silent=True))
        except LookupError as exc:
            return jsonify(hata=str(exc)), 404
        except (ValueError, TypeError) as exc:
            return jsonify(hata=str(exc)), 400

        try:
            sonuc = get_backend().generate(mesajlar, max_new_tokens=max_new_tokens)
        except ValueError as exc:
            return jsonify(hata=str(exc)), 400
        except Exception as exc:
            return jsonify(hata=f"Model yanıt üretemedi: {exc}"), 500

        return jsonify(
            cevap=sonuc["text"],
            kaynaklar=kaynaklar,
            metrik={
                "sure_sn": sonuc["elapsed_sec"],
                "girdi_token": sonuc["input_tokens"],
                "cikti_token": sonuc["output_tokens"],
                "bellek_mb": sonuc["memory_mb"],
                "backend": get_backend().backend_type,
                "sohbet_turu": len([m for m in mesajlar if m["role"] == "user"]),
            },
        )

    @app.post("/api/akis")
    def akis():
        """NDJSON akışlı yanıt uç noktası (retorik-v3 uyumlu + RAG kaynaklı)."""
        try:
            mesajlar, kaynaklar, max_new_tokens = _prepare_chat_payload(request.get_json(silent=True))
        except LookupError as exc:
            return jsonify(hata=str(exc)), 404
        except (ValueError, TypeError) as exc:
            return jsonify(hata=str(exc)), 400

        def events():
            yield json.dumps({"durum": "basladi", "kaynaklar": kaynaklar}, ensure_ascii=False) + "\n"
            try:
                for chunk in get_backend().stream_generate(mesajlar, max_new_tokens=max_new_tokens):
                    if chunk:
                        yield json.dumps({"metin": chunk}, ensure_ascii=False) + "\n"
                yield json.dumps({"durum": "bitti"}, ensure_ascii=False) + "\n"
            except Exception as exc:
                yield json.dumps({"hata": str(exc)}, ensure_ascii=False) + "\n"

        return Response(
            stream_with_context(events()),
            mimetype="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/rag/ara")
    def rag_ara():
        q = request.args.get("q", "").strip()
        top_k = max(1, min(int(request.args.get("top_k", 3)), 10))
        if not q:
            return jsonify(hata="Arama için 'q' parametresi gerekli."), 400
        sonuclar = state["rag"].search(q, top_k=top_k)
        return jsonify(sorgu=q, kaynaklar=sonuclar, toplam=len(sonuclar))

    @app.post("/api/rag/belge-ekle")
    def rag_belge_ekle():
        veri = request.get_json(silent=True)
        if not isinstance(veri, dict) or not isinstance(veri.get("icerik"), str) or not veri["icerik"].strip():
            return jsonify(hata="Geçerli 'icerik' alanı gerekli."), 400
        eklenenler = state["rag"].add_document(
            baslik=str(veri.get("baslik", "Özel Hukuki Kaynak")).strip() or "Özel Hukuki Kaynak",
            icerik=veri["icerik"].strip(),
            kaynak_turu=str(veri.get("kaynak_turu", "mevzuat")).strip(),
            kanun_no=str(veri.get("kanun_no", "")).strip(),
            madde=str(veri.get("madde", "")).strip(),
            url=str(veri.get("url", "")).strip(),
        )
        return jsonify(durum="eklendi", parca_kimlikleri=eklenenler, toplam_kaynak=len(state["rag"].documents)), 201

    @app.get("/api/belge/liste")
    def belge_liste():
        return jsonify(belgeler=state["pdf"].list_documents())

    @app.post("/api/belge/yukle")
    def belge_yukle():
        if "dosya" not in request.files:
            return jsonify(hata="Multipart formda 'dosya' alanı ile PDF gönderiniz."), 400
        dosya = request.files["dosya"]
        filename = dosya.filename or "belge.pdf"
        if not filename.lower().endswith(".pdf"):
            return jsonify(hata="Yalnızca PDF (.pdf) dosyaları desteklenir."), 400
        try:
            doc = state["pdf"].ingest_pdf(dosya.read(), filename)
        except ValueError as exc:
            return jsonify(hata=str(exc)), 400
        return jsonify(durum="yuklendi", belge=doc.metadata()), 201

    @app.post("/api/belge/ozetle")
    def belge_ozetle():
        veri = request.get_json(silent=True) or {}
        belge_id = str(veri.get("belge_id", "")).strip()
        doc = state["pdf"].get(belge_id)
        if doc is None:
            return jsonify(hata="Özetlenecek PDF belgesi bulunamadı."), 404

        excerpt = doc.excerpt_for_summary(max_chars=5000)
        mesajlar = [
            {
                "role": "system",
                "content": (
                    f"{LEGAL_SYSTEM_PROMPT}\n\n"
                    "Kullanıcının yüklediği belgeden alınan metni maddeler hâlinde özetle: "
                    "belgenin konusu, taraflar/ilgililer, temel talepler veya hükümler, önemli tarihler ve dikkat edilmesi gereken riskler. "
                    "Belgede geçmeyen hiçbir bilgiyi ekleme."
                ),
            },
            {
                "role": "user",
                "content": f"Belge adı: {doc.filename}\n\nMetin:\n{excerpt}",
            },
        ]
        try:
            sonuc = get_backend().generate(mesajlar, max_new_tokens=512)
        except Exception as exc:
            return jsonify(hata=f"Belge özetlenemedi: {exc}"), 500

        return jsonify(
            belge=doc.metadata(),
            ozet=sonuc["text"],
            metrik={
                "sure_sn": sonuc["elapsed_sec"],
                "bellek_mb": sonuc["memory_mb"],
            },
        )

    @app.post("/api/belge/sor")
    def belge_sor():
        veri = request.get_json(silent=True) or {}
        belge_id = str(veri.get("belge_id", "")).strip()
        soru = str(veri.get("soru", "")).strip()
        if not belge_id or not soru:
            return jsonify(hata="'belge_id' ve 'soru' alanları zorunludur."), 400
        doc = state["pdf"].get(belge_id)
        if doc is None:
            return jsonify(hata="PDF belgesi bulunamadı."), 404

        kaynaklar = doc.rag_store.search(soru, top_k=3, min_score=0.05)
        if not kaynaklar:
            # Hiç terim eşleşmezse ilk sayfayı bağlam olarak ver
            kaynaklar = [doc.rag_store.documents[0].to_citation(0.1)] if doc.rag_store.documents else []

        context_block = LegalRagStore.build_context_block(kaynaklar)
        mesajlar = [
            {"role": "system", "content": f"{LEGAL_SYSTEM_PROMPT}\n\n{context_block}"},
            {"role": "user", "content": f"Yüklenen '{doc.filename}' belgesine göre yanıtla: {soru}"},
        ]
        try:
            sonuc = get_backend().generate(mesajlar, max_new_tokens=384)
        except Exception as exc:
            return jsonify(hata=f"Belge sorusu yanıtlanamadı: {exc}"), 500

        return jsonify(
            belge=doc.metadata(),
            cevap=sonuc["text"],
            kaynaklar=kaynaklar,
            metrik={
                "sure_sn": sonuc["elapsed_sec"],
                "bellek_mb": sonuc["memory_mb"],
            },
        )

    @app.post("/api/rapor/pdf")
    def rapor_pdf():
        veri = request.get_json(silent=True)
        if not isinstance(veri, dict) or not isinstance(veri.get("mesajlar"), list) or not veri["mesajlar"]:
            return jsonify(hata="PDF raporu için en az bir mesaj içeren 'mesajlar' listesi gerekli."), 400

        baslik = str(veri.get("baslik", "Hukuki Araştırma Raporu")).strip()
        kaynaklar = veri.get("kaynaklar") if isinstance(veri.get("kaynaklar"), list) else []
        pdf_bytes = generate_report_pdf(baslik=baslik, mesajlar=veri["mesajlar"], kaynaklar=kaynaklar)
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="retorik-rapor.pdf"'},
        )

    return app


if __name__ == "__main__":
    application = create_app()
    host = os.environ.get("API_HOST", "0.0.0.0")
    port = int(os.environ.get("API_PORT", "8000"))
    application.run(host=host, port=port)
