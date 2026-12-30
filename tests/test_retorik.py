"""Retorik API, RAG, PDF, çok turlu sohbet, veri doğrulama ve kıyaslama testleri."""

from __future__ import annotations

import io
import json
import py_compile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from pypdf import PdfReader

from api.app import create_app
from api.backends import MockBackend, strip_thinking
from api.pdf_service import generate_report_pdf
from api.rag import LegalRagStore, tokenize_tr
from training.benchmark import run_benchmark
from training.veri_dogrula import validate_jsonl


@pytest.fixture()
def client():
    backend = MockBackend(model_id="Qwen/Qwen3-1.7B", adapter_path="./retorik-lora")
    app = create_app(backend=backend)
    app.config["TESTING"] = True
    return app.test_client()


def test_saglik_endpoint(client):
    resp = client.get("/saglik")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["durum"] == "hazir"
    assert data["model"] == "Qwen/Qwen3-1.7B"
    assert data["backend"] == "mock"
    assert data["adapter_yuklu"] is True
    assert data["rag_kaynak_sayisi"] >= 7


def test_sor_gecersiz_girdi_400(client):
    resp = client.post("/api/sor", json={"soru": "   "})
    assert resp.status_code == 400
    assert "hata" in resp.get_json()


def test_sor_geriye_donuk_uyumluluk_ve_rag(client):
    resp = client.post(
        "/api/sor",
        json={"soru": "Türk medeni hukukunda hak ehliyeti ile fiil ehliyeti arasındaki fark nedir?"},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data["cevap"], str) and data["cevap"].strip()
    assert len(data["kaynaklar"]) >= 1
    assert "TMK" in data["kaynaklar"][0]["baslik"]
    assert data["metrik"]["sohbet_turu"] == 1


def test_cok_turlu_sohbet_gecmisi(client):
    gecmis = [
        {"role": "user", "content": "Dava şartı nedir?"},
        {"role": "assistant", "content": "HMK m. 114 kapsamında mahkemece resen gözetilen koşullardır."},
    ]
    resp = client.post(
        "/api/sor",
        json={
            "soru": "Peki ilk itirazdan farkı nedir?",
            "gecmis": gecmis,
            "rag_kullan": True,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["metrik"]["sohbet_turu"] == 2
    assert any("HMK" in k["baslik"] for k in data["kaynaklar"])


def test_rag_arama_ve_belge_ekleme(client):
    add_resp = client.post(
        "/api/rag/belge-ekle",
        json={
            "baslik": "KVKK m. 5 — Kişisel Verilerin İşlenme Şartları",
            "kanun_no": "6698 sayılı KVKK",
            "madde": "m. 5",
            "icerik": "Kişisel veriler ilgili kişinin açık rızası olmaksızın işlenemez; kanunlarda açıkça öngörülmesi istisnadır.",
        },
    )
    assert add_resp.status_code == 201

    search_resp = client.get("/api/rag/ara?q=açık rıza kişisel veri KVKK")
    assert search_resp.status_code == 200
    payload = search_resp.get_json()
    assert payload["toplam"] >= 1
    assert "KVKK" in payload["kaynaklar"][0]["baslik"]


def test_pdf_yukle_ozetle_sor_ve_rapor_olustur(client):
    # Önce fpdf2 ile gerçek, metin içeren Türkçe bir test PDF'i üret
    sample_pdf = generate_report_pdf(
        baslik="Kira Sözleşmesi İnceleme Notu",
        mesajlar=[
            {
                "role": "user",
                "content": "Kiracı İstanbul Kadıköy adresindeki konut için aylık 25.000 TL kira bedeli ödeyecektir. Sözleşme süresi 1 yıldır.",
            }
        ],
    )
    assert sample_pdf.startswith(b"%PDF-")

    # 1) PDF yükle
    upload_resp = client.post(
        "/api/belge/yukle",
        data={"dosya": (io.BytesIO(sample_pdf), "kira_sozlesmesi.pdf")},
        content_type="multipart/form-data",
    )
    assert upload_resp.status_code == 201
    belge = upload_resp.get_json()["belge"]
    belge_id = belge["belge_id"]
    assert belge["sayfa_sayisi"] >= 1
    assert belge["karakter_sayisi"] > 20

    # 2) PDF özetle
    sum_resp = client.post("/api/belge/ozetle", json={"belge_id": belge_id})
    assert sum_resp.status_code == 200
    assert sum_resp.get_json()["ozet"]

    # 3) PDF üzerinden soru sor
    qa_resp = client.post(
        "/api/belge/sor",
        json={"belge_id": belge_id, "soru": "Kira bedeli ve sözleşme süresi nedir?"},
    )
    assert qa_resp.status_code == 200
    qa_data = qa_resp.get_json()
    assert qa_data["cevap"]
    assert len(qa_data["kaynaklar"]) >= 1

    # 4) Sohbetten PDF rapor üret ve pypdf ile tekrar oku
    rep_resp = client.post(
        "/api/rapor/pdf",
        json={
            "baslik": "Türkçe Karakter Testi: ğüşiöç İĞÜŞÖÇ",
            "mesajlar": [
                {"role": "user", "content": "Hak ehliyeti nedir?"},
                {"role": "assistant", "content": "TMK m. 8 uyarınca her insanın hak ehliyeti vardır."},
            ],
            "kaynaklar": [
                {"baslik": "TMK m. 8", "kanun_no": "4721 sayılı TMK", "madde": "m. 8", "url": "https://www.mevzuat.gov.tr"}
            ],
        },
    )
    assert rep_resp.status_code == 200
    assert rep_resp.mimetype == "application/pdf"
    reader = PdfReader(io.BytesIO(rep_resp.data))
    extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "RETOR" in extracted.upper()
    assert "TMK" in extracted


def test_pdf_olmayan_dosya_reddedilir(client):
    resp = client.post(
        "/api/belge/yukle",
        data={"dosya": (io.BytesIO(b"merhaba"), "not.txt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_strip_thinking_ve_turkce_tokenizer():
    assert strip_thinking("<think>iç düşünce</think>Net cevap.") == "Net cevap."
    tokens = tokenize_tr("İSTANBUL'da İş Kanunu m. 17 fesih bildirimi")
    assert "istanbul" in tokens
    assert "fesih" in tokens


def test_veri_dogrula_ornek_ve_pii(tmp_path):
    ornek_rapor = validate_jsonl(PROJECT_ROOT / "training" / "ornek-veri.jsonl")
    assert ornek_rapor["gecerli"] is True
    assert ornek_rapor["gecerli_kayit"] == 2
    assert len(ornek_rapor["uyarilar"]) >= 1  # Az kayıt uyarısı

    pii_file = tmp_path / "pii.jsonl"
    pii_file.write_text(
        json.dumps({"soru": "TC 12345678901 için dava açılır mı?", "cevap": "Örnek cevap."})
        + "\n"
        + json.dumps({"soru": "İkinci soru", "cevap": "İkinci cevap"}),
        encoding="utf-8",
    )
    pii_rapor = validate_jsonl(pii_file)
    assert any("KVKK" in u for u in pii_rapor["uyarilar"])


def test_notebook_json_ve_ui_sozdizimi():
    nb_path = PROJECT_ROOT / "training" / "qlora-baslangic.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    # UI ve API dosyalarının sözdizimi kontrolü
    for py_file in [
        PROJECT_ROOT / "ui" / "app.py",
        PROJECT_ROOT / "api" / "app.py",
        PROJECT_ROOT / "api" / "backends.py",
        PROJECT_ROOT / "api" / "rag.py",
        PROJECT_ROOT / "api" / "pdf_service.py",
        PROJECT_ROOT / "training" / "veri_dogrula.py",
        PROJECT_ROOT / "training" / "benchmark.py",
    ]:
        py_compile.compile(str(py_file), doraise=True)


def test_benchmark_eksik_model_durumunda_sahte_sonuc_uretmez(tmp_path):
    rapor = run_benchmark(
        model_id="Qwen/Qwen3-1.7B",
        openvino_dir=str(tmp_path / "yok-klasor"),
        mode="openvino",
    )
    ov_res = rapor["sonuclar"]["openvino_int4"]
    assert ov_res["durum"] == "calistirilamadi"
    assert "bulunamadı" in ov_res["neden"]


def test_akis_ndjson_ve_cevap_modlari(client):
    resp = client.post(
        "/api/akis",
        json={"soru": "HMK dava şartı nedir?", "mod": "kisa", "alan": "hukuk", "rag_kullan": True},
    )
    assert resp.status_code == 200
    assert resp.mimetype == "application/x-ndjson"
    lines = [json.loads(line) for line in resp.data.decode("utf-8").splitlines() if line.strip()]
    assert lines[0]["durum"] == "basladi"
    assert len(lines[0]["kaynaklar"]) >= 1
    assert any("metin" in item for item in lines)
    assert lines[-1]["durum"] == "bitti"

    bad_mode = client.post("/api/sor", json={"soru": "Test", "mod": "gecersiz"})
    assert bad_mode.status_code == 400


def test_gemini_backend_anahtarsiz_hata_verir():
    from api.backends import GeminiBackend

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiBackend(api_key="")
