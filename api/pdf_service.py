"""PDF metin çıkarma, belge içi arama/özetleme hazırlığı ve Türkçe PDF rapor üretimi."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fpdf import FPDF
from pypdf import PdfReader

from api.rag import LegalRagStore


FONT_CANDIDATES = [
    # Windows sistem yazı tipleri (Türkçe UTF-8 destekli)
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    # Linux / Docker yazı tipleri
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]

FONT_BOLD_CANDIDATES = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]

TR_ASCII_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _find_font(candidates: list[str]) -> str | None:
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


@dataclass
class UploadedPdfDocument:
    """Yüklenen bir PDF belgesinin çıkarılmış sayfa metinleri ve arama indeksi."""

    doc_id: str
    filename: str
    pages: list[str]
    total_chars: int
    rag_store: LegalRagStore = field(repr=False)

    def metadata(self) -> dict[str, Any]:
        return {
            "belge_id": self.doc_id,
            "dosya_adi": self.filename,
            "sayfa_sayisi": len(self.pages),
            "karakter_sayisi": self.total_chars,
            "parca_sayisi": len(self.rag_store.documents),
        }

    def excerpt_for_summary(self, max_chars: int = 5000) -> str:
        """Özetleme için belge başından ve sayfalarından dengeli metin alır."""
        parts: list[str] = []
        used = 0
        for idx, page_text in enumerate(self.pages, start=1):
            if not page_text.strip():
                continue
            prefix = f"[Sayfa {idx}] "
            remaining = max_chars - used - len(prefix)
            if remaining <= 0:
                break
            chunk = page_text.strip()[:remaining]
            parts.append(prefix + chunk)
            used += len(prefix) + len(chunk) + 2
        return "\n\n".join(parts)


class PdfDocumentManager:
    """Oturum içi yüklenen PDF belgelerini yönetir."""

    def __init__(self, max_documents: int = 20):
        self.max_documents = max_documents
        self._docs: dict[str, UploadedPdfDocument] = {}

    def ingest_pdf(self, pdf_bytes: bytes, filename: str) -> UploadedPdfDocument:
        """PDF baytlarından metin çıkarır ve belge içi RAG indeksi oluşturur."""
        if not pdf_bytes:
            raise ValueError("Boş PDF dosyası yüklendi.")
        try:
            reader = PdfReader(io.BytesIO(pdf_bytes))
        except Exception as exc:
            raise ValueError(f"PDF dosyası okunamadı: {exc}") from exc

        pages: list[str] = []
        for page in reader.pages:
            text = (page.extract_text() or "").strip()
            pages.append(text)

        total_chars = sum(len(p) for p in pages)
        if total_chars == 0:
            raise ValueError(
                "PDF içinden metin çıkarılamadı. Belge taranmış görüntü olabilir (OCR gerektirir)."
            )

        doc_id = f"pdf-{uuid4().hex[:10]}"
        store = LegalRagStore()
        for page_no, page_text in enumerate(pages, start=1):
            if not page_text:
                continue
            store.add_document(
                baslik=f"{filename} · Sayfa {page_no}",
                icerik=page_text,
                kaynak_turu="pdf_belge",
                kanun_no=filename,
                madde=f"Sayfa {page_no}",
                url="",
                guncelleme_notu="Kullanıcı tarafından yüklenen PDF belgesinden alınmıştır.",
                doc_id=f"{doc_id}-s{page_no}",
                chunk_size=850,
            )

        if len(self._docs) >= self.max_documents:
            oldest_key = next(iter(self._docs))
            del self._docs[oldest_key]

        doc = UploadedPdfDocument(
            doc_id=doc_id,
            filename=Path(filename).name or "belge.pdf",
            pages=pages,
            total_chars=total_chars,
            rag_store=store,
        )
        self._docs[doc_id] = doc
        return doc

    def get(self, doc_id: str) -> UploadedPdfDocument | None:
        return self._docs.get(doc_id)

    def list_documents(self) -> list[dict[str, Any]]:
        return [doc.metadata() for doc in self._docs.values()]


def generate_report_pdf(
    baslik: str,
    mesajlar: list[dict[str, Any]],
    kaynaklar: list[dict[str, Any]] | None = None,
    alt_not: str = "Bu rapor Retorik hukuk araştırma asistanı ile oluşturulmuştur. Hukuki görüş niteliği taşımaz; mevzuat ve içtihatları resmî kaynaklardan doğrulayınız.",
) -> bytes:
    """Sohbet geçmişi ve kaynaklardan Türkçe karakter destekli PDF araştırma raporu üretir."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    regular_font = _find_font(FONT_CANDIDATES)
    bold_font = _find_font(FONT_BOLD_CANDIDATES)
    unicode_ready = False

    if regular_font:
        pdf.add_font("RetorikFont", "", regular_font)
        if bold_font:
            pdf.add_font("RetorikFont", "B", bold_font)
        else:
            pdf.add_font("RetorikFont", "B", regular_font)
        font_family = "RetorikFont"
        unicode_ready = True
    else:
        font_family = "Helvetica"

    def clean(text: str) -> str:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        return normalized if unicode_ready else normalized.translate(TR_ASCII_MAP)

    # Başlık şeridi
    pdf.set_fill_color(23, 45, 37)  # Retorik koyu yeşil
    pdf.set_text_color(244, 240, 230)
    pdf.set_font(font_family, "B", 15)
    pdf.cell(0, 12, clean("RETORİK · Hukuki Araştırma Raporu"), new_x="LMARGIN", new_y="NEXT", fill=True)
    pdf.ln(3)

    pdf.set_text_color(32, 58, 48)
    pdf.set_font(font_family, "B", 12)
    pdf.multi_cell(0, 7, clean(baslik or "Araştırma Oturumu"))
    pdf.set_font(font_family, "", 9)
    pdf.set_text_color(100, 116, 106)
    tarih = datetime.now().strftime("%d.%m.%Y %H:%M")
    pdf.cell(0, 6, clean(f"Oluşturulma tarihi: {tarih}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Mesajlar
    for msg in mesajlar:
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        label = "Soru (Kullanıcı)" if role == "user" else "Yanıt (Retorik)"
        pdf.set_font(font_family, "B", 10)
        if role == "user":
            pdf.set_text_color(23, 45, 37)
        else:
            pdf.set_text_color(120, 88, 35)
        pdf.cell(0, 6, clean(label), new_x="LMARGIN", new_y="NEXT")

        pdf.set_font(font_family, "", 10)
        pdf.set_text_color(30, 35, 32)
        pdf.multi_cell(0, 5.5, clean(content))
        pdf.ln(3)

    # Kaynaklar bölümü
    if kaynaklar:
        pdf.ln(2)
        pdf.set_font(font_family, "B", 11)
        pdf.set_text_color(23, 45, 37)
        pdf.cell(0, 7, clean("Kullanılan Kaynaklar"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(font_family, "", 9)
        pdf.set_text_color(50, 60, 55)
        for idx, src in enumerate(kaynaklar, start=1):
            line = f"[{idx}] {src.get('baslik', '')}"
            meta = " · ".join(filter(None, [src.get("kanun_no"), src.get("madde")]))
            if meta:
                line += f" ({meta})"
            if src.get("url"):
                line += f" — {src['url']}"
            pdf.multi_cell(0, 5, clean(line))
            pdf.ln(1)

    # Alt uyarı notu
    pdf.ln(4)
    pdf.set_font(font_family, "", 8)
    pdf.set_text_color(110, 115, 110)
    pdf.multi_cell(0, 4.5, clean(alt_not))

    return bytes(pdf.output())
