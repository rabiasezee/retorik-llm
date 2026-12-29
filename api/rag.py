"""Türkçe hukuk mevzuatı ve içtihat kaynakları için hafif BM25 tabanlı RAG motoru."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4


TR_LOWER_MAP = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")
TOKEN_RE = re.compile(r"[a-z0-9çğıöşü]+", flags=re.IGNORECASE)

TR_STOPWORDS = {
    "ve", "veya", "ile", "için", "bir", "bu", "şu", "o", "de", "da", "mi", "mı", "mu", "mü",
    "ne", "nedir", "nasıl", "neden", "hangi", "kim", "kime", "göre", "olarak", "daha", "en",
    "çok", "az", "her", "hiç", "ise", "ancak", "fakat", "ama", "çünkü", "gibi", "kadar",
    "olan", "olup", "olması", "arasında", "arasındaki", "hakkında", "ilgili", "üzerine",
    "kapsamında", "açıkla", "açıklayınız", "anlat", "özetle", "örnek", "ver", "nedir",
}


def tr_lower(text: str) -> str:
    """Türkçe büyük/küçük harf dönüşümü (I->ı, İ->i)."""
    return text.translate(TR_LOWER_MAP).lower()


def tokenize_tr(text: str) -> list[str]:
    """Türkçe metni normalize edip arama terimlerine ayırır."""
    lowered = tr_lower(text)
    raw_tokens = TOKEN_RE.findall(lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 or tok in TR_STOPWORDS:
            continue
        tokens.append(tok)
        # Türkçe ekler için basit kök önek desteği (örn. ehliyeti -> ehliyet)
        if len(tok) >= 6:
            tokens.append(tok[:5])
    return tokens


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Uzun metinleri cümle/paragraf sınırlarına dikkat ederek parçalara böler."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(total, start + chunk_size)
        if end < total:
            split_pos = cleaned.rfind(". ", start + chunk_size // 2, end)
            if split_pos != -1:
                end = split_pos + 1
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= total:
            break
        start = max(end - overlap, start + 1)
    return chunks


@dataclass
class LegalDocument:
    """RAG indeksindeki tek bir kaynak parçası."""

    id: str
    baslik: str
    icerik: str
    kaynak_turu: str = "mevzuat"
    kanun_no: str = ""
    madde: str = ""
    url: str = ""
    guncelleme_notu: str = "Resmî mevzuat ve içtihat kaynaklarından güncelliğini doğrulayınız."
    tokens: list[str] = field(default_factory=list, repr=False)

    def to_citation(self, score: float) -> dict[str, Any]:
        alinti = self.icerik[:360] + ("…" if len(self.icerik) > 360 else "")
        return {
            "id": self.id,
            "baslik": self.baslik,
            "kaynak_turu": self.kaynak_turu,
            "kanun_no": self.kanun_no,
            "madde": self.madde,
            "url": self.url,
            "guncelleme_notu": self.guncelleme_notu,
            "alinti": alinti,
            "skor": round(score, 4),
        }


class LegalRagStore:
    """Okapi BM25 tabanlı Türkçe hukuk kaynak arama motoru."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: list[LegalDocument] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 0.0

    def _rebuild_stats(self) -> None:
        self._df.clear()
        total_len = 0
        for doc in self.documents:
            total_len += len(doc.tokens)
            for term in set(doc.tokens):
                self._df[term] = self._df.get(term, 0) + 1
        self._avgdl = (total_len / len(self.documents)) if self.documents else 0.0

    def add_document(
        self,
        baslik: str,
        icerik: str,
        kaynak_turu: str = "mevzuat",
        kanun_no: str = "",
        madde: str = "",
        url: str = "",
        guncelleme_notu: str = "Resmî mevzuat ve içtihat kaynaklarından güncelliğini doğrulayınız.",
        doc_id: str | None = None,
        chunk_size: int = 900,
    ) -> list[str]:
        """Bir kaynağı parçalayıp indekse ekler, oluşturulan kimlikleri döndürür."""
        chunks = chunk_text(icerik, chunk_size=chunk_size)
        added_ids: list[str] = []
        base_id = doc_id or f"doc-{uuid4().hex[:10]}"
        for idx, part in enumerate(chunks, start=1):
            cid = base_id if len(chunks) == 1 else f"{base_id}-p{idx}"
            searchable = f"{baslik} {kanun_no} {madde} {part}"
            doc = LegalDocument(
                id=cid,
                baslik=baslik if len(chunks) == 1 else f"{baslik} (Bölüm {idx})",
                icerik=part,
                kaynak_turu=kaynak_turu,
                kanun_no=kanun_no,
                madde=madde,
                url=url,
                guncelleme_notu=guncelleme_notu,
                tokens=tokenize_tr(searchable),
            )
            self.documents.append(doc)
            added_ids.append(cid)
        self._rebuild_stats()
        return added_ids

    def load_from_json(self, json_path: str | Path) -> int:
        """JSON dosyasından mevzuat/içtihat kayıtlarını yükler."""
        path = Path(json_path)
        if not path.exists():
            return 0
        raw_items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list):
            raise ValueError("RAG kaynak JSON dosyası bir liste olmalıdır.")
        count = 0
        for item in raw_items:
            if not isinstance(item, dict) or not item.get("icerik"):
                continue
            self.add_document(
                baslik=str(item.get("baslik", "Adsız Kaynak")),
                icerik=str(item["icerik"]),
                kaynak_turu=str(item.get("kaynak_turu", "mevzuat")),
                kanun_no=str(item.get("kanun_no", "")),
                madde=str(item.get("madde", "")),
                url=str(item.get("url", "")),
                guncelleme_notu=str(
                    item.get(
                        "guncelleme_notu",
                        "Resmî mevzuat ve içtihat kaynaklarından güncelliğini doğrulayınız.",
                    )
                ),
                doc_id=item.get("id"),
            )
            count += 1
        return count

    def search(self, query: str, top_k: int = 3, min_score: float = 0.25) -> list[dict[str, Any]]:
        """Sorguya en uygun hukuk kaynaklarını BM25 ile döndürür."""
        if not self.documents or not query.strip():
            return []
        query_tokens = tokenize_tr(query)
        if not query_tokens:
            return []

        n_docs = len(self.documents)
        scored: list[tuple[float, LegalDocument]] = []
        for doc in self.documents:
            if not doc.tokens:
                continue
            tf_map: dict[str, int] = {}
            for t in doc.tokens:
                tf_map[t] = tf_map.get(t, 0) + 1

            dl = len(doc.tokens)
            score = 0.0
            for q_term in set(query_tokens):
                tf = tf_map.get(q_term, 0)
                if tf == 0:
                    continue
                df = self._df.get(q_term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1.0)))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)

            if score >= min_score:
                scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc.to_citation(score) for score, doc in scored[:top_k]]

    @staticmethod
    def build_context_block(sources: list[dict[str, Any]]) -> str:
        """Model sistem istemine eklenecek kaynak bağlamı bloğunu oluşturur."""
        if not sources:
            return ""
        lines = [
            "Aşağıda sorguyla ilişkili doğrulanmış kaynak özetleri yer almaktadır. "
            "Yanıtında yalnızca bu kaynaklara ve bilinen temel hukuk ilkelerine dayan; "
            "kaynakta bulunmayan madde numarası, tarih veya Yargıtay karar numarası UYDURMA. "
            "İlgili bilgiye [Kaynak 1], [Kaynak 2] biçiminde atıf yap:"
        ]
        for idx, src in enumerate(sources, start=1):
            meta = " · ".join(filter(None, [src.get("kanun_no"), src.get("madde")]))
            header = f"[Kaynak {idx}] {src.get('baslik', '')}"
            if meta:
                header += f" ({meta})"
            lines.append(f"{header}: {src.get('alinti', '')}")
        return "\n".join(lines)
