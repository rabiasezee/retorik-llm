"""Retorik QLoRA eğitim verisi (JSONL) doğrulama ve kalite kontrol aracı."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


TCKN_RE = re.compile(r"\b[1-9][0-9]{10}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+90|0)?5[0-9]{2}[\s-]?[0-9]{3}[\s-]?[0-9]{2}[\s-]?[0-9]{2}\b")


def validate_jsonl(path: str | Path, max_chars: int = 3600) -> dict[str, Any]:
    """JSONL eğitim dosyasını şema, uzunluk, tekrar ve KVKK/PII açısından doğrular."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {file_path}")

    errors: list[str] = []
    warnings: list[str] = []
    seen_questions: set[str] = set()
    valid_rows = 0
    total_rows = 0
    with_sources = 0
    total_q_chars = 0
    total_a_chars = 0

    for line_no, raw_line in enumerate(file_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        total_rows += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Satır {line_no}: Geçersiz JSON ({exc}).")
            continue

        if not isinstance(row, dict):
            errors.append(f"Satır {line_no}: Kayıt bir JSON nesnesi olmalıdır.")
            continue

        soru = row.get("soru")
        cevap = row.get("cevap")
        kaynak = row.get("kaynak", "")

        if not isinstance(soru, str) or not soru.strip():
            errors.append(f"Satır {line_no}: 'soru' alanı boş veya metin değil.")
            continue
        if not isinstance(cevap, str) or not cevap.strip():
            errors.append(f"Satır {line_no}: 'cevap' alanı boş veya metin değil.")
            continue

        q_clean = soru.strip()
        a_clean = cevap.strip()
        combined = f"{q_clean}\n{a_clean}"

        if len(combined) > max_chars:
            warnings.append(
                f"Satır {line_no}: Toplam karakter uzunluğu ({len(combined)}) 1024 token sınırına yaklaşabilir."
            )

        q_key = q_clean.lower()
        if q_key in seen_questions:
            warnings.append(f"Satır {line_no}: Yinelenen soru tespit edildi.")
        seen_questions.add(q_key)

        if TCKN_RE.search(combined) or EMAIL_RE.search(combined) or PHONE_RE.search(combined):
            warnings.append(
                f"Satır {line_no}: Olası kişisel veri (TCKN/e-posta/telefon) tespit edildi; KVKK gereği anonimleştirin."
            )

        if isinstance(kaynak, str) and kaynak.strip():
            with_sources += 1

        valid_rows += 1
        total_q_chars += len(q_clean)
        total_a_chars += len(a_clean)

    if valid_rows < 2:
        errors.append("Eğitim/doğrulama ayrımı için en az 2 geçerli kayıt gereklidir.")
    elif valid_rows < 50:
        warnings.append(
            f"Yalnızca {valid_rows} kayıt bulundu. Anlamlı QLoRA ince ayarı için en az birkaç yüz kaliteli örnek önerilir."
        )

    return {
        "dosya": str(file_path),
        "gecerli": len(errors) == 0,
        "toplam_satir": total_rows,
        "gecerli_kayit": valid_rows,
        "kaynakli_kayit": with_sources,
        "ort_soru_karakter": round(total_q_chars / valid_rows, 1) if valid_rows else 0.0,
        "ort_cevap_karakter": round(total_a_chars / valid_rows, 1) if valid_rows else 0.0,
        "hatalar": errors,
        "uyarilar": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Retorik QLoRA JSONL veri kümesi doğrulayıcı")
    parser.add_argument("dosya", help="Doğrulanacak JSONL dosyasının yolu")
    parser.add_argument("--max-chars", type=int, default=3600, help="Uyarı verilecek azami karakter sayısı")
    args = parser.parse_args()

    rapor = validate_jsonl(args.dosya, max_chars=args.max_chars)
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    return 0 if rapor["gecerli"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
