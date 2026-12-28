"""Retorik document prototype. Not an upload endpoint; run in a limited worker."""
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
import re

from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 100
MAX_PAGE_CHARS = 20000


def read_pdf(data):
    """Return numbered text pages; refuse encrypted or over-limit documents."""
    if not data or len(data) > MAX_BYTES or not data.startswith(b'%PDF-'):
        raise ValueError('En fazla 10 MB boyutunda geçerli bir PDF yükleyiniz.')
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError('Şifreli PDF henüz desteklenmiyor.')
    if len(reader.pages) > MAX_PAGES:
        raise ValueError('İlk sürüm en fazla 100 sayfalık PDF destekler.')
    result = []
    for index, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or '').strip()
        if len(text) > MAX_PAGE_CHARS:
            raise ValueError(f'{index}. sayfanın metni işleme sınırını aşıyor.')
        result.append({'page': index, 'text': text, 'needs_ocr': not bool(text)})
    return result


def select_excerpts(pages, question, max_chars=2400):
    """Simple lexical retrieval; not semantic RAG or a whole-document summary."""
    terms = set(re.findall(r'[^\W_]{3,}', question.casefold(), flags=re.UNICODE))
    scored = []
    for page in pages:
        text = page['text']
        for start in range(0, len(text), 650):
            chunk = text[max(0, start-80):start+650]
            words = set(re.findall(r'[^\W_]{3,}', chunk.casefold(), flags=re.UNICODE))
            score = len(terms & words)
            if score:
                scored.append((score, page['page'], chunk))
    scored.sort(key=lambda x: -x[0])
    excerpts = []
    length = 0
    for _, page, chunk in scored:
        item = f'[Sayfa {page}] {chunk}'
        if length + len(item) + 2 > max_chars:
            continue
        excerpts.append(item)
        length += len(item) + 2
    return '\n\n'.join(excerpts)


def text_to_pdf(title, text, font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
    """Make a new Turkish text PDF, not a layout-preserving Office conversion."""
    if not text.strip() or len(text) > 100000 or len(title) > 200:
        raise ValueError('Metin veya başlık izin verilen sınırların dışında.')
    font_path = str(Path(font_path))
    if 'RetorikSans' not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont('RetorikSans', font_path))
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=44, leftMargin=44,
                            topMargin=48, bottomMargin=48, title=title)
    heading = ParagraphStyle('heading', fontName='RetorikSans', fontSize=19, leading=25,
                             textColor=colors.HexColor('#203a30'), spaceAfter=18)
    body = ParagraphStyle('body', fontName='RetorikSans', fontSize=10, leading=15,
                          textColor=colors.HexColor('#28332e'), spaceAfter=7, splitLongWords=1)
    items = [Paragraph(escape(title), heading)]
    for line in text.splitlines():
        if line.strip():
            items.append(Paragraph(escape(line), body))
        else:
            items.append(Spacer(1, 6))
    def footer(canvas, document):
        canvas.setFont('RetorikSans', 8)
        canvas.setFillColor(colors.HexColor('#64746a'))
        canvas.drawString(44, 28, 'RETORİK | Metin çıktısı')
        canvas.drawRightString(A4[0]-44, 28, str(document.page))
    doc.build(items, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
