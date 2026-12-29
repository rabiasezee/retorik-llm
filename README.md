# Retorik — Türkçe Hukuk Araştırma Asistanı

Qwen3-1.7B tabanlı, kaynak gösteren (RAG), çok turlu sohbet, PDF belge analizi, PDF rapor çıktısı, sesli komut ve LoRA / OpenVINO INT4 destekli Türkçe hukuk araştırma asistanı.

## Proje Yapısı

- `api/` — Flask tabanlı model, RAG ve PDF API'si:
  - `api/app.py`: `/saglik`, `/api/sor`, `/api/rag/ara`, `/api/rag/belge-ekle`, `/api/belge/yukle`, `/api/belge/ozetle`, `/api/belge/sor`, `/api/rapor/pdf`
  - `api/backends.py`: `TransformersBackend` (BF16/FP32 + PEFT LoRA adaptörü), `OpenVINOBackend` (INT4), `MockBackend` (yerel test)
  - `api/rag.py`: Türkçe Okapi BM25 tabanlı mevzuat/içtihat arama motoru
  - `api/pdf_service.py`: `pypdf` ile PDF okuma/parçalama ve `fpdf2` ile Türkçe UTF-8 PDF rapor oluşturma
  - `api/Dockerfile`: API konteyner tanımı
- `data/mevzuat_kaynaklari.json` — Başlangıç Türk hukuku mevzuat ve içtihat doğrulama kayıtları (TMK, TBK, HMK, İş Kanunu, İYUK, TCK).
- `ui/` — Streamlit arayüzü (`ui/app.py`, `ui/Dockerfile`, `ui/.streamlit/config.toml`).
- `training/` — QLoRA ince ayar ve kıyaslama araçları:
  - `training/qlora-baslangic.ipynb`: Colab GPU QLoRA eğitim defteri
  - `training/veri_dogrula.py`: JSONL şema, tekrar ve KVKK/PII doğrulama aracı
  - `training/benchmark.py`: BF16 vs OpenVINO INT4 gerçek hız ve RAM ölçüm aracı
  - `training/ornek-veri.jsonl`: Örnek veri biçimi (2 kayıt; gerçek eğitim için yeterli değildir)
- `tests/` — Otomatik `pytest` test paketi.
- `docker-compose.yml` — Yerel tam yığın (`llm-api` + `ui`) kurulumu.

## Yerelde Çalıştırma

### 1. Hızlı yerel test (model ağırlığı indirmeden `mock` arka ucuyla)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install flask==3.1.2 requests streamlit pypdf fpdf2 pytest psutil
```

Birinci terminalde:

```powershell
$env:MODEL_BACKEND = "mock"
.\.venv\Scripts\python.exe api/app.py
```

İkinci terminalde:

```powershell
$env:API_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run ui/app.py
```

### 2. Gerçek Qwen3-1.7B modeliyle çalıştırma (BF16 + opsiyonel LoRA)

```powershell
.\.venv\Scripts\python.exe -m pip install -r api/requirements-local.txt -r ui/requirements.txt
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"

$env:MODEL_BACKEND = "transformers"
$env:LORA_ADAPTER_PATH = ".\retorik-lora"   # Eğitilmiş adaptör varsa
.\.venv\Scripts\python.exe api/app.py
```

### 3. OpenVINO INT4 ile düşük RAM ve hızlı CPU çıkarımı

4 GB RAM'li makinelerde veya düşük maliyetli AWS CPU örneklerinde OpenVINO INT4 önerilir:

```powershell
.\.venv\Scripts\python.exe -m pip install -r api/requirements-openvino.txt
.\.venv\Scripts\optimum-cli.exe export openvino --model Qwen/Qwen3-1.7B --weight-format int4 ./models/qwen3-1.7b-ov-int4

$env:MODEL_BACKEND = "openvino"
$env:OPENVINO_MODEL_DIR = ".\models\qwen3-1.7b-ov-int4"
.\.venv\Scripts\python.exe api/app.py
```

BF16 ve OpenVINO INT4 gerçek hız/RAM kıyaslaması için:

```powershell
.\.venv\Scripts\python.exe training/benchmark.py --mode both
```

## Colab QLoRA Eğitimi

1. Kendi izinli, KVKK'ya uygun anonimleştirilmiş JSONL verinizi hazırlayın (`soru`, `cevap`, isteğe bağlı `kaynak`).
2. Yerelde doğrulayın: `.\.venv\Scripts\python.exe training/veri_dogrula.py veri.jsonl`
3. `training/qlora-baslangic.ipynb` defterini Google Colab'da GPU (T4/L4) ile çalıştırın.
4. Üretilen `retorik-lora.zip` dosyasını indirip `./retorik-lora/` klasörüne çıkarın ve `LORA_ADAPTER_PATH` ile API'ye bağlayın.

## Docker ve AWS Dağıtımı

Yerelde Docker Compose ile çalıştırmak için:

```powershell
docker compose up --build
```

> **AWS Notu:** Mevcut canlı AWS uygulaması bu geliştirme sırasında değiştirilmemiştir. Yeni sürümü AWS'e geçirmeden önce mevcut EC2/ECS kaynağında disk/RAM (OpenVINO INT4 için en az 4 GB RAM, BF16 için en az 8 GB RAM) kontrolü yapıp ayrı bir test ortamında doğrulamanız önerilir.

## Otomatik Testler

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
