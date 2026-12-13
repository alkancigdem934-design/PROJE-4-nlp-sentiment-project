# AI Destekli Müşteri Yorum Analiz Sistemi

Türkçe dahil çok dilli müşteri yorumlarını pozitif, negatif veya nötr olarak sınıflandıran örnek ürün prototipi. FastAPI model API'sini, Streamlit ise kullanıcı arayüzünü sağlar.

## Kullanılan model

Varsayılan model: [`lxyuan/distilbert-base-multilingual-cased-sentiments-student`](https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student). Bu, DistilBERT tabanlı, çok dilli ve duygu analizi için ince ayarlanmış bir modeldir. İlk backend başlangıcında model Hugging Face'ten indirilir; internet bağlantısı ve model dosyalarını saklayacak disk alanı gerekir.

## Yerel kurulum

Python 3.10 veya üzeri gerekir. Komutları proje kök klasöründe çalıştırın.

1. Sanal ortam oluşturun ve bağımlılıkları yükleyin:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

   Bu komut Windows için CPU sürümünü kurar. CUDA kullanacaksanız PyTorch'un resmi kurulum seçicisindeki donanımınıza uygun komutu kullanın.

2. `.env.example` dosyasını `.env` olarak kopyalayın, ardından `API_KEY` değerini değiştirin:

   ```powershell
   Copy-Item .env.example .env
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

   Üretilen anahtarı `.env` içindeki `API_KEY` alanına ekleyin. `.env` dosyasını veya anahtarınızı GitHub'a yüklemeyin.

3. Bir terminalde API'yi başlatın:

   ```powershell
   uvicorn backend.app:app --host 127.0.0.1 --port 8000
   ```

   İlk çalıştırmada model indirilir. Model yüklenince `http://127.0.0.1:8000/health` adresi `{"ok":true}` döndürür.

4. İkinci terminalde arayüzü başlatın:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   streamlit run streamlit_app.py
   ```

   Streamlit arayüzü genellikle `http://localhost:8501` adresinde açılır.

## API

- `GET /health`: Model hazır mı bilgisini verir; API anahtarı istemez.
- `POST /analyze`: `X-API-Key` başlığı gerektirir. Yorum uzunluğu 1-5000 karakterle sınırlıdır.

Örnek PowerShell isteği:

```powershell
$key = "buraya .env dosyanızdaki API_KEY değerini yazın"
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/analyze `
  -Method Post `
  -Headers @{"X-API-Key" = $key} `
  -ContentType "application/json" `
  -Body '{"text":"Ürün çok kaliteli, hızlı teslimat için teşekkürler!"}'
```

Yanıt biçimi:

```json
{
  "sentiment": "positive",
  "confidence": 0.98,
  "scores": {
    "positive": 0.98,
    "neutral": 0.01,
    "negative": 0.01
  }
}
```

## Streamlit paylaşımı / dağıtım

Streamlit Community Cloud yalnızca arayüzü çalıştırır; FastAPI servisi ayrıca HTTPS destekleyen bir sunucuya dağıtılmalıdır. Streamlit uygulama ayarlarında **Main file path** olarak `streamlit_app.py` seçin ve Secrets bölümüne şu değerleri girin:

```toml
API_URL = "https://api-sunucunuz.example.com"
API_KEY = "aynı-güçlü-api-anahtarı"
```

Backend sunucusunda da aynı `API_KEY` değerini güvenli ortam değişkeni/secret olarak tanımlayın. API'yi herkese açık internete açarken HTTPS, erişim sınırlandırması, kaynak limitleri ve sağlayıcı loglama ayarlarını ayrıca yapılandırın. API anahtarını kaynak koda, GitHub dosyalarına veya Streamlit arayüzüne yazmayın.

## Proje yapısı

```text
backend/
  app.py
  requirements.txt
frontend/
  app.py
  requirements.txt
.env.example
.gitignore
requirements.txt
streamlit_app.py
README.md
```
