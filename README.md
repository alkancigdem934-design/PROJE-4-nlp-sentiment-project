# AI Destekli Müşteri Yorum Analiz Sistemi

Türkçe dahil çok dilli müşteri yorumlarını pozitif, negatif veya nötr olarak sınıflandıran örnek ürün prototipi. Streamlit uygulaması modeli doğrudan çalıştırır; FastAPI servisi ayrıca kullanılmak istenirse isteğe bağlıdır.

## Kullanılan model

Varsayılan model: [`lxyuan/distilbert-base-multilingual-cased-sentiments-student`](https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student). Bu, DistilBERT tabanlı, çok dilli ve duygu analizi için ince ayarlanmış bir modeldir. Streamlit'te ilk analizde (veya isteğe bağlı backend ilk başlatıldığında) model Hugging Face'ten indirilir; internet bağlantısı ve model dosyalarını saklayacak disk alanı gerekir.

## Gelişmiş özellikler

- **Konu bazlı analiz:** Ürün/kalite, fiyat/değer, teslimat/kargo ve müşteri hizmetleri başlıklarını yorum cümlelerindeki Türkçe/İngilizce anahtar kelimelerle bulur; eşleşen cümleleri aynı duygu modeliyle ayrı ayrı puanlar. Bu yöntem anahtar kelime tabanlıdır, tam kapsamlı bir ABSA modeli değildir.
- **Analitik paneli:** Geçerli oturumun toplam analizini, ortalama güven skorunu, duygu dağılımını ve en sık geçen konu başlıklarını gösterir.
- **Geçmiş ve CSV dışa aktarma:** Yorum, duygu skorları ve konu sonuçları SQLite'a yazılır. Kayıtlar rastgele oturum kimliğiyle ayrılır; başka uygulama ziyaretçileri göremez. Geçmiş, aynı Streamlit oturumu açık olduğu sürece görüntülenebilir.

SQLite dosyasının varsayılan konumu `data/analysis_history.sqlite3` olup `.gitignore` kapsamındadır. `HISTORY_DB_PATH` ortam değişkeniyle değiştirilebilir. Yeni tarayıcı oturumu geçmişi göremez. Streamlit Community Cloud'da yerel dosya sistemi kalıcı değildir; yeniden başlatma veya yeniden dağıtım SQLite dosyasını sıfırlayabilir.

## Yerel kurulum

Python 3.10 veya üzeri gerekir. Komutları proje kök klasöründe çalıştırın.

1. Sanal ortam oluşturun ve Streamlit uygulamasının bağımlılıklarını yükleyin:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

   Bu komut Windows için CPU sürümünü kurar. CUDA kullanacaksanız PyTorch'un resmi kurulum seçicisindeki donanımınıza uygun komutu kullanın.

2. Arayüzü başlatın:

   ```powershell
   streamlit run streamlit_app.py
   ```

   İlk analizde model Hugging Face'ten indirilir; internet bağlantısı ve yeterli disk/bellek gerekir.

İsteğe bağlı FastAPI servisini de yerelde çalıştırmak için backend bağımlılıklarını yükleyin ve `.env.example` dosyasını `.env` olarak kopyalayıp güçlü bir `API_KEY` belirleyin:

```powershell
pip install -r backend/requirements.txt
Copy-Item .env.example .env
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Model yüklenince `http://127.0.0.1:8000/health` adresi `{"ok":true}` döndürür.

## Testler

Proje kökünde şu komutla analiz ve SQLite geçmişi testlerini çalıştırın:

```powershell
python -m unittest discover -s tests -v
```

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

Streamlit Community Cloud'da:

1. **Main file path** olarak `streamlit_app.py` seçin.
2. Depodaki kök `requirements.txt` dosyasının kullanıldığını doğrulayın.
3. Uygulamayı başlatın. İlk analizde model Hugging Face'ten indirilir; bu nedenle ilk açılış daha uzun sürebilir.

Streamlit uygulaması analiz için ayrı API sunucusu veya Streamlit Secrets gerektirmez. Modelin ilk indirilmesi için dış ağa erişim ve modelin çalışması için yeterli bellek gerekir. FastAPI'yi ayrıca herkese açık internete açacaksanız HTTPS, erişim sınırlandırması, kaynak limitleri ve sağlayıcı loglama ayarlarını yapılandırın; API anahtarını kaynak koda veya GitHub'a yüklemeyin. Yorum metinleri oturum geçmişinde SQLite'a kaydedilir; hassas kişisel bilgi içeren yorumlar girmeyin.

## Proje yapısı

```text
backend/
  app.py
  requirements.txt
frontend/
  app.py
  requirements.txt
tests/
  test_frontend_analysis.py
.env.example
.gitignore
requirements.txt
streamlit_app.py
README.md
```
