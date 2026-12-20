# Veritabanı ve Makine Öğrenmesi Entegrasyonu: Müşteri Kaybı (Churn) Tahmini

PostgreSQL 16 (3NF İlişkisel Şema + JSONB karşılaştırma), Redis 7 (önbellek), FastAPI ve Scikit-Learn kullanılarak geliştirilmiş **iki yönlü veri akışına** sahip uçtan uca müşteri kaybı tahmin ve risk segmentasyonu sistemi.

Yerel PostgreSQL zaten 5432 portunu kullanıyorsa docker-compose.yml içinde 127.0.0.1:5432:5432 değerini 127.0.0.1:55432:5432 yapın. Kapsayıcılar arası bağlantı değişmez.

## Mimari Özet
1. **Veri Kaynağı & Şema (`db/init.sql`)**: Müşteri, abonelik ve kullanım metrikleri 3. Normal Form (3NF) ilişkisel tablolarda saklanır; ek olarak veri yapısı kıyaslaması için `customer_documents_jsonb` (GIN indeksli) tablosu tutulur.
2. **İki Yönlü Veri Akışı**:
   - **DB → ML**: `app/ml_pipeline.py`, veriyi manuel CSV dosyalarından değil, doğrudan PostgreSQL üzerinden `INNER JOIN` SQL sorgusuyla çeker.
   - **Ön İşleme & Eğitim**: `ColumnTransformer` (eksik değer doldurma, `StandardScaler`, `OneHotEncoder`) sonrasında Logistic Regression, Random Forest ve K-Nearest Neighbors modelleri eğitilir ve değerlendirilir.
   - **ML → DB**: Eğitim metrikleri (`model_runs`) ve hem toplu hem canlı tahmin çıktıları (`churn_predictions`) tekrar PostgreSQL'e yazılır.
3. **Önbellek & Sunum**: FastAPI REST API + Chart.js tabanlı web arayüzü sonuçları sunar; Redis sık okunan dashboard özetini önbellekler.

## Hızlı Kurulum (Docker Compose — Önerilen)

Ön koşullar: Docker Desktop (veya Docker Engine + Compose v2).

```bash
cd veritabani-ml-entegrasyonu
docker compose up --build -d
```

Servisler ayağa kalktıktan sonra:
- **Web Dashboard**: http://localhost:8000
- **Swagger / OpenAPI Dokümantasyonu**: http://localhost:8000/docs
- **PostgreSQL**: `localhost:5432` (`churn_db`, kullanıcı: `postgres`, şifre: `postgres123`)
- **Redis**: `localhost:6379`

Başlangıçta uygulama veritabanı boşsa otomatik olarak 3.000 sentetik müşteri kaydını oluşturur, modelleri eğitir ve tahminleri `churn_predictions` tablosuna kaydeder.

## Faydalı Komutlar

```bash
# Logları izleme
docker compose logs -f app

# Testleri konteyner içinde çalıştırma
docker compose exec app pytest -v

# Sistemi durdurma
docker compose down

# Veritabanı hacimleri dahil sıfırlama
docker compose down -v
```

## Proje Yapısı

```text
veritabani-ml-entegrasyonu/
├── app/
│   ├── config.py           # Ortam değişkeni ayarları
│   ├── database.py         # PostgreSQL ve Redis bağlantıları
│   ├── main.py             # FastAPI REST API uç noktaları
│   ├── ml_pipeline.py      # SQL okuma, ön işleme, model eğitimi, DB'ye yazma
│   ├── queries.py          # 3NF JOIN, JSONB ve özet SQL sorguları
│   ├── seed.py             # Başlangıç müşteri veri üretici & yükleyici
│   └── static/index.html   # Etkileşimli web arayüzü
├── db/
│   └── init.sql            # 3NF şema, JSONB tablosu, B-Tree ve GIN indeksler
├── diagrams/
│   ├── system_architecture.mmd / .svg
│   └── er_diagram.mmd / .svg
├── tests/
│   └── test_pipeline.py    # Birim ve entegrasyon testleri
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

