-- ============================================================================
-- Veritabanı ve Makine Öğrenmesi Entegrasyonu - PostgreSQL 16 Şeması (3NF)
-- Senaryo: Müşteri Kaybı (Churn) Tahmini ve Risk Segmentasyonu
-- ============================================================================

-- 1. Müşteriler Tablosu (Demografik ve Temel Bilgiler)
CREATE TABLE IF NOT EXISTS customers (
    customer_id       SERIAL PRIMARY KEY,
    customer_code     VARCHAR(20) UNIQUE NOT NULL,
    full_name         VARCHAR(120) NOT NULL,
    age               SMALLINT NOT NULL CHECK (age BETWEEN 18 AND 100),
    gender            VARCHAR(16) NOT NULL CHECK (gender IN ('Kadın', 'Erkek', 'Diğer')),
    city              VARCHAR(60) NOT NULL,
    senior_citizen    BOOLEAN NOT NULL DEFAULT FALSE,
    partner           BOOLEAN NOT NULL DEFAULT FALSE,
    dependents        BOOLEAN NOT NULL DEFAULT FALSE,
    created_at        TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- 2. Abonelik ve Sözleşme Bilgileri (1:1 veya 1:N - Aktif abonelik)
CREATE TABLE IF NOT EXISTS subscriptions (
    subscription_id   SERIAL PRIMARY KEY,
    customer_id       INTEGER NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    tenure_months     SMALLINT NOT NULL CHECK (tenure_months >= 0),
    contract_type     VARCHAR(24) NOT NULL CHECK (contract_type IN ('Aylık', '1 Yıllık', '2 Yıllık')),
    internet_service  VARCHAR(24) NOT NULL CHECK (internet_service IN ('Fiber Optik', 'DSL', 'Yok')),
    tech_support      BOOLEAN NOT NULL DEFAULT FALSE,
    online_security   BOOLEAN NOT NULL DEFAULT FALSE,
    paperless_billing BOOLEAN NOT NULL DEFAULT TRUE,
    payment_method    VARCHAR(32) NOT NULL CHECK (
        payment_method IN ('Otomatik Banka', 'Kredi Kartı', 'Elektronik Çek', 'Havale/EFT')
    ),
    monthly_charges   NUMERIC(10, 2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges     NUMERIC(12, 2) NOT NULL CHECK (total_charges >= 0),
    actual_churn      BOOLEAN,  -- Eğitim/test için gerçek etiket; yeni müşteride NULL olabilir
    updated_at        TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- 3. Kullanım ve Destek Metrikleri (Davranışsal Özellikler)
CREATE TABLE IF NOT EXISTS usage_metrics (
    metric_id            SERIAL PRIMARY KEY,
    customer_id          INTEGER NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    avg_monthly_gb       NUMERIC(8, 2) NOT NULL CHECK (avg_monthly_gb >= 0),
    support_tickets_90d  SMALLINT NOT NULL DEFAULT 0 CHECK (support_tickets_90d >= 0),
    late_payments_12m    SMALLINT NOT NULL DEFAULT 0 CHECK (late_payments_12m >= 0),
    login_frequency_30d  SMALLINT NOT NULL DEFAULT 0 CHECK (login_frequency_30d >= 0),
    satisfaction_score   SMALLINT NOT NULL CHECK (satisfaction_score BETWEEN 1 AND 5),
    recorded_at          TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- 4. JSONB Doküman Karşılaştırma Tablosu (İlişkisel vs JSONB Performans Kıyaslaması İçin)
CREATE TABLE IF NOT EXISTS customer_documents_jsonb (
    doc_id            SERIAL PRIMARY KEY,
    customer_id       INTEGER NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    payload           JSONB NOT NULL,
    created_at        TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- 5. Makine Öğrenmesi Eğitim Koşumları (Model Deney Kayıtları)
CREATE TABLE IF NOT EXISTS model_runs (
    run_id            SERIAL PRIMARY KEY,
    algorithm_name    VARCHAR(64) NOT NULL,
    is_best_model     BOOLEAN NOT NULL DEFAULT FALSE,
    train_rows        INTEGER NOT NULL,
    test_rows         INTEGER NOT NULL,
    accuracy          NUMERIC(6, 4) NOT NULL,
    precision_score   NUMERIC(6, 4) NOT NULL,
    recall_score      NUMERIC(6, 4) NOT NULL,
    f1_score          NUMERIC(6, 4) NOT NULL,
    roc_auc           NUMERIC(6, 4) NOT NULL,
    sql_fetch_ms      NUMERIC(10, 2) NOT NULL,
    train_time_ms     NUMERIC(10, 2) NOT NULL,
    confusion_matrix  JSONB NOT NULL,
    feature_importance JSONB NOT NULL,
    hyperparameters   JSONB NOT NULL,
    created_at        TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- 6. Model Tahmin Sonuçları (İki Yönlü Veri Akışının Veritabanına Yazılan Çıktısı)
CREATE TABLE IF NOT EXISTS churn_predictions (
    prediction_id     SERIAL PRIMARY KEY,
    customer_id       INTEGER NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    run_id            INTEGER NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    predicted_churn   BOOLEAN NOT NULL,
    churn_probability NUMERIC(6, 4) NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    risk_segment      VARCHAR(16) NOT NULL CHECK (risk_segment IN ('Düşük', 'Orta', 'Yüksek')),
    prediction_source VARCHAR(16) NOT NULL DEFAULT 'batch' CHECK (prediction_source IN ('batch', 'realtime')),
    feature_snapshot  JSONB NOT NULL,
    predicted_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- ============================================================================
-- İndeksleme Stratejisi (Sorgu Optimizasyonu)
-- ============================================================================
-- B-Tree İndeksler: JOIN ve sık filtrelenen sütunlar için
CREATE UNIQUE INDEX IF NOT EXISTS idx_subscriptions_customer_id ON subscriptions(customer_id);
CREATE INDEX IF NOT EXISTS idx_subscriptions_contract_churn ON subscriptions(contract_type, actual_churn);
CREATE UNIQUE INDEX IF NOT EXISTS idx_usage_metrics_customer_id ON usage_metrics(customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_customer_id ON churn_predictions(customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_risk_segment ON churn_predictions(risk_segment, churn_probability DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_run_id ON churn_predictions(run_id);

CREATE UNIQUE INDEX IF NOT EXISTS uq_document_customer ON customer_documents_jsonb(customer_id);
-- GIN İndeksi: JSONB payload üzerindeki anahtar-değer sorgularını hızlandırmak için
CREATE INDEX IF NOT EXISTS idx_customer_docs_payload_gin ON customer_documents_jsonb USING GIN (payload);

