"""FastAPI uygulama giriş noktası ve REST API uç noktaları."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.database import cache, get_db_connection
from app.ml_pipeline import (
    benchmark_relational_vs_jsonb,
    predict_and_persist_customer,
    run_training_pipeline,
)
from app.queries import DASHBOARD_SUMMARY_SQL, LATEST_PREDICTIONS_SQL
from app.seed import seed_database_if_empty

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CustomerPredictionRequest(BaseModel):
    """Canlı müşteri kaybı (churn) tahmini için girdi şeması."""

    full_name: str = Field(..., min_length=2, max_length=120, examples=["Ayşe Yılmaz"])
    age: int = Field(..., ge=18, le=100, examples=[34])
    gender: Literal["Kadın", "Erkek", "Diğer"] = "Kadın"
    city: str = Field(..., min_length=2, max_length=60, examples=["İstanbul"])
    senior_citizen: bool = False
    partner: bool = False
    dependents: bool = False
    tenure_months: int = Field(..., ge=0, le=120, examples=[4])
    contract_type: Literal["Aylık", "1 Yıllık", "2 Yıllık"] = "Aylık"
    internet_service: Literal["Fiber Optik", "DSL", "Yok"] = "Fiber Optik"
    tech_support: bool = False
    online_security: bool = False
    paperless_billing: bool = True
    payment_method: Literal[
        "Otomatik Banka", "Kredi Kartı", "Elektronik Çek", "Havale/EFT"
    ] = "Elektronik Çek"
    monthly_charges: float = Field(..., ge=0, le=5000, examples=[520.0])
    avg_monthly_gb: float = Field(..., ge=0, le=2000, examples=[210.5])
    support_tickets_90d: int = Field(..., ge=0, le=50, examples=[4])
    late_payments_12m: int = Field(..., ge=0, le=24, examples=[2])
    login_frequency_30d: int = Field(..., ge=0, le=100, examples=[3])
    satisfaction_score: int = Field(..., ge=1, le=5, examples=[2])


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Uygulama başlangıcında veritabanını kontrol eder, gerekirse besler ve eğitir."""
    try:
        if settings.auto_seed_on_startup:
            count = seed_database_if_empty()
            logger.info("PostgreSQL başlangıç müşteri sayısı: %s", count)

        if settings.auto_train_on_startup:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) AS cnt FROM model_runs;")
                    runs_count = int(cur.fetchone()["cnt"])
            if runs_count == 0:
                summary = run_training_pipeline()
                logger.info(
                    "İlk ML eğitimi tamamlandı: %s (%s tahmin DB'ye yazıldı)",
                    summary["best_algorithm"],
                    summary["predictions_written"],
                )
    except Exception as exc:
        logger.warning("Başlangıç hazırlığı atlandı veya hata verdi: %s", exc)
    yield


app = FastAPI(
    title="Veritabanı ve Makine Öğrenmesi Entegrasyonu",
    description=(
        "PostgreSQL + Redis + Scikit-Learn ile Müşteri Kaybı (Churn) Tahmini "
        "ve Risk Segmentasyonu Sistemi"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    """Ana web arayüzünü sunar."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict:
    """PostgreSQL ve Redis servis sağlık durumunu döndürür."""
    pg_ok = False
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                pg_ok = cur.fetchone() is not None
    except Exception:
        pg_ok = False

    redis_ok = cache.ping()
    return {
        "status": "ok" if pg_ok else "degraded",
        "postgresql": pg_ok,
        "redis": redis_ok,
    }


@app.get("/api/dashboard")
def get_dashboard_summary() -> dict:
    """Dashboard özet metriklerini döndürür (Redis önbellek destekli)."""
    cache_key = "dashboard:summary"
    cached = cache.get_json(cache_key)
    if cached is not None:
        cached["cache_hit"] = True
        return cached

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(DASHBOARD_SUMMARY_SQL)
            summary = cur.fetchone() or {}
            cur.execute(
                """
                SELECT
                    run_id, algorithm_name, is_best_model, train_rows, test_rows,
                    accuracy::float8, precision_score::float8, recall_score::float8,
                    f1_score::float8, roc_auc::float8, sql_fetch_ms::float8,
                    train_time_ms::float8, confusion_matrix, feature_importance,
                    created_at
                FROM model_runs
                ORDER BY run_id DESC
                LIMIT 6;
                """
            )
            recent_runs = cur.fetchall()

    payload = {
        "cache_hit": False,
        "summary": summary,
        "recent_runs": recent_runs,
    }
    cache.set_json(cache_key, payload, settings.cache_ttl_seconds)
    return payload


@app.post("/api/train")
def trigger_training() -> dict:
    """PostgreSQL'den veri çekip modelleri yeniden eğitir ve sonuçları DB'ye yazar."""
    try:
        result = run_training_pipeline()
        return {"status": "completed", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Eğitim hatası: {exc}") from exc


@app.get("/api/predictions")
def list_predictions(
    risk_segment: Optional[Literal["Düşük", "Orta", "Yüksek"]] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict:
    """PostgreSQL'de saklanan tahmin kayıtlarını listeler."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                LATEST_PREDICTIONS_SQL,
                {"risk_segment": risk_segment, "limit": limit},
            )
            rows = cur.fetchall()
    return {"count": len(rows), "items": rows}


@app.post("/api/predict")
def create_live_prediction(payload: CustomerPredictionRequest) -> dict:
    """Yeni müşteriyi PostgreSQL'e yazar, tahmin üretir ve sonucu DB'ye kaydeder."""
    try:
        result = predict_and_persist_customer(payload.model_dump())
        return {"status": "persisted", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Tahmin hatası: {exc}") from exc


@app.get("/api/benchmark")
def run_structure_benchmark(iterations: int = Query(default=3, ge=1, le=10)) -> dict:
    """3NF İlişkisel JOIN ile JSONB doküman sorgulama hızlarını karşılaştırır."""
    try:
        return benchmark_relational_vs_jsonb(iterations=iterations)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Benchmark hatası: {exc}") from exc
