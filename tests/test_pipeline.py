"""Veri üretimi, ön işleme, model eğitimi ve API şema doğrulama testleri."""

from __future__ import annotations

import pandas as pd

from app.ml_pipeline import (
    ALL_FEATURE_COLUMNS,
    BOOLEAN_FEATURES,
    assign_risk_segment,
    train_models_from_dataframe,
)
from app.queries import ML_JSONB_FETCH_SQL, ML_RELATIONAL_FETCH_SQL
from app.seed import generate_customer_records


def test_assign_risk_segment_thresholds() -> None:
    assert assign_risk_segment(0.15) == "Düşük"
    assert assign_risk_segment(0.35) == "Orta"
    assert assign_risk_segment(0.64) == "Orta"
    assert assign_risk_segment(0.65) == "Yüksek"
    assert assign_risk_segment(0.92) == "Yüksek"


def test_sql_queries_reference_expected_tables() -> None:
    assert "INNER JOIN subscriptions" in ML_RELATIONAL_FETCH_SQL
    assert "INNER JOIN usage_metrics" in ML_RELATIONAL_FETCH_SQL
    assert "customer_documents_jsonb" in ML_JSONB_FETCH_SQL


def test_generate_and_train_models_end_to_end() -> None:
    records = generate_customer_records(count=240, seed=7)
    assert len(records) == 240

    df = pd.DataFrame(records)
    for col in BOOLEAN_FEATURES + ["actual_churn"]:
        df[col] = df[col].astype(int)

    for col in ALL_FEATURE_COLUMNS:
        assert col in df.columns

    result = train_models_from_dataframe(df, sql_fetch_ms=4.2)
    runs = result["runs"]
    assert len(runs) == 3
    best_count = sum(1 for r in runs if r["is_best_model"])
    assert best_count == 1

    for r in runs:
        assert 0.5 <= r["accuracy"] <= 1.0
        assert 0.0 <= r["f1_score"] <= 1.0
        assert 0.5 <= r["roc_auc"] <= 1.0
        assert len(r["confusion_matrix"]) == 2


def test_realtime_payload_without_total_charges_can_be_scored() -> None:
    from app.main import CustomerPredictionRequest
    from app.ml_pipeline import prepare_realtime_feature_df

    records = generate_customer_records(count=120, seed=11)
    df = pd.DataFrame(records)
    for col in BOOLEAN_FEATURES + ["actual_churn"]:
        df[col] = df[col].astype(int)

    trained = train_models_from_dataframe(df, sql_fetch_ms=2.0)
    pipeline = trained["best"]["pipeline"]

    req = CustomerPredictionRequest(
        full_name="Test Kullanıcı",
        age=31,
        city="Ankara",
        tenure_months=3,
        monthly_charges=540.0,
        avg_monthly_gb=180.0,
        support_tickets_90d=4,
        late_payments_12m=2,
        login_frequency_30d=3,
        satisfaction_score=2,
    ).model_dump()
    input_df, total_charges = prepare_realtime_feature_df(req)
    assert total_charges == 1620.0

    prob = float(pipeline.predict_proba(input_df)[0, 1])
    assert 0.0 <= prob <= 1.0
