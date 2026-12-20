"""PostgreSQL üzerinden doğrudan veri çeken, model eğiten ve sonuçları DB'ye yazan ML hattı."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import settings
from app.database import cache, get_db_connection
from app.queries import ML_JSONB_FETCH_SQL, ML_RELATIONAL_FETCH_SQL

NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "avg_monthly_gb",
    "support_tickets_90d",
    "late_payments_12m",
    "login_frequency_30d",
    "satisfaction_score",
]

BOOLEAN_FEATURES = [
    "senior_citizen",
    "partner",
    "dependents",
    "tech_support",
    "online_security",
    "paperless_billing",
]

CATEGORICAL_FEATURES = [
    "gender",
    "city",
    "contract_type",
    "internet_service",
    "payment_method",
]

ALL_FEATURE_COLUMNS = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES
MODEL_ARTIFACT_PATH = Path(settings.artifact_dir) / "best_churn_model.joblib"
MODEL_META_PATH = Path(settings.artifact_dir) / "best_churn_meta.joblib"


def assign_risk_segment(probability: float) -> str:
    """Tahmin olasılığına göre müşteri risk segmenti belirler."""
    if probability >= 0.65:
        return "Yüksek"
    if probability >= 0.35:
        return "Orta"
    return "Düşük"


def build_preprocessor() -> ColumnTransformer:
    """Sayısal, mantıksal ve kategorik alanlar için ön işleme boru hattı."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    boolean_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bool", boolean_pipeline, BOOLEAN_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_candidate_models() -> list[tuple[str, Any, dict[str, Any]]]:
    """Kıyaslanacak sınıflandırma algoritmalarını döndürür."""
    return [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            {"max_iter": 1000, "class_weight": "balanced"},
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=180,
                max_depth=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            {"n_estimators": 180, "max_depth": 10, "min_samples_leaf": 4},
        ),
        (
            "K-Nearest Neighbors",
            KNeighborsClassifier(n_neighbors=15, weights="distance"),
            {"n_neighbors": 15, "weights": "distance"},
        ),
    ]


def fetch_training_dataframe(use_jsonb: bool = False) -> tuple[pd.DataFrame, float]:
    """Veriyi doğrudan PostgreSQL'den SQL sorgusu ile çeker ve süresini ölçer."""
    sql = ML_JSONB_FETCH_SQL if use_jsonb else ML_RELATIONAL_FETCH_SQL
    t0 = time.perf_counter()
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in BOOLEAN_FEATURES + ["actual_churn"]:
            if col in df.columns:
                df[col] = df[col].astype(int)
    return df, elapsed_ms


def _extract_feature_importance(pipeline: Pipeline) -> dict[str, float]:
    """Eğitilmiş modelden en etkili 10 özelliği çıkarır."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        return {}

    pairs = sorted(
        zip(feature_names, importances),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:10]
    return {
        name.replace("num__", "").replace("bool__", "").replace("cat__", ""): round(float(val), 4)
        for name, val in pairs
    }


def train_models_from_dataframe(df: pd.DataFrame, sql_fetch_ms: float) -> dict[str, Any]:
    """DataFrame üzerinde modelleri eğitir, metrikleri hesaplar ve en iyi modeli seçer."""
    if df.empty or len(df) < 30:
        raise ValueError("Eğitim için yeterli kayıt bulunamadı (en az 30 satır gerekir).")

    X = df[ALL_FEATURE_COLUMNS].copy()
    y = df["actual_churn"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    results: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None

    for algo_name, estimator, hyperparams in build_candidate_models():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        t_train = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time_ms = round((time.perf_counter() - t_train) * 1000.0, 2)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred).tolist()

        metrics = {
            "algorithm_name": algo_name,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_score": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall_score": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "sql_fetch_ms": sql_fetch_ms,
            "train_time_ms": train_time_ms,
            "confusion_matrix": cm,
            "feature_importance": _extract_feature_importance(pipeline),
            "hyperparameters": hyperparams,
            "pipeline": pipeline,
        }
        results.append(metrics)

        if best_entry is None or (metrics["f1_score"], metrics["roc_auc"]) > (
            best_entry["f1_score"],
            best_entry["roc_auc"],
        ):
            best_entry = metrics

    assert best_entry is not None
    for entry in results:
        entry["is_best_model"] = entry["algorithm_name"] == best_entry["algorithm_name"]

    return {"runs": results, "best": best_entry, "full_features": X}


def run_training_pipeline() -> dict[str, Any]:
    """Tam iki yönlü akışı çalıştırır: PostgreSQL -> ML Eğitim -> DB'ye Metrik & Tahmin Yazma."""
    df, sql_fetch_ms = fetch_training_dataframe(use_jsonb=False)
    trained = train_models_from_dataframe(df, sql_fetch_ms)

    best_pipeline: Pipeline = trained["best"]["pipeline"]
    all_probs = best_pipeline.predict_proba(trained["full_features"])[:, 1]
    all_preds = best_pipeline.predict(trained["full_features"])

    best_run_id: int | None = None
    saved_runs: list[dict[str, Any]] = []

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            # Önceki en iyi model işaretini kaldır
            cur.execute("UPDATE model_runs SET is_best_model = FALSE WHERE is_best_model = TRUE;")

            for run in trained["runs"]:
                cur.execute(
                    """
                    INSERT INTO model_runs (
                        algorithm_name, is_best_model, train_rows, test_rows,
                        accuracy, precision_score, recall_score, f1_score, roc_auc,
                        sql_fetch_ms, train_time_ms, confusion_matrix,
                        feature_importance, hyperparameters
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING run_id, created_at;
                    """,
                    (
                        run["algorithm_name"],
                        run["is_best_model"],
                        run["train_rows"],
                        run["test_rows"],
                        run["accuracy"],
                        run["precision_score"],
                        run["recall_score"],
                        run["f1_score"],
                        run["roc_auc"],
                        run["sql_fetch_ms"],
                        run["train_time_ms"],
                        Jsonb(run["confusion_matrix"]),
                        Jsonb(run["feature_importance"]),
                        Jsonb(run["hyperparameters"]),
                    ),
                )
                row = cur.fetchone()
                run_id = int(row["run_id"])
                if run["is_best_model"]:
                    best_run_id = run_id

                saved_runs.append(
                    {
                        "run_id": run_id,
                        "algorithm_name": run["algorithm_name"],
                        "is_best_model": run["is_best_model"],
                        "accuracy": run["accuracy"],
                        "precision_score": run["precision_score"],
                        "recall_score": run["recall_score"],
                        "f1_score": run["f1_score"],
                        "roc_auc": run["roc_auc"],
                        "sql_fetch_ms": run["sql_fetch_ms"],
                        "train_time_ms": run["train_time_ms"],
                        "confusion_matrix": run["confusion_matrix"],
                        "feature_importance": run["feature_importance"],
                    }
                )

            assert best_run_id is not None
            # Toplu (batch) tahminleri tekrar PostgreSQL'e kaydet
            prediction_rows = []
            for idx, customer_id in enumerate(df["customer_id"].tolist()):
                prob = round(float(all_probs[idx]), 4)
                pred = bool(all_preds[idx])
                segment = assign_risk_segment(prob)
                snapshot = {
                    "tenure_months": int(df.iloc[idx]["tenure_months"]),
                    "contract_type": str(df.iloc[idx]["contract_type"]),
                    "monthly_charges": float(df.iloc[idx]["monthly_charges"]),
                    "satisfaction_score": int(df.iloc[idx]["satisfaction_score"]),
                    "support_tickets_90d": int(df.iloc[idx]["support_tickets_90d"]),
                }
                prediction_rows.append(
                    (
                        int(customer_id),
                        best_run_id,
                        pred,
                        prob,
                        segment,
                        "batch",
                        Jsonb(snapshot),
                    )
                )

            cur.executemany(
                """
                INSERT INTO churn_predictions (
                    customer_id, run_id, predicted_churn, churn_probability,
                    risk_segment, prediction_source, feature_snapshot
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s);
                """,
                prediction_rows,
            )

        conn.commit()

    # Model artifactını diske kaydet
    settings.artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_ARTIFACT_PATH)
    joblib.dump(
        {"best_run_id": best_run_id, "algorithm_name": trained["best"]["algorithm_name"]},
        MODEL_META_PATH,
    )

    cache.invalidate_prefix("dashboard:")

    return {
        "best_run_id": best_run_id,
        "best_algorithm": trained["best"]["algorithm_name"],
        "predictions_written": len(prediction_rows),
        "runs": saved_runs,
    }


def load_best_model() -> tuple[Pipeline, dict[str, Any]]:
    """Kayıtlı en iyi modeli diskten yükler; yoksa eğitim başlatır."""
    if not MODEL_ARTIFACT_PATH.exists() or not MODEL_META_PATH.exists():
        run_training_pipeline()
    pipeline = joblib.load(MODEL_ARTIFACT_PATH)
    meta = joblib.load(MODEL_META_PATH)
    return pipeline, meta


def prepare_realtime_feature_df(customer_payload: dict[str, Any]) -> tuple[pd.DataFrame, float]:
    """Canlı tahmin girdisinden model özellik matrisi ve toplam tutarı üretir."""
    total_charges = round(
        float(
            customer_payload.get(
                "total_charges",
                float(customer_payload["monthly_charges"]) * int(customer_payload["tenure_months"]),
            )
        ),
        2,
    )
    enriched_payload = {**customer_payload, "total_charges": total_charges}
    feature_row = {col: enriched_payload[col] for col in ALL_FEATURE_COLUMNS}
    for col in BOOLEAN_FEATURES:
        feature_row[col] = int(bool(feature_row[col]))
    return pd.DataFrame([feature_row]), total_charges


def predict_and_persist_customer(customer_payload: dict[str, Any]) -> dict[str, Any]:
    """Yeni müşteriyi PostgreSQL'e kaydeder, tahmin üretir ve sonucu tekrar DB'ye yazar."""
    pipeline, meta = load_best_model()

    input_df, total_charges = prepare_realtime_feature_df(customer_payload)
    prob = round(float(pipeline.predict_proba(input_df)[0, 1]), 4)
    predicted_churn = bool(prob >= 0.5)
    risk_segment = assign_risk_segment(prob)

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT nextval(pg_get_serial_sequence('customers', 'customer_id')) AS next_id;")
            next_id = int(cur.fetchone()["next_id"])
            customer_code = f"CUS-LIVE-{next_id:05d}"

            cur.execute(
                """
                INSERT INTO customers (
                    customer_id, customer_code, full_name, age, gender, city,
                    senior_citizen, partner, dependents
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING customer_id;
                """,
                (
                    next_id, customer_code,
                    customer_payload["full_name"],
                    customer_payload["age"],
                    customer_payload["gender"],
                    customer_payload["city"],
                    bool(customer_payload["senior_citizen"]),
                    bool(customer_payload["partner"]),
                    bool(customer_payload["dependents"]),
                ),
            )
            customer_id = int(cur.fetchone()["customer_id"])

            cur.execute(
                """
                INSERT INTO subscriptions (
                    customer_id, tenure_months, contract_type, internet_service,
                    tech_support, online_security, paperless_billing,
                    payment_method, monthly_charges, total_charges, actual_churn
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL);
                """,
                (
                    customer_id,
                    customer_payload["tenure_months"],
                    customer_payload["contract_type"],
                    customer_payload["internet_service"],
                    bool(customer_payload["tech_support"]),
                    bool(customer_payload["online_security"]),
                    bool(customer_payload["paperless_billing"]),
                    customer_payload["payment_method"],
                    customer_payload["monthly_charges"],
                    total_charges,
                ),
            )

            cur.execute(
                """
                INSERT INTO usage_metrics (
                    customer_id, avg_monthly_gb, support_tickets_90d,
                    late_payments_12m, login_frequency_30d, satisfaction_score
                )
                VALUES (%s, %s, %s, %s, %s, %s);
                """,
                (
                    customer_id,
                    customer_payload["avg_monthly_gb"],
                    customer_payload["support_tickets_90d"],
                    customer_payload["late_payments_12m"],
                    customer_payload["login_frequency_30d"],
                    customer_payload["satisfaction_score"],
                ),
            )

            snapshot = {
                "tenure_months": int(customer_payload["tenure_months"]),
                "contract_type": customer_payload["contract_type"],
                "monthly_charges": float(customer_payload["monthly_charges"]),
                "satisfaction_score": int(customer_payload["satisfaction_score"]),
                "support_tickets_90d": int(customer_payload["support_tickets_90d"]),
            }
            cur.execute(
                """
                INSERT INTO churn_predictions (
                    customer_id, run_id, predicted_churn, churn_probability,
                    risk_segment, prediction_source, feature_snapshot
                )
                VALUES (%s, %s, %s, %s, %s, 'realtime', %s)
                RETURNING prediction_id, predicted_at;
                """,
                (
                    customer_id,
                    meta["best_run_id"],
                    predicted_churn,
                    prob,
                    risk_segment,
                    Jsonb(snapshot),
                ),
            )
            pred_row = cur.fetchone()
        conn.commit()

    cache.invalidate_prefix("dashboard:")

    return {
        "prediction_id": int(pred_row["prediction_id"]),
        "customer_id": customer_id,
        "customer_code": customer_code,
        "full_name": customer_payload["full_name"],
        "predicted_churn": predicted_churn,
        "churn_probability": prob,
        "risk_segment": risk_segment,
        "algorithm_name": meta["algorithm_name"],
        "predicted_at": pred_row["predicted_at"].isoformat(),
    }


def benchmark_relational_vs_jsonb(iterations: int = 3) -> dict[str, Any]:
    """İlişkisel 3NF JOIN ile JSONB doküman okuma sürelerini ölçer."""
    rel_times: list[float] = []
    jsonb_times: list[float] = []
    row_count = 0

    for _ in range(iterations):
        df_rel, rel_ms = fetch_training_dataframe(use_jsonb=False)
        _, json_ms = fetch_training_dataframe(use_jsonb=True)
        rel_times.append(rel_ms)
        jsonb_times.append(json_ms)
        row_count = len(df_rel)

    avg_rel = round(sum(rel_times) / len(rel_times), 2)
    avg_jsonb = round(sum(jsonb_times) / len(jsonb_times), 2)
    speedup = round(avg_jsonb / avg_rel, 2) if avg_rel > 0 else 1.0

    return {
        "iterations": iterations,
        "row_count": row_count,
        "relational_avg_ms": avg_rel,
        "jsonb_avg_ms": avg_jsonb,
        "relational_runs_ms": rel_times,
        "jsonb_runs_ms": jsonb_times,
        "speedup_ratio": speedup,
    }

