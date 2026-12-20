"""PostgreSQL sorgu tanımları ve veri erişim fonksiyonları."""

# 3NF normalize edilmiş tablolardan ML eğitim/test verisini çeken birleşik SQL sorgusu
ML_RELATIONAL_FETCH_SQL = """
SELECT
    c.customer_id,
    c.customer_code,
    c.full_name,
    c.age,
    c.gender,
    c.city,
    c.senior_citizen,
    c.partner,
    c.dependents,
    s.tenure_months,
    s.contract_type,
    s.internet_service,
    s.tech_support,
    s.online_security,
    s.paperless_billing,
    s.payment_method,
    s.monthly_charges::float8 AS monthly_charges,
    s.total_charges::float8 AS total_charges,
    s.actual_churn,
    u.avg_monthly_gb::float8 AS avg_monthly_gb,
    u.support_tickets_90d,
    u.late_payments_12m,
    u.login_frequency_30d,
    u.satisfaction_score
FROM customers c
INNER JOIN subscriptions s ON s.customer_id = c.customer_id
INNER JOIN usage_metrics u ON u.customer_id = c.customer_id
WHERE s.actual_churn IS NOT NULL
ORDER BY c.customer_id;
"""

# Kıyaslama için aynı veriyi JSONB doküman tablosundan ayrıştıran SQL sorgusu
ML_JSONB_FETCH_SQL = """
SELECT
    d.customer_id,
    (d.payload->>'customer_code') AS customer_code,
    (d.payload->>'full_name') AS full_name,
    (d.payload->>'age')::int AS age,
    (d.payload->>'gender') AS gender,
    (d.payload->>'city') AS city,
    (d.payload->>'senior_citizen')::boolean AS senior_citizen,
    (d.payload->>'partner')::boolean AS partner,
    (d.payload->>'dependents')::boolean AS dependents,
    (d.payload->'subscription'->>'tenure_months')::int AS tenure_months,
    (d.payload->'subscription'->>'contract_type') AS contract_type,
    (d.payload->'subscription'->>'internet_service') AS internet_service,
    (d.payload->'subscription'->>'tech_support')::boolean AS tech_support,
    (d.payload->'subscription'->>'online_security')::boolean AS online_security,
    (d.payload->'subscription'->>'paperless_billing')::boolean AS paperless_billing,
    (d.payload->'subscription'->>'payment_method') AS payment_method,
    (d.payload->'subscription'->>'monthly_charges')::float8 AS monthly_charges,
    (d.payload->'subscription'->>'total_charges')::float8 AS total_charges,
    (d.payload->'subscription'->>'actual_churn')::boolean AS actual_churn,
    (d.payload->'usage'->>'avg_monthly_gb')::float8 AS avg_monthly_gb,
    (d.payload->'usage'->>'support_tickets_90d')::int AS support_tickets_90d,
    (d.payload->'usage'->>'late_payments_12m')::int AS late_payments_12m,
    (d.payload->'usage'->>'login_frequency_30d')::int AS login_frequency_30d,
    (d.payload->'usage'->>'satisfaction_score')::int AS satisfaction_score
FROM customer_documents_jsonb d
WHERE (d.payload->'subscription'->>'actual_churn') IS NOT NULL
ORDER BY d.customer_id;
"""

LATEST_PREDICTIONS_SQL = """
SELECT
    p.prediction_id,
    c.customer_id,
    c.customer_code,
    c.full_name,
    c.city,
    s.contract_type,
    s.tenure_months,
    s.monthly_charges::float8 AS monthly_charges,
    u.satisfaction_score,
    u.support_tickets_90d,
    s.actual_churn,
    p.predicted_churn,
    p.churn_probability::float8 AS churn_probability,
    p.risk_segment,
    p.prediction_source,
    p.predicted_at,
    r.algorithm_name
FROM churn_predictions p
INNER JOIN customers c ON c.customer_id = p.customer_id
INNER JOIN subscriptions s ON s.customer_id = c.customer_id
INNER JOIN usage_metrics u ON u.customer_id = c.customer_id
INNER JOIN model_runs r ON r.run_id = p.run_id
WHERE (%(risk_segment)s::text IS NULL OR p.risk_segment = %(risk_segment)s)
ORDER BY p.predicted_at DESC, p.churn_probability DESC
LIMIT %(limit)s;
"""

DASHBOARD_SUMMARY_SQL = """
WITH latest_best AS (
    SELECT *
    FROM model_runs
    WHERE is_best_model = TRUE
    ORDER BY created_at DESC
    LIMIT 1
),
latest_preds AS (
    SELECT DISTINCT ON (customer_id)
        customer_id,
        risk_segment,
        predicted_churn,
        churn_probability
    FROM churn_predictions
    ORDER BY customer_id, predicted_at DESC
)
SELECT
    (SELECT COUNT(*) FROM customers) AS total_customers,
    (SELECT COUNT(*) FROM subscriptions WHERE actual_churn = TRUE) AS actual_churn_count,
    (SELECT COUNT(*) FROM churn_predictions) AS total_prediction_records,
    (SELECT COUNT(*) FROM model_runs) AS total_model_runs,
    (SELECT COUNT(*) FROM latest_preds WHERE risk_segment = 'Yüksek') AS high_risk_count,
    (SELECT COUNT(*) FROM latest_preds WHERE risk_segment = 'Orta') AS medium_risk_count,
    (SELECT COUNT(*) FROM latest_preds WHERE risk_segment = 'Düşük') AS low_risk_count,
    (SELECT row_to_json(latest_best) FROM latest_best) AS best_model;
"""
