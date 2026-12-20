"""PostgreSQL veritabanını gerçekçi müşteri kaybı (churn) verisiyle besleyen modül.

Not: ML modeli bu modüldeki sentetik/Kaggle-benzeri veriyi doğrudan dosyadan
okumaz; veri önce 3NF PostgreSQL tablolarına (ve kıyaslama amaçlı JSONB
tablosuna) aktarılır, ardından ML hattı veriyi yalnızca SQL sorgularıyla çeker.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from psycopg.types.json import Jsonb

from app.config import settings
from app.database import get_db_connection

TURKISH_FIRST_NAMES = [
    "Ahmet", "Mehmet", "Ayşe", "Fatma", "Mustafa", "Zeynep", "Emre", "Elif",
    "Can", "Deniz", "Burak", "Selin", "Mert", "Ece", "Kerem", "İrem",
    "Onur", "Büşra", "Tolga", "Gamze", "Hakan", "Melis", "Kaan", "Derya",
]
TURKISH_LAST_NAMES = [
    "Yılmaz", "Kaya", "Demir", "Çelik", "Şahin", "Yıldız", "Yıldırım", "Öztürk",
    "Aydın", "Özdemir", "Arslan", "Doğan", "Kılıç", "Aslan", "Çetin", "Kara",
    "Koç", "Kurt", "Özkan", "Şimşek",
]
CITIES = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Adana", "Konya", "Kocaeli"]
CONTRACT_TYPES = ["Aylık", "1 Yıllık", "2 Yıllık"]
INTERNET_SERVICES = ["Fiber Optik", "DSL", "Yok"]
PAYMENT_METHODS = ["Otomatik Banka", "Kredi Kartı", "Elektronik Çek", "Havale/EFT"]
GENDERS = ["Kadın", "Erkek"]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def generate_customer_records(count: int, seed: int = 42) -> list[dict[str, Any]]:
    """Gerçekçi Telco/SaaS müşteri kaybı ilişkilerine sahip veri üretir."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    for idx in range(1, count + 1):
        first = TURKISH_FIRST_NAMES[int(rng.integers(0, len(TURKISH_FIRST_NAMES)))]
        last = TURKISH_LAST_NAMES[int(rng.integers(0, len(TURKISH_LAST_NAMES)))]
        age = int(rng.integers(19, 78))
        senior = age >= 65
        gender = GENDERS[int(rng.integers(0, len(GENDERS)))]
        city = CITIES[int(rng.integers(0, len(CITIES)))]
        partner = bool(rng.random() < 0.48)
        dependents = bool(rng.random() < (0.35 if partner else 0.12))

        contract_type = str(rng.choice(CONTRACT_TYPES, p=[0.55, 0.24, 0.21]))
        if contract_type == "Aylık":
            tenure = int(rng.integers(1, 36))
        elif contract_type == "1 Yıllık":
            tenure = int(rng.integers(6, 54))
        else:
            tenure = int(rng.integers(18, 73))

        internet_service = str(rng.choice(INTERNET_SERVICES, p=[0.46, 0.36, 0.18]))
        tech_support = bool(rng.random() < (0.20 if contract_type == "Aylık" else 0.52))
        online_security = bool(rng.random() < (0.22 if contract_type == "Aylık" else 0.55))
        paperless_billing = bool(rng.random() < 0.62)
        payment_method = str(rng.choice(PAYMENT_METHODS, p=[0.24, 0.28, 0.31, 0.17]))

        base_charge = 180.0
        if internet_service == "Fiber Optik":
            base_charge += float(rng.uniform(260, 460))
        elif internet_service == "DSL":
            base_charge += float(rng.uniform(140, 280))
        else:
            base_charge += float(rng.uniform(40, 120))
        if tech_support:
            base_charge += 55.0
        if online_security:
            base_charge += 45.0

        monthly_charges = round(base_charge + float(rng.normal(0, 18)), 2)
        monthly_charges = max(95.0, monthly_charges)
        total_charges = round(monthly_charges * tenure * float(rng.uniform(0.94, 1.04)), 2)

        avg_gb = (
            round(float(rng.uniform(60, 420)), 2)
            if internet_service == "Fiber Optik"
            else round(float(rng.uniform(25, 190)), 2)
            if internet_service == "DSL"
            else round(float(rng.uniform(0, 12)), 2)
        )

        # Davranışsal ve memnuniyet metrikleri
        satisfaction_score = int(rng.choice([1, 2, 3, 4, 5], p=[0.12, 0.16, 0.25, 0.27, 0.20]))
        support_tickets_90d = int(
            rng.poisson(2.6 if satisfaction_score <= 2 else 0.8)
        )
        late_payments_12m = int(
            rng.poisson(1.8 if payment_method == "Elektronik Çek" else 0.45)
        )
        login_frequency_30d = int(max(0, round(rng.normal(14 if satisfaction_score >= 3 else 5, 5))))

        # Lojistik churn olasılığı (gerçekçi korelasyon + gürültü)
        logit = -1.35
        if contract_type == "Aylık":
            logit += 1.25
        elif contract_type == "2 Yıllık":
            logit -= 1.15
        if internet_service == "Fiber Optik":
            logit += 0.45
        if payment_method == "Elektronik Çek":
            logit += 0.55
        if not tech_support:
            logit += 0.35
        if not online_security:
            logit += 0.25
        if senior:
            logit += 0.25
        if partner:
            logit -= 0.20

        logit -= 0.032 * tenure
        logit += 0.0022 * (monthly_charges - 350.0)
        logit += 0.36 * support_tickets_90d
        logit += 0.42 * late_payments_12m
        logit -= 0.52 * (satisfaction_score - 3)
        logit -= 0.04 * login_frequency_30d
        logit += float(rng.normal(0, 0.45))

        actual_churn = bool(rng.random() < _sigmoid(logit))

        records.append(
            {
                "customer_code": f"CUS-{idx:05d}",
                "full_name": f"{first} {last}",
                "age": age,
                "gender": gender,
                "city": city,
                "senior_citizen": senior,
                "partner": partner,
                "dependents": dependents,
                "tenure_months": tenure,
                "contract_type": contract_type,
                "internet_service": internet_service,
                "tech_support": tech_support,
                "online_security": online_security,
                "paperless_billing": paperless_billing,
                "payment_method": payment_method,
                "monthly_charges": monthly_charges,
                "total_charges": total_charges,
                "actual_churn": actual_churn,
                "avg_monthly_gb": avg_gb,
                "support_tickets_90d": support_tickets_90d,
                "late_payments_12m": late_payments_12m,
                "login_frequency_30d": login_frequency_30d,
                "satisfaction_score": satisfaction_score,
            }
        )

    return records


def seed_database_if_empty(target_count: int | None = None) -> int:
    """Veritabanı boşsa örnek müşteri verisini 3NF ve JSONB tablolarına yükler."""
    count = target_count or settings.seed_customer_count

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM customers;")
            existing = int(cur.fetchone()["cnt"])
            if existing > 0:
                return existing

            records = generate_customer_records(count)

            for rec in records:
                cur.execute(
                    """
                    INSERT INTO customers (
                        customer_code, full_name, age, gender, city,
                        senior_citizen, partner, dependents
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING customer_id;
                    """,
                    (
                        rec["customer_code"],
                        rec["full_name"],
                        rec["age"],
                        rec["gender"],
                        rec["city"],
                        rec["senior_citizen"],
                        rec["partner"],
                        rec["dependents"],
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
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        customer_id,
                        rec["tenure_months"],
                        rec["contract_type"],
                        rec["internet_service"],
                        rec["tech_support"],
                        rec["online_security"],
                        rec["paperless_billing"],
                        rec["payment_method"],
                        rec["monthly_charges"],
                        rec["total_charges"],
                        rec["actual_churn"],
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
                        rec["avg_monthly_gb"],
                        rec["support_tickets_90d"],
                        rec["late_payments_12m"],
                        rec["login_frequency_30d"],
                        rec["satisfaction_score"],
                    ),
                )

                doc_payload = {
                    "customer_code": rec["customer_code"],
                    "full_name": rec["full_name"],
                    "age": rec["age"],
                    "gender": rec["gender"],
                    "city": rec["city"],
                    "senior_citizen": rec["senior_citizen"],
                    "partner": rec["partner"],
                    "dependents": rec["dependents"],
                    "subscription": {
                        "tenure_months": rec["tenure_months"],
                        "contract_type": rec["contract_type"],
                        "internet_service": rec["internet_service"],
                        "tech_support": rec["tech_support"],
                        "online_security": rec["online_security"],
                        "paperless_billing": rec["paperless_billing"],
                        "payment_method": rec["payment_method"],
                        "monthly_charges": rec["monthly_charges"],
                        "total_charges": rec["total_charges"],
                        "actual_churn": rec["actual_churn"],
                    },
                    "usage": {
                        "avg_monthly_gb": rec["avg_monthly_gb"],
                        "support_tickets_90d": rec["support_tickets_90d"],
                        "late_payments_12m": rec["late_payments_12m"],
                        "login_frequency_30d": rec["login_frequency_30d"],
                        "satisfaction_score": rec["satisfaction_score"],
                    },
                }
                cur.execute(
                    """
                    INSERT INTO customer_documents_jsonb (customer_id, payload)
                    VALUES (%s, %s);
                    """,
                    (customer_id, Jsonb(doc_payload)),
                )

        conn.commit()

    return len(records)


if __name__ == "__main__":
    inserted = seed_database_if_empty()
    print(f"Veritabanında hazır müşteri sayısı: {inserted}")
