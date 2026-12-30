"""PostgreSQL analytics access and analytics-table write-back helpers."""
from __future__ import annotations
from datetime import date
import os
import pandas as pd
from psycopg2.extras import execute_batch
from src.pipeline.logging_config import get_logger, log_duration
from src.pipeline.rfm_analysis import classify_risk_tier
from .seed import _read_config_value, get_db_connection

LOGGER = get_logger("retention.database")

TRANSACTIONS_SQL = """
SELECT transaction_id, customer_id, transaction_date, order_amount, item_count, category
FROM raw_transactions
ORDER BY transaction_id
"""


def is_db_configured() -> bool:
    """Return True when DATABASE_URL or discrete PostgreSQL config vars are present."""
    if _read_config_value("DATABASE_URL"):
        return True
    return all(_read_config_value(key) for key in ("DB_NAME", "DB_USER", "DB_PASSWORD"))


def load_transactions_from_postgres() -> pd.DataFrame:
    conn = get_db_connection()
    try:
        with log_duration(LOGGER, "postgres.load_transactions"):
            return pd.read_sql_query(TRANSACTIONS_SQL, conn)
    finally:
        conn.close()

RFM_SQL = """
WITH customer_rfm AS (
    SELECT c.customer_id,
           GREATEST(0, FLOOR(EXTRACT(EPOCH FROM (%s::timestamp - MAX(t.transaction_date))) / 86400))::int AS recency,
           COUNT(DISTINCT t.transaction_id) AS frequency,
           SUM(t.order_amount)::numeric(12,2) AS monetary
    FROM customers c JOIN raw_transactions t USING (customer_id)
    GROUP BY c.customer_id
), scored AS (
    SELECT *, NTILE(5) OVER (ORDER BY recency DESC, customer_id ASC) AS r_score,
              NTILE(5) OVER (ORDER BY frequency ASC, customer_id ASC) AS f_score,
              NTILE(5) OVER (ORDER BY monetary ASC, customer_id ASC) AS m_score
    FROM customer_rfm
)
SELECT customer_id, recency, frequency, monetary,
       CONCAT(r_score, f_score, m_score) AS rfm_score,
       CASE
         WHEN r_score >= 4 AND f_score >= 4 THEN 'Champions'
         WHEN r_score = 3 AND f_score = 3 THEN 'Needs Attention'
         WHEN r_score BETWEEN 3 AND 5 AND f_score BETWEEN 3 AND 5 THEN 'Loyal Customers'
         WHEN r_score >= 4 AND f_score <= 2 THEN 'Promising / New'
         WHEN r_score <= 2 AND f_score >= 4 THEN 'Can''t Lose Them'
         WHEN r_score <= 2 AND f_score = 3 THEN 'At Risk'
         ELSE 'Hibernating / Lost'
       END AS rfm_segment,
       (frequency >= 2 AND recency >= 90) AS churn_event
FROM scored
ORDER BY customer_id
"""

COHORT_SQL = """
WITH first_purchase AS (
    SELECT customer_id, DATE_TRUNC('month', MIN(transaction_date)) AS cohort_month
    FROM raw_transactions GROUP BY customer_id
), activity AS (
    SELECT t.customer_id, f.cohort_month,
           DATE_TRUNC('month', t.transaction_date) AS activity_month
    FROM raw_transactions t JOIN first_purchase f USING (customer_id)
), indexed AS (
    SELECT *, ((EXTRACT(YEAR FROM activity_month)-EXTRACT(YEAR FROM cohort_month))*12
             + EXTRACT(MONTH FROM activity_month)-EXTRACT(MONTH FROM cohort_month))::int AS month_index
    FROM activity
), counts AS (
    SELECT cohort_month, month_index, COUNT(DISTINCT customer_id) AS active_customers
    FROM indexed GROUP BY cohort_month, month_index
), sizes AS (
    SELECT cohort_month, COUNT(DISTINCT customer_id) AS cohort_size
    FROM first_purchase GROUP BY cohort_month
)
SELECT c.cohort_month, c.month_index, c.active_customers, s.cohort_size,
       c.active_customers::numeric / NULLIF(s.cohort_size, 0) AS retention_rate
FROM counts c JOIN sizes s USING (cohort_month)
ORDER BY c.cohort_month, c.month_index
"""

def load_rfm_from_postgres(snapshot_date: str | date) -> pd.DataFrame:
    conn = get_db_connection()
    try:
        with log_duration(LOGGER, "postgres.load_rfm", snapshot_date=str(snapshot_date)):
            return pd.read_sql_query(RFM_SQL, conn, params=[snapshot_date])
    finally:
        conn.close()

def load_cohorts_from_postgres() -> pd.DataFrame:
    conn = get_db_connection()
    try:
        with log_duration(LOGGER, "postgres.load_cohorts"):
            return pd.read_sql_query(COHORT_SQL, conn)
    finally:
        conn.close()

def write_customer_analytics(rfm: pd.DataFrame) -> int:
    required = {"customer_id", "Recency", "Frequency", "Monetary", "RFM_Score", "Segment"}
    missing = required - set(rfm.columns)
    if missing:
        raise ValueError("RFM output missing columns: " + ", ".join(sorted(missing)))
    records = []
    for row in rfm.itertuples(index=False):
        values = row._asdict()
        probability = values.get("ChurnProbability")
        if probability is None or pd.isna(probability):
            probability = float(values.get("ChurnEvent", 0))
        risk = values.get("RiskTier")
        if risk is None or pd.isna(risk):
            risk = classify_risk_tier(probability)
        records.append((int(values["customer_id"]), int(values["Recency"]), int(values["Frequency"]),
                        float(values["Monetary"]), str(values["RFM_Score"]), str(values["Segment"]),
                        float(probability), str(risk)))
    conn = get_db_connection()
    try:
        with log_duration(LOGGER, "postgres.write_customer_analytics", rows=len(records)):
            with conn.cursor() as cur:
                execute_batch(cur, """
                    INSERT INTO customer_analytics
                        (customer_id, recency, frequency, monetary, rfm_score, rfm_segment,
                         churn_probability, risk_tier, last_updated)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,CURRENT_TIMESTAMP)
                    ON CONFLICT (customer_id) DO UPDATE SET
                        recency=EXCLUDED.recency, frequency=EXCLUDED.frequency,
                        monetary=EXCLUDED.monetary, rfm_score=EXCLUDED.rfm_score,
                        rfm_segment=EXCLUDED.rfm_segment,
                        churn_probability=EXCLUDED.churn_probability,
                        risk_tier=EXCLUDED.risk_tier, last_updated=CURRENT_TIMESTAMP
                """, records)
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return len(records)


