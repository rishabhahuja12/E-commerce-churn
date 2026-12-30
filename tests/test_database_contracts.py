from src.database.analytics import COHORT_SQL, RFM_SQL, TRANSACTIONS_SQL, write_customer_analytics
from src.pipeline.validate_metrics import compare_cohort_frames, compare_customer_rfm
import pandas as pd
import pytest

def test_sql_queries_use_catalog_churn_definition():
    assert "frequency >= 2" in RFM_SQL
    assert "recency >= 90" in RFM_SQL
    assert "ORDER BY recency DESC" in RFM_SQL
    assert "NTILE(5)" in RFM_SQL
    assert "month_index" in COHORT_SQL
    assert "FROM raw_transactions" in TRANSACTIONS_SQL
    assert "Needs Attention" in RFM_SQL
    assert RFM_SQL.index("Needs Attention") < RFM_SQL.index("Loyal Customers")


def test_sql_queries_are_parameterized_and_writeback_is_idempotent():
    import inspect
    from src.database import analytics
    assert "%s::timestamp" in RFM_SQL
    source = inspect.getsource(analytics.write_customer_analytics)
    assert "ON CONFLICT (customer_id) DO UPDATE" in source


def test_db_connection_sets_explicit_timeouts(monkeypatch):
    from src.database import seed
    captured = {}

    def fake_connect(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/testdb")
    monkeypatch.setattr(seed.psycopg2, "connect", fake_connect)
    seed.get_db_connection(connect_timeout=7, statement_timeout_ms=12000)
    assert captured["kwargs"]["connect_timeout"] == 7
    assert "statement_timeout=12000" in captured["kwargs"]["options"]

def test_writeback_rejects_incomplete_rfm():
    with pytest.raises(ValueError, match="missing columns"):
        write_customer_analytics(pd.DataFrame({"customer_id": [1]}))

def test_customer_rfm_comparison_passes_identical_frames():
    pandas = pd.DataFrame({
        "customer_id": [1], "Recency": [10], "Frequency": [2], "Monetary": [100.0],
        "RFM_Score": ["555"], "Segment": ["Champions"],
    })
    sql = pd.DataFrame({
        "customer_id": [1], "recency": [10], "frequency": [2], "monetary": [100.0],
        "rfm_score": ["555"], "rfm_segment": ["Champions"],
    })
    assert compare_customer_rfm(pandas, sql)["passed"]

def test_cohort_comparison_normalizes_sql_month_types():
    pandas = pd.DataFrame({
        "cohort_month": ["2026-01"], "month_index": [0],
        "active_customers": [10], "cohort_size": [10], "retention_rate": [1.0],
    })
    sql = pd.DataFrame({
        "cohort_month": [pd.Timestamp("2026-01-01")], "month_index": [0],
        "active_customers": [10], "cohort_size": [10], "retention_rate": [1.0],
    })
    assert compare_cohort_frames(pandas, sql)["passed"]
