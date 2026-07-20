from src.database.analytics import COHORT_SQL, RFM_SQL, write_customer_analytics
import pandas as pd
import pytest

def test_sql_queries_use_catalog_churn_definition():
    assert "frequency >= 2" in RFM_SQL
    assert "recency >= 90" in RFM_SQL
    assert "NTILE(5)" in RFM_SQL
    assert "month_index" in COHORT_SQL

def test_writeback_rejects_incomplete_rfm():
    with pytest.raises(ValueError, match="missing columns"):
        write_customer_analytics(pd.DataFrame({"customer_id": [1]}))
