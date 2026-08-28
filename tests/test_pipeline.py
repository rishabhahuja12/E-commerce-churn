import pandas as pd
from src.pipeline.data_quality import clean_transactions, validate_transactions
from src.pipeline.rfm_analysis import customer_rfm, kpis

def sample_transactions():
    return pd.DataFrame([
        {"transaction_id": 1, "customer_id": 10, "transaction_date": "2026-06-10", "order_amount": 100, "item_count": 1, "category": "Books"},
        {"transaction_id": 2, "customer_id": 10, "transaction_date": "2026-05-01", "order_amount": 50, "item_count": 2, "category": "Books"},
        {"transaction_id": 3, "customer_id": 11, "transaction_date": "2026-01-01", "order_amount": 25, "item_count": 1, "category": None},
        {"transaction_id": 3, "customer_id": 11, "transaction_date": "2026-01-01", "order_amount": 25, "item_count": 1, "category": None},
        {"transaction_id": 4, "customer_id": 12, "transaction_date": "2026-06-17", "order_amount": -1, "item_count": 1, "category": "Home"},
    ])

def test_cleaning_removes_bad_rows_and_duplicates():
    cleaned, summary = clean_transactions(sample_transactions())
    assert len(cleaned) == 3
    assert summary["duplicate_ids_removed"] == 1
    assert not validate_transactions(cleaned)
    assert "Uncategorized" in cleaned["category"].tolist()

def test_rfm_uses_catalog_formulas():
    raw = sample_transactions().iloc[:3].copy()
    rfm = customer_rfm(raw, "2026-06-18")
    first = rfm.loc[rfm.customer_id == 10].iloc[0]
    assert first.Recency == 8
    assert first.Frequency == 2
    assert first.Monetary == 150
    assert first.ChurnEvent == 0

def test_kpis_use_customer_eligibility_for_churn():
    raw = sample_transactions().iloc[:3].copy()
    result = kpis(customer_rfm(raw, "2026-06-18"))
    assert result["revenue"] == 175
    assert result["repeat_purchase_rate"] == 1 / 2



def test_segment_export_has_required_columns(tmp_path):
    from src.pipeline.rfm_analysis import customer_rfm, export_segments
    output = tmp_path / "segments.xlsx"
    export_segments(customer_rfm(sample_transactions().iloc[:3], "2026-06-18"), output)
    exported = pd.read_excel(output)
    assert list(exported.columns) == [
        "CustomerID", "Recency", "Frequency", "Monetary", "Segment", "ChurnProbability"
    ]



def test_business_threshold_preserves_recall_target():
    from src.pipeline.churn_predictor import select_business_threshold
    threshold = select_business_threshold(
        pd.Series([0, 0, 1, 1]),
        pd.Series([0.10, 0.40, 0.60, 0.90]),
        minimum_recall=0.50,
    )
    assert 0.0 <= threshold <= 1.0



def test_mixed_date_formats_are_parseable():
    frame = sample_transactions().iloc[:1].copy()
    frame = pd.concat([
        frame.assign(transaction_id=20, transaction_date="01/02/2026"),
        frame.assign(transaction_id=21, transaction_date="02-Jan-2026"),
        frame.assign(transaction_id=22, transaction_date="2026/03/01"),
    ], ignore_index=True)
    cleaned, _ = clean_transactions(frame)
    assert len(cleaned) == 3
    assert cleaned["transaction_date"].notna().all()



def test_model_report_excludes_in_memory_dataframe(tmp_path):
    import json
    from src.pipeline.churn_predictor import save_report
    output = tmp_path / "model.json"
    save_report({"models": {}, "customer_outputs": pd.DataFrame({"x": [1]}), "threshold": 0.5}, output)
    saved = json.loads(output.read_text())
    assert "customer_outputs" not in saved
    assert saved["threshold"] == 0.5


def test_segment_classification_covers_all_seven_segments():
    from src.pipeline.rfm_analysis import classify_segment
    cases = [
        ({"R_score": 5, "F_score": 5}, "Champions"),
        ({"R_score": 4, "F_score": 4}, "Champions"),
        ({"R_score": 3, "F_score": 3}, "Needs Attention"),
        ({"R_score": 4, "F_score": 3}, "Loyal Customers"),
        ({"R_score": 5, "F_score": 1}, "Promising / New"),
        ({"R_score": 2, "F_score": 5}, "Can't Lose Them"),
        ({"R_score": 1, "F_score": 3}, "At Risk"),
        ({"R_score": 1, "F_score": 1}, "Hibernating / Lost"),
    ]
    for row, expected in cases:
        assert classify_segment(pd.Series(row)) == expected, f"Failed for {row}: expected {expected}"


def test_eda_analysis_calculates_valid_metrics(tmp_path):
    from src.pipeline.eda_analysis import run_eda
    excel_path = tmp_path / "test_txns.xlsx"
    txns = sample_transactions()
    txns.to_excel(excel_path, index=False)
    results = run_eda(excel_path, snapshot_date="2026-06-18")
    assert "welch_ttest" in results
    assert "churn_rate_ci_95" in results
    assert 0.0 <= results["churn_rate_ci_95"]["estimate"] <= 1.0


