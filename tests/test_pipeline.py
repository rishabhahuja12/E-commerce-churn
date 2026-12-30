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
    from sklearn.metrics import recall_score
    from src.pipeline.churn_predictor import select_business_threshold
    y_true = pd.Series([0, 0, 1, 1, 0, 1])
    probs = pd.Series([0.10, 0.35, 0.55, 0.90, 0.40, 0.70])
    threshold = select_business_threshold(y_true, probs, minimum_recall=0.66)
    preds = (probs >= threshold).astype(int)
    assert 0.0 <= threshold <= 1.0
    assert recall_score(y_true, preds) >= 0.66


def test_risk_tier_canonical_boundaries():
    from src.pipeline.rfm_analysis import classify_risk_tier
    assert classify_risk_tier(0.0) == "Low"
    assert classify_risk_tier(0.3299) == "Low"
    assert classify_risk_tier(0.33) == "Medium"
    assert classify_risk_tier(0.66) == "Medium"
    assert classify_risk_tier(0.6601) == "High"
    assert classify_risk_tier(1.0) == "High"


def test_clean_transactions_raises_clear_error_on_missing_columns():
    import pytest
    with pytest.raises(ValueError, match="Missing required transaction columns"):
        clean_transactions(pd.DataFrame({"customer_id": [1], "order_amount": [10]}))


def test_build_feature_matrix_excludes_pii_and_computes_behavioral_features():
    from src.pipeline.churn_predictor import FEATURE_COLUMNS, build_feature_matrix
    raw = sample_transactions().iloc[:3].copy()
    rfm = customer_rfm(raw, "2026-06-18")
    matrix = build_feature_matrix(rfm, raw, "2026-06-18")
    assert list(matrix.columns) == ["customer_id", *FEATURE_COLUMNS]
    for banned in ("name", "email", "address", "country"):
        assert banned not in [c.lower() for c in matrix.columns]
    cust10 = matrix.loc[matrix.customer_id == 10].iloc[0]
    assert cust10["avg_order_value"] == 75.0
    assert cust10["purchase_interval_avg"] == 40.0
    assert cust10["category_count"] == 1.0
    assert cust10["tenure_days"] == 48.0
    cust11 = matrix.loc[matrix.customer_id == 11].iloc[0]
    assert cust11["purchase_interval_avg"] == 0.0


def test_temporal_dataset_has_no_future_data_in_features():
    from src.database.generate_synthetic_data import generate_data
    from src.pipeline.churn_predictor import build_temporal_dataset
    _, raw = generate_data(n_customers=200, seed=42, write_files=False)
    eligible, meta = build_temporal_dataset(raw, snapshot_date="2026-06-18", horizon_days=90)
    assert meta["mode"] == "temporal_forward"
    assert meta["cutoff_date"] == "2026-03-20"
    assert len(eligible) > 20
    assert (eligible["Frequency"] >= 2).all()
    assert eligible["churn"].isin([0, 1]).all()


def test_in_memory_generator_is_reproducible_and_no_disk_write():
    from src.database.generate_synthetic_data import generate_data
    c1, t1 = generate_data(n_customers=25, seed=42, write_files=False)
    c2, t2 = generate_data(n_customers=25, seed=42, write_files=False)
    pd.testing.assert_frame_equal(c1, c2)
    pd.testing.assert_frame_equal(t1, t2)


def test_train_models_selects_threshold_from_oof_train_not_test():
    from src.database.generate_synthetic_data import generate_data
    from src.pipeline.churn_predictor import train_models
    _, raw = generate_data(n_customers=200, seed=42, write_files=False)
    res = train_models(raw)
    assert res["training_mode"] == "temporal_forward"
    assert "oof_train" in res["threshold_source"]
    assert "leakage_note" in res
    assert "baseline" in res and "xgboost" in res
    assert res["baseline"]["cv_roc_auc"] is not None
    assert res["xgboost"]["cv_roc_auc"] is not None


def test_cohort_heatmap_style_renders_with_matplotlib():
    from src.pipeline.rfm_analysis import cohort_retention
    cohort = cohort_retention(sample_transactions().iloc[:3].copy())
    pivoted = cohort.pivot(index="cohort_month", columns="month_index", values="retention_rate")
    html = pivoted.style.format("{:.0%}", na_rep="—").background_gradient(cmap="YlGn", vmin=0, vmax=1, axis=None).to_html()
    assert "<table" in html


def test_structured_logger_emits_valid_json_with_duration(capsys):
    import json
    from src.pipeline.logging_config import get_logger, log_duration
    logger = get_logger("retention.test_json")
    logger.handlers.clear()
    logger = get_logger("retention.test_json")
    with log_duration(logger, "unit.op", rows=10):
        pass
    out = capsys.readouterr().out.strip().splitlines()[-1]
    payload = json.loads(out)
    assert payload["event"] == "unit.op"
    assert payload["status"] == "ok"
    assert payload["rows"] == 10
    assert isinstance(payload["duration_ms"], (int, float))


def test_upload_limits_and_pagination_contracts():
    import pytest
    from src.app.main import MAX_UPLOAD_BYTES, MAX_UPLOAD_ROWS, paginate_dataframe, validate_upload_limits
    validate_upload_limits(b"ok", 10)
    with pytest.raises(ValueError, match="File too large"):
        validate_upload_limits(b"x" * (MAX_UPLOAD_BYTES + 1))
    with pytest.raises(ValueError, match="Too many rows"):
        validate_upload_limits(b"ok", MAX_UPLOAD_ROWS + 1)

    df = pd.DataFrame({"id": list(range(1, 56))})
    page_df, cur, total_pages, start_1 = paginate_dataframe(df, page=2, page_size=25)
    assert (cur, total_pages, start_1, len(page_df)) == (2, 3, 26, 25)
    last_df, cur2, _, start2 = paginate_dataframe(df, page=99, page_size=25)
    assert (cur2, start2, len(last_df)) == (3, 51, 5)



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
    assert results["churn_rate_ci_95"]["method"] == "wilson"
    assert "skewness" in results
    assert "correlation_matrix" in results
    assert 0.0 <= results["churn_rate_ci_95"]["estimate"] <= 1.0


