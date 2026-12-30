#!/usr/bin/env python
"""Triangulate catalog metrics across the cleaned workbook, Pandas, and PostgreSQL."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from .data_quality import clean_transactions, read_transactions
from .rfm_analysis import cohort_retention, customer_rfm, kpis


def compare_metric(name, left, right, tolerance=1e-6):
    delta = abs(float(left) - float(right))
    return {
        "metric": name,
        "left": float(left),
        "right": float(right),
        "delta": delta,
        "passed": delta <= tolerance,
    }


def triangulate(excel_path, snapshot_date="2026-06-18"):
    transactions = clean_transactions(read_transactions(excel_path))[0]
    rfm = customer_rfm(transactions, snapshot_date)
    values = kpis(rfm)
    checks = [
        compare_metric("revenue", values["revenue"], transactions["order_amount"].sum(), 0.01),
        compare_metric("orders", transactions["transaction_id"].nunique(), rfm["Frequency"].sum(), 0.01),
    ]
    return {
        "kpis": values,
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
        "customer_count": int(rfm["customer_id"].nunique()),
        "transaction_count": int(len(transactions)),
    }


def compare_customer_rfm(pandas_rfm, sql_rfm, tolerance=0.01):
    """Compare customer-level SQL/Pandas RFM outputs and return mismatch evidence."""
    left = pandas_rfm[["customer_id", "Recency", "Frequency", "Monetary", "RFM_Score", "Segment"]].copy()
    right = sql_rfm.rename(columns={
        "recency": "Recency",
        "frequency": "Frequency",
        "monetary": "Monetary",
        "rfm_score": "RFM_Score",
        "rfm_segment": "Segment",
    })[["customer_id", "Recency", "Frequency", "Monetary", "RFM_Score", "Segment"]].copy()
    merged = left.merge(right, on="customer_id", how="outer", suffixes=("_pandas", "_sql"), indicator=True)
    missing = merged[merged["_merge"] != "both"]
    numeric_mismatches = []
    for column in ["Recency", "Frequency", "Monetary"]:
        delta = (merged[column + "_pandas"] - merged[column + "_sql"]).abs()
        numeric_mismatches.append(int((delta > tolerance).fillna(True).sum()))
    categorical_mismatches = int(
        (
            (merged["RFM_Score_pandas"] != merged["RFM_Score_sql"])
            | (merged["Segment_pandas"] != merged["Segment_sql"])
        )
        .fillna(True)
        .sum()
    )
    return {
        "pandas_rows": int(len(left)),
        "sql_rows": int(len(right)),
        "missing_customer_rows": int(len(missing)),
        "numeric_mismatches": dict(zip(["Recency", "Frequency", "Monetary"], numeric_mismatches)),
        "categorical_mismatches": categorical_mismatches,
        "passed": bool(len(missing) == 0 and sum(numeric_mismatches) == 0 and categorical_mismatches == 0),
    }


def triangulate_postgres(excel_path, snapshot_date="2026-06-18"):
    from src.database.analytics import load_rfm_from_postgres
    excel = clean_transactions(read_transactions(excel_path))[0]
    pandas_rfm = customer_rfm(excel, snapshot_date)
    sql_rfm = load_rfm_from_postgres(snapshot_date)
    result = compare_customer_rfm(pandas_rfm, sql_rfm)
    result["pandas_kpis"] = kpis(pandas_rfm)
    return result


def compare_cohort_frames(pandas_cohort, sql_cohort, tolerance=1e-9):
    """Compare cohort tables after normalizing month representation."""
    left = pandas_cohort.copy()
    right = sql_cohort.copy()
    left["cohort_month"] = pd.to_datetime(left["cohort_month"]).dt.strftime("%Y-%m")
    right["cohort_month"] = pd.to_datetime(right["cohort_month"]).dt.strftime("%Y-%m")
    keys = ["cohort_month", "month_index"]
    merged = left.merge(right, on=keys, how="outer", suffixes=("_pandas", "_sql"), indicator=True)
    retention_delta = (merged["retention_rate_pandas"] - merged["retention_rate_sql"]).abs()
    active_delta = (merged["active_customers_pandas"] - merged["active_customers_sql"]).abs()
    return {
        "pandas_rows": int(len(left)),
        "sql_rows": int(len(right)),
        "missing_rows": int((merged["_merge"] != "both").sum()),
        "retention_mismatches": int((retention_delta > tolerance).fillna(True).sum()),
        "active_customer_mismatches": int((active_delta > 0).fillna(True).sum()),
        "passed": bool(
            len(merged) == len(left) == len(right)
            and (retention_delta > tolerance).fillna(True).sum() == 0
            and (active_delta > 0).fillna(True).sum() == 0
        ),
    }


def main():
    load_dotenv()
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Triangulate metrics across cleaned Excel, Pandas, and PostgreSQL.")
    parser.add_argument("--excel", default=str(root / "data" / "cleaned_transactions.xlsx"))
    parser.add_argument("--snapshot-date", default="2026-06-18")
    parser.add_argument("--postgres", action="store_true", help="Require live PostgreSQL triangulation.")
    args = parser.parse_args()

    result = triangulate(args.excel, args.snapshot_date)
    db_configured = bool(os.getenv("DATABASE_URL")) or all(
        os.getenv(k) for k in ("DB_NAME", "DB_USER", "DB_PASSWORD")
    )
    if args.postgres or db_configured:
        from src.database.analytics import load_cohorts_from_postgres
        result["postgres_rfm"] = triangulate_postgres(args.excel, args.snapshot_date)
        excel = clean_transactions(read_transactions(args.excel))[0]
        result["postgres_cohorts"] = compare_cohort_frames(
            cohort_retention(excel), load_cohorts_from_postgres()
        )
        result["passed"] = bool(
            result["passed"]
            and result["postgres_rfm"]["passed"]
            and result["postgres_cohorts"]["passed"]
        )
    else:
        result["postgres_status"] = "skipped (no database configuration)"

    target = root / "data" / "metric_validation.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
