#!/usr/bin/env python
"""Triangulate catalog metrics across the cleaned workbook and Pandas."""
from __future__ import annotations
from pathlib import Path
import json
from .data_quality import read_transactions, clean_transactions
from .rfm_analysis import customer_rfm, kpis

def compare_metric(name, left, right, tolerance=1e-6):
    delta = abs(float(left) - float(right))
    return {"metric": name, "left": float(left), "right": float(right),
            "delta": delta, "passed": delta <= tolerance}

def triangulate(excel_path, snapshot_date="2026-06-18"):
    transactions = clean_transactions(read_transactions(excel_path))[0]
    rfm = customer_rfm(transactions, snapshot_date)
    values = kpis(rfm)
    checks = [
        compare_metric("revenue", values["revenue"], transactions["order_amount"].sum(), 0.01),
        compare_metric("orders", transactions["transaction_id"].nunique(), rfm["Frequency"].sum(), 0.01),
    ]
    return {"kpis": values, "checks": checks, "passed": all(c["passed"] for c in checks),
            "customer_count": int(rfm["customer_id"].nunique()),
            "transaction_count": int(len(transactions))}

def main():
    root = Path(__file__).resolve().parents[2]
    result = triangulate(root / "data" / "cleaned_transactions.xlsx")
    target = root / "data" / "metric_validation.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
