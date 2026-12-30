"""Run the V1 analytics pipeline from the cleaned Excel source."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
from .data_quality import read_transactions
from .eda_analysis import run_eda
from .logging_config import get_logger, log_duration
from .rfm_analysis import customer_rfm, export_segments
from .churn_predictor import run_churn_pipeline, save_report

LOGGER = get_logger("retention.pipeline")

def run(input_path, output_dir, snapshot_date="2026-06-18", writeback=False):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with log_duration(LOGGER, "pipeline.run", input=str(input_path), snapshot_date=snapshot_date, writeback=writeback):
        transactions = read_transactions(input_path)
        rfm_result = customer_rfm(transactions, snapshot_date)
        model_result = run_churn_pipeline(transactions, snapshot_date, db_writeback=writeback)
        customer_outputs = model_result["customer_outputs"]
        export_segments(customer_outputs, output_dir / "customer_segments.xlsx")
        eda_result = run_eda(input_path, snapshot_date)
        (output_dir / "eda_results.json").write_text(json.dumps(eda_result, indent=2), encoding="utf-8")
        save_report(model_result, output_dir / "churn_model_results.json")
    return {"transactions": len(transactions), "customers": len(rfm_result),
            "segments_path": str(output_dir / "customer_segments.xlsx"),
            "eda_path": str(output_dir / "eda_results.json"),
            "model_path": str(output_dir / "churn_model_results.json"),
            "writeback_rows": model_result.get("writeback_rows", 0)}

def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run V1 analytics from cleaned_transactions.xlsx")
    parser.add_argument("--input", default=str(root / "data" / "cleaned_transactions.xlsx"))
    parser.add_argument("--output-dir", default=str(root / "data" / "outputs"))
    parser.add_argument("--snapshot-date", default="2026-06-18")
    parser.add_argument("--writeback", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output_dir, args.snapshot_date, args.writeback), indent=2))

if __name__ == "__main__":
    main()
