"""Data loading, cleaning, and validation helpers for the V1 pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import pandas as pd

TRANSACTION_COLUMNS = [
    "transaction_id", "customer_id", "transaction_date",
    "order_amount", "item_count", "category",
]
CUSTOMER_COLUMNS = ["customer_id", "name", "email", "signup_date", "country"]


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def read_transactions(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        frame = pd.read_csv(path)
    missing = set(TRANSACTION_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing transaction columns: {sorted(missing)}")
    return frame.copy()


def clean_transactions(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the documented Excel-equivalent transformations deterministically."""
    missing = set(TRANSACTION_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required transaction columns: {sorted(missing)}")
    before = len(frame)
    out = frame.copy()
    out["transaction_id"] = pd.to_numeric(out["transaction_id"], errors="raise").astype("int64")
    out["customer_id"] = pd.to_numeric(out["customer_id"], errors="raise").astype("int64")
    out["transaction_date"] = _parse_dates(out["transaction_date"])
    out["order_amount"] = pd.to_numeric(out["order_amount"], errors="coerce")
    out["item_count"] = pd.to_numeric(out["item_count"], errors="coerce")
    out["category"] = out["category"].fillna("Uncategorized").astype(str).str.strip()
    invalid_dates = int(out["transaction_date"].isna().sum())
    invalid_amounts = int((out["order_amount"].isna() | (out["order_amount"] <= 0)).sum())
    invalid_items = int((out["item_count"].isna() | (out["item_count"] <= 0)).sum())
    out = out.dropna(subset=["transaction_date", "order_amount", "item_count"])
    out = out[(out["order_amount"] > 0) & (out["item_count"] > 0)]
    duplicate_ids = int(out["transaction_id"].duplicated(keep="first").sum())
    out = out.drop_duplicates("transaction_id", keep="first")
    out["item_count"] = out["item_count"].astype("int64")
    out["order_amount"] = out["order_amount"].round(2)
    out = out[TRANSACTION_COLUMNS].sort_values("transaction_id").reset_index(drop=True)
    return out, {
        "rows_before": before, "rows_after": len(out), "duplicate_ids_removed": duplicate_ids,
        "invalid_dates": invalid_dates, "invalid_amounts_removed": invalid_amounts,
        "invalid_items_removed": invalid_items,
    }


def validate_transactions(frame: pd.DataFrame, customer_ids: Iterable[int] | None = None) -> list[str]:
    errors: list[str] = []
    missing = set(TRANSACTION_COLUMNS) - set(frame.columns)
    if missing:
        errors.append(f"missing columns: {sorted(missing)}")
        return errors
    if frame["transaction_id"].duplicated().any():
        errors.append("duplicate transaction_id values")
    if frame["order_amount"].isna().any() or (frame["order_amount"] <= 0).any():
        errors.append("non-positive or null order_amount")
    if frame["item_count"].isna().any() or (frame["item_count"] <= 0).any():
        errors.append("non-positive or null item_count")
    if frame["transaction_date"].isna().any():
        errors.append("null transaction_date")
    if frame["category"].isna().any() or (frame["category"].astype(str).str.strip() == "").any():
        errors.append("missing category")
    if customer_ids is not None:
        orphans = set(frame["customer_id"]) - set(customer_ids)
        if orphans:
            errors.append(f"orphan customer IDs: {sorted(orphans)[:5]}")
    return errors


def clean_to_excel(raw_path: str | Path, output_path: str | Path) -> dict[str, int]:
    cleaned, summary = clean_transactions(read_transactions(raw_path))
    errors = validate_transactions(cleaned)
    if errors:
        raise ValueError("Cleaned data failed validation: " + "; ".join(errors))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        cleaned.to_excel(writer, index=False, sheet_name="Transactions")
        pd.DataFrame([summary]).to_excel(writer, index=False, sheet_name="Cleaning_Audit")
    return summary


def _parse_dates(values):
    """Parse mixed Excel-style dates on both modern and older pandas versions."""
    try:
        return pd.to_datetime(values, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(values, errors="coerce", infer_datetime_format=True)
