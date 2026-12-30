#!/usr/bin/env python
"""Lightweight FastAPI JSON API wrapping the verified Retention BI V1 pipeline.

Serves the React SPA from frontend/dist when built, while keeping all canonical
metric formulas, RFM segmentation, SQL loaders, and ML training inside src/pipeline
and src/database (single source of truth).
"""
from __future__ import annotations

import io
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.database.analytics import (
    is_db_configured,
    load_cohorts_from_postgres,
    load_rfm_from_postgres,
    load_transactions_from_postgres,
)
from src.database.generate_synthetic_data import generate_data
from src.pipeline.churn_predictor import (
    FEATURE_COLUMNS,
    MIN_ELIGIBLE_FREQUENCY,
    attach_churn_probabilities,
    build_feature_matrix,
    shap_explanations,
    train_models,
)
from src.pipeline.data_quality import TRANSACTION_COLUMNS, clean_transactions, read_transactions
from src.pipeline.eda_analysis import run_eda_on_frame
from src.pipeline.logging_config import get_logger, log_duration
from src.pipeline.rfm_analysis import (
    DEFAULT_SNAPSHOT,
    SEGMENT_ORDER,
    classify_risk_tier,
    cohort_retention,
    customer_rfm,
    kpis,
)

ROOT = Path(__file__).resolve().parents[2]
DEMO_CLEAN_PATH = ROOT / "data" / "cleaned_transactions.xlsx"
DEMO_RAW_PATH = ROOT / "data" / "raw_transactions.csv"
FRONTEND_DIST = ROOT / "frontend" / "dist"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_ROWS = 250_000
LOGGER = get_logger("retention.api")

PLAYBOOKS: dict[str, str] = {
    "Champions": "VIP early access, referral credit, review prompt.",
    "Loyal Customers": "Adjacent-category cross-sell, tiered rewards.",
    "Promising / New": "14-day onboarding sequence, second-order nudge.",
    "Needs Attention": "Time-bounded offer, personal check-in email.",
    "Can't Lose Them": "High-touch win-back call and targeted credit.",
    "At Risk": "3-step automated win-back + feedback prompt.",
    "Hibernating / Lost": "Quarterly reactivation sweep or suppress paid ads.",
}

app = FastAPI(title="RetentionOS API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class _WorkspaceStore:
    """Thread-safe in-memory store for the active analytics snapshot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.data: dict[str, Any] | None = None

    def get(self) -> dict[str, Any]:
        with self._lock:
            if self.data is None:
                self.data = _build_demo_state()
            return self.data

    def set(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self.data = payload


_store = _WorkspaceStore()


def _attach_models(tx: pd.DataFrame, rfm: pd.DataFrame, snapshot: str) -> tuple[pd.DataFrame, dict | None, str | None]:
    model_res = None
    model_error = None
    try:
        model_res = train_models(tx, snapshot)
        xgb = model_res["models"].get("xgboost")
        if xgb is not None:
            feats = build_feature_matrix(rfm, tx, snapshot)[FEATURE_COLUMNS]
            rfm = attach_churn_probabilities(rfm, xgb, feats)
            model_res["shap"] = shap_explanations(xgb, feats)
        else:
            rfm = rfm.copy()
            rfm["ChurnProbability"] = rfm["ChurnEvent"].astype(float)
            rfm["RiskTier"] = rfm["ChurnProbability"].apply(classify_risk_tier)
            rfm["ModelEligible"] = rfm["Frequency"] >= MIN_ELIGIBLE_FREQUENCY
            model_error = "XGBoost is not installed; falling back to snapshot rule."
    except Exception as exc:
        model_error = str(exc)
        rfm = rfm.copy()
        rfm["ChurnProbability"] = rfm["ChurnEvent"].astype(float)
        rfm["RiskTier"] = rfm["ChurnProbability"].apply(classify_risk_tier)
        rfm["ModelEligible"] = rfm["Frequency"] >= MIN_ELIGIBLE_FREQUENCY
    return rfm, model_res, model_error


def _fast_cohort(cleaned_tx: pd.DataFrame) -> pd.DataFrame:
    if cleaned_tx.empty:
        return pd.DataFrame(columns=["cohort_month", "month_index", "active_customers", "cohort_size", "retention_rate"])
    tx_d = cleaned_tx[["customer_id", "transaction_date"]]
    first = tx_d.groupby("customer_id")["transaction_date"].min()
    first_ym = first.dt.year * 12 + first.dt.month
    act_ym = tx_d["transaction_date"].dt.year * 12 + tx_d["transaction_date"].dt.month
    work = pd.DataFrame({
        "customer_id": tx_d["customer_id"].values,
        "cohort_month": tx_d["customer_id"].map(first.dt.to_period("M").astype(str)).values,
        "month_index": (act_ym - tx_d["customer_id"].map(first_ym)).astype(int).values,
    })
    counts = work.groupby(["cohort_month", "month_index"])["customer_id"].nunique().reset_index(name="active_customers")
    sizes = work.groupby("cohort_month")["customer_id"].nunique().rename("cohort_size")
    out = counts.join(sizes, on="cohort_month")
    out["retention_rate"] = out["active_customers"] / out["cohort_size"]
    return out.sort_values(["cohort_month", "month_index"]).reset_index(drop=True)


def _package_state(
    tx: pd.DataFrame,
    rfm: pd.DataFrame,
    cohort: pd.DataFrame,
    cleaning: dict[str, Any],
    mode: str,
    snapshot: str,
    source_label: str,
) -> dict[str, Any]:
    rfm, model_res, model_error = _attach_models(tx, rfm, snapshot)
    return {
        "mode": mode,
        "snapshot_date": snapshot,
        "source_label": source_label,
        "tx": tx,
        "rfm": rfm,
        "cohort": cohort,
        "cleaning": cleaning,
        "model_res": model_res,
        "model_error": model_error,
        "eda_cache": None,
        "xlsx_cache": None,
        "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _build_demo_state(snapshot: str = "2026-06-18") -> dict[str, Any]:
    with log_duration(LOGGER, "api.load_demo", snapshot_date=snapshot):
        if DEMO_CLEAN_PATH.exists():
            raw = read_transactions(DEMO_CLEAN_PATH)
            origin = "data/cleaned_transactions.xlsx"
        elif DEMO_RAW_PATH.exists():
            raw = read_transactions(DEMO_RAW_PATH)
            origin = "data/raw_transactions.csv"
        else:
            _, raw = generate_data(write_files=False)
            origin = "in-memory seed-42 generator"
        tx, cleaning = clean_transactions(raw)
        cleaning["origin"] = origin
        rfm = customer_rfm(tx, snapshot)
        cohort = _fast_cohort(tx)
        return _package_state(tx, rfm, cohort, cleaning, "demo", snapshot, f"Demo · {len(rfm):,} accounts")


def _build_postgres_state(snapshot: str = "2026-06-18") -> dict[str, Any]:
    with log_duration(LOGGER, "api.load_postgres", snapshot_date=snapshot):
        tx_raw = load_transactions_from_postgres()
        tx, cleaning = clean_transactions(tx_raw)
        cleaning["origin"] = "PostgreSQL (raw_transactions)"
        sql_rfm = load_rfm_from_postgres(snapshot)
        sql_cohorts = load_cohorts_from_postgres()

        rfm = sql_rfm.rename(columns={
            "recency": "Recency",
            "frequency": "Frequency",
            "monetary": "Monetary",
            "rfm_score": "RFM_Score",
            "rfm_segment": "Segment",
            "churn_event": "ChurnEvent",
        }).copy()
        rfm["Recency"] = rfm["Recency"].astype(int)
        rfm["Frequency"] = rfm["Frequency"].astype(int)
        rfm["Monetary"] = rfm["Monetary"].astype(float)
        rfm["ChurnEvent"] = rfm["ChurnEvent"].astype(int)
        rfm["R_score"] = rfm["RFM_Score"].astype(str).str[0].astype(int)
        rfm["F_score"] = rfm["RFM_Score"].astype(str).str[1].astype(int)
        rfm["M_score"] = rfm["RFM_Score"].astype(str).str[2].astype(int)

        cohort = sql_cohorts.copy()
        cohort["cohort_month"] = pd.to_datetime(cohort["cohort_month"]).dt.strftime("%Y-%m")
        cohort["retention_rate"] = cohort["retention_rate"].astype(float)
        return _package_state(tx, rfm, cohort, cleaning, "postgres", snapshot, f"PostgreSQL · {len(rfm):,} accounts")


def _parse_csv_list(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items or None


def _filter_rfm(rfm: pd.DataFrame, segments: str | None, tiers: str | None) -> pd.DataFrame:
    out = rfm
    seg_list = _parse_csv_list(segments)
    if seg_list is not None:
        out = out[out["Segment"].isin(seg_list)]
    tier_list = _parse_csv_list(tiers)
    if tier_list is not None:
        out = out[out["RiskTier"].isin(tier_list)]
    return out


def _quantile_score(value: float, series: pd.Series, higher_is_better: bool) -> int:
    edges = np.quantile(series.astype(float), [0.2, 0.4, 0.6, 0.8])
    bucket = int(np.searchsorted(edges, value, side="right")) + 1
    return bucket if higher_is_better else 6 - bucket


class SimulateRequest(BaseModel):
    recency: int = Field(ge=0, le=1000)
    frequency: int = Field(ge=1, le=200)
    monetary: float = Field(gt=0, le=1_000_000)
    purchase_interval_avg: float = Field(ge=0, le=365)
    tenure_days: float = Field(ge=1, le=3650)
    category_count: int = Field(ge=1, le=20)


class SourceRequest(BaseModel):
    mode: str
    snapshot_date: str = "2026-06-18"


@app.get("/api/health")
def health() -> dict[str, Any]:
    state = _store.get()
    return {
        "status": "ok",
        "mode": state["mode"],
        "db_configured": is_db_configured(),
        "customers": int(len(state["rfm"])),
        "transactions": int(len(state["tx"])),
    }


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    state = _store.get()
    return {
        "mode": state["mode"],
        "source_label": state["source_label"],
        "snapshot_date": state["snapshot_date"],
        "loaded_at": state["loaded_at"],
        "db_configured": is_db_configured(),
        "segments": SEGMENT_ORDER,
        "risk_tiers": ["Low", "Medium", "High"],
        "required_columns": TRANSACTION_COLUMNS,
        "cleaning": state["cleaning"],
        "model_ready": bool(state["model_res"] and "xgboost" in state["model_res"] and "error" not in state["model_res"]["xgboost"]),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "max_upload_rows": MAX_UPLOAD_ROWS,
        "playbooks": PLAYBOOKS,
    }


@app.post("/api/source")
def switch_source(req: SourceRequest) -> dict[str, Any]:
    if req.mode == "demo":
        _store.set(_build_demo_state(req.snapshot_date))
    elif req.mode == "postgres":
        if not is_db_configured():
            raise HTTPException(status_code=400, detail="PostgreSQL is not configured (set DATABASE_URL or DB_* env vars).")
        try:
            _store.set(_build_postgres_state(req.snapshot_date))
        except Exception as exc:
            LOGGER.exception("api.switch_postgres_failed")
            raise HTTPException(status_code=502, detail=f"PostgreSQL connection failed: {exc}") from exc
    else:
        raise HTTPException(status_code=400, detail="mode must be 'demo' or 'postgres'.")
    return meta()


@app.post("/api/upload")
async def upload_ledger(
    file: UploadFile = File(...),
    snapshot_date: str = Query("2026-06-18"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB upload limit.")
    name = (file.filename or "upload.csv").strip()
    lower = name.lower()
    try:
        if lower.endswith(".csv"):
            raw_df = pd.read_csv(io.BytesIO(raw_bytes))
        elif lower.endswith((".xlsx", ".xls")):
            raw_df = pd.read_excel(io.BytesIO(raw_bytes))
        else:
            raise ValueError("Unsupported file type. Upload a .csv, .xlsx, or .xls file.")
        if len(raw_df) > MAX_UPLOAD_ROWS:
            raise ValueError(f"Too many rows ({len(raw_df):,}). Maximum is {MAX_UPLOAD_ROWS:,}.")
        tx, cleaning = clean_transactions(raw_df)
        if tx.empty:
            raise ValueError("No valid transactions remained after cleaning.")
        cleaning["origin"] = f"uploaded:{name}"
        rfm = customer_rfm(tx, snapshot_date)
        cohort = _fast_cohort(tx)
        _store.set(_package_state(tx, rfm, cohort, cleaning, "upload", snapshot_date, f"{name} · {len(rfm):,} accounts"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return meta()


@app.get("/api/summary")
def summary(segments: str | None = None, tiers: str | None = None) -> dict[str, Any]:
    state = _store.get()
    full_rfm = state["rfm"]
    rfm = _filter_rfm(full_rfm, segments, tiers)
    tx = state["tx"]
    filtered_tx = tx if len(rfm) == len(full_rfm) else tx[tx["customer_id"].isin(rfm["customer_id"])]

    if rfm.empty:
        return {
            "empty": True,
            "kpis": kpis(rfm),
            "total_customers": int(len(full_rfm)),
            "filtered_orders": 0,
            "at_risk_count": 0,
            "champions_revenue": 0.0,
            "segments": [],
            "monthly": [],
            "categories": [],
        }

    metrics = kpis(rfm)
    at_risk_count = int(rfm["Segment"].isin(["At Risk", "Can't Lose Them"]).sum())
    champs_rev = float(rfm.loc[rfm["Segment"] == "Champions", "Monetary"].sum())

    total_rev = float(rfm["Monetary"].sum())
    seg_grp = (
        rfm.groupby("Segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            revenue=("Monetary", "sum"),
            avg_recency=("Recency", "mean"),
            avg_frequency=("Frequency", "mean"),
            avg_monetary=("Monetary", "mean"),
            avg_risk=("ChurnProbability", "mean"),
        )
    )
    order_map = {s: i for i, s in enumerate(SEGMENT_ORDER)}
    seg_grp["order"] = seg_grp["Segment"].map(order_map).fillna(99)
    seg_grp = seg_grp.sort_values("order").drop(columns=["order"])
    seg_rows = [
        {
            "segment": row["Segment"],
            "customers": int(row["customers"]),
            "revenue": round(float(row["revenue"]), 2),
            "share_revenue": float(row["revenue"] / total_rev) if total_rev else 0.0,
            "share_customers": float(row["customers"] / len(rfm)),
            "avg_recency": round(float(row["avg_recency"]), 1),
            "avg_frequency": round(float(row["avg_frequency"]), 1),
            "avg_monetary": round(float(row["avg_monetary"]), 2),
            "avg_risk": round(float(row["avg_risk"]), 4),
            "playbook": PLAYBOOKS.get(row["Segment"], ""),
        }
        for row in seg_grp.to_dict("records")
    ]

    tx_m = filtered_tx.copy()
    tx_m["month"] = pd.to_datetime(tx_m["transaction_date"]).dt.to_period("M").astype(str)
    monthly_df = (
        tx_m.groupby("month", as_index=False)
        .agg(revenue=("order_amount", "sum"), orders=("transaction_id", "nunique"))
        .sort_values("month")
    )
    monthly = [
        {"month": r["month"], "revenue": round(float(r["revenue"]), 2), "orders": int(r["orders"])}
        for r in monthly_df.to_dict("records")
    ]

    cat_df = (
        filtered_tx.groupby("category", as_index=False)
        .agg(revenue=("order_amount", "sum"), orders=("transaction_id", "nunique"))
        .sort_values("revenue", ascending=False)
    )
    categories = [
        {"category": r["category"], "revenue": round(float(r["revenue"]), 2), "orders": int(r["orders"])}
        for r in cat_df.to_dict("records")
    ]

    return {
        "empty": False,
        "kpis": {k: round(float(v), 4) if isinstance(v, float) else int(v) for k, v in metrics.items()},
        "total_customers": int(len(full_rfm)),
        "filtered_orders": int(len(filtered_tx)),
        "at_risk_count": at_risk_count,
        "champions_revenue": round(champs_rev, 2),
        "segments": seg_rows,
        "monthly": monthly,
        "categories": categories,
    }


@app.get("/api/customers")
def customers(
    segments: str | None = None,
    tiers: str | None = None,
    search: str | None = None,
    sort: str = "Monetary",
    direction: str = "desc",
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=5, le=200),
    include_scatter: bool = False,
) -> dict[str, Any]:
    state = _store.get()
    rfm = _filter_rfm(state["rfm"], segments, tiers)

    allowed_sorts = {"customer_id", "Recency", "Frequency", "Monetary", "ChurnProbability", "Segment", "RFM_Score"}
    sort_col = sort if sort in allowed_sorts else "Monetary"
    ascending = direction.lower() == "asc"

    if search and search.strip():
        q = search.strip().lower()
        rfm = rfm[
            rfm["customer_id"].astype(str).str.contains(q, regex=False)
            | rfm["Segment"].astype(str).str.lower().str.contains(q, regex=False)
            | rfm["RFM_Score"].astype(str).str.contains(q, regex=False)
        ]

    total = int(len(rfm))
    total_pages = max(1, math.ceil(total / page_size)) if total else 1
    clamped = max(1, min(page, total_pages))
    start = (clamped - 1) * page_size
    sorted_df = rfm.sort_values(sort_col, ascending=ascending)
    slice_df = sorted_df.iloc[start:start + page_size]

    rows = [
        {
            "customer_id": int(r["customer_id"]),
            "segment": r["Segment"],
            "rfm_score": str(r["RFM_Score"]),
            "recency": int(r["Recency"]),
            "frequency": int(r["Frequency"]),
            "monetary": round(float(r["Monetary"]), 2),
            "churn_probability": round(float(r["ChurnProbability"]), 4),
            "risk_tier": str(r["RiskTier"]),
            "model_eligible": bool(r.get("ModelEligible", r["Frequency"] >= MIN_ELIGIBLE_FREQUENCY)),
        }
        for r in slice_df.to_dict("records")
    ]

    result: dict[str, Any] = {
        "rows": rows,
        "total": total,
        "page": clamped,
        "page_size": page_size,
        "total_pages": total_pages,
    }
    if include_scatter:
        # Cap scatter payload at 900 deterministic points for buttery rendering.
        sample = sorted_df if len(sorted_df) <= 900 else sorted_df.sample(900, random_state=42)
        result["scatter"] = [
            {
                "customer_id": int(r["customer_id"]),
                "recency": int(r["Recency"]),
                "frequency": int(r["Frequency"]),
                "monetary": round(float(r["Monetary"]), 2),
                "segment": r["Segment"],
                "churn_probability": round(float(r["ChurnProbability"]), 4),
            }
            for r in sample.to_dict("records")
        ]
    return result


@app.get("/api/customers/{customer_id}")
def customer_detail(customer_id: int) -> dict[str, Any]:
    """Return full behavioral profile, local TreeSHAP drivers, and order history (no PII)."""
    state = _store.get()
    rfm = state["rfm"]
    match = rfm[rfm["customer_id"] == customer_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Customer #{customer_id} not found.")
    row = match.iloc[0]

    tx = state["tx"]
    cust_tx = tx[tx["customer_id"] == customer_id].sort_values("transaction_date", ascending=False)
    recent_orders = [
        {
            "transaction_id": int(o["transaction_id"]),
            "date": pd.Timestamp(o["transaction_date"]).strftime("%Y-%m-%d"),
            "amount": round(float(o["order_amount"]), 2),
            "item_count": int(o["item_count"]),
            "category": str(o["category"]),
        }
        for o in cust_tx.head(12).to_dict("records")
    ]
    cat_breakdown = [
        {"category": str(k), "orders": int(v)}
        for k, v in cust_tx["category"].value_counts().items()
    ]

    # Compute exact local TreeSHAP attributions for this single customer.
    local_shap: list[dict[str, Any]] = []
    mr = state["model_res"]
    if mr and "models" in mr and "xgboost" in mr["models"]:
        try:
            pipe = mr["models"]["xgboost"]
            feat_df = build_feature_matrix(match, tx, state["snapshot_date"])[FEATURE_COLUMNS]
            transformed = pipe[:-1].transform(feat_df)
            estimator = pipe.named_steps["model"]
            if hasattr(estimator, "get_booster"):
                import xgboost as xgb
                dmat = xgb.DMatrix(transformed, feature_names=FEATURE_COLUMNS)
                contribs = estimator.get_booster().predict(dmat, pred_contribs=True)[0, :-1]
                local_shap = sorted(
                    [
                        {
                            "feature": feat,
                            "value": round(float(feat_df.iloc[0][feat]), 2),
                            "impact": round(float(val), 4),
                        }
                        for feat, val in zip(FEATURE_COLUMNS, contribs)
                    ],
                    key=lambda x: abs(x["impact"]),
                    reverse=True,
                )
        except Exception:
            LOGGER.exception("api.local_shap_failed", extra={"customer_id": customer_id})

    first_date = pd.Timestamp(cust_tx["transaction_date"].min()).strftime("%Y-%m-%d") if not cust_tx.empty else None
    last_date = pd.Timestamp(cust_tx["transaction_date"].max()).strftime("%Y-%m-%d") if not cust_tx.empty else None
    freq = int(row["Frequency"])
    mon = float(row["Monetary"])

    return {
        "customer_id": int(row["customer_id"]),
        "segment": str(row["Segment"]),
        "rfm_score": str(row["RFM_Score"]),
        "r_score": int(row["R_score"]),
        "f_score": int(row["F_score"]),
        "m_score": int(row["M_score"]),
        "recency": int(row["Recency"]),
        "frequency": freq,
        "monetary": round(mon, 2),
        "avg_order_value": round(mon / freq if freq else 0.0, 2),
        "churn_probability": round(float(row["ChurnProbability"]), 4),
        "risk_tier": str(row["RiskTier"]),
        "model_eligible": bool(row.get("ModelEligible", freq >= MIN_ELIGIBLE_FREQUENCY)),
        "playbook": PLAYBOOKS.get(str(row["Segment"]), ""),
        "first_order_date": first_date,
        "last_order_date": last_date,
        "category_breakdown": cat_breakdown,
        "recent_orders": recent_orders,
        "local_shap": local_shap,
    }


@app.get("/api/churn")
def churn(segments: str | None = None, tiers: str | None = None) -> dict[str, Any]:
    state = _store.get()
    rfm = _filter_rfm(state["rfm"], segments, tiers)
    mr = state["model_res"]

    tier_rows = []
    for tier in ["High", "Medium", "Low"]:
        sub = rfm[rfm["RiskTier"] == tier]
        tier_rows.append({
            "tier": tier,
            "customers": int(len(sub)),
            "revenue": round(float(sub["Monetary"].sum()), 2),
            "avg_probability": round(float(sub["ChurnProbability"].mean()), 4) if len(sub) else 0.0,
        })

    high_df = rfm[rfm["RiskTier"] == "High"].sort_values("Monetary", ascending=False).head(50)
    queue = [
        {
            "customer_id": int(r["customer_id"]),
            "segment": r["Segment"],
            "recency": int(r["Recency"]),
            "frequency": int(r["Frequency"]),
            "monetary": round(float(r["Monetary"]), 2),
            "churn_probability": round(float(r["ChurnProbability"]), 4),
            "playbook": PLAYBOOKS.get(r["Segment"], ""),
        }
        for r in high_df.to_dict("records")
    ]

    model_payload: dict[str, Any] | None = None
    if mr and "xgboost" in mr and "error" not in mr["xgboost"]:
        shap_map = (mr.get("shap") or {}).get("global_mean_abs") or {}
        model_payload = {
            "training_mode": mr.get("training_mode"),
            "window": mr.get("window"),
            "threshold": round(float(mr.get("threshold", 0.5)), 4),
            "threshold_source": mr.get("threshold_source"),
            "imbalance": mr.get("imbalance"),
            "split": mr.get("split"),
            "leakage_note": mr.get("leakage_note"),
            "baseline": {k: v for k, v in mr["baseline"].items() if k != "precision_recall_curve"},
            "xgboost": {k: v for k, v in mr["xgboost"].items() if k != "precision_recall_curve"},
            "shap": [
                {"feature": feat, "importance": round(float(val), 4)}
                for feat, val in shap_map.items()
            ],
            "shap_method": (mr.get("shap") or {}).get("method"),
            "shap_rows": (mr.get("shap") or {}).get("sample_rows", 0),
        }

    return {
        "model": model_payload,
        "model_error": state["model_error"],
        "risk_tiers": tier_rows,
        "high_risk_queue": queue,
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> dict[str, Any]:
    state = _store.get()
    mr = state["model_res"]
    full_rfm = state["rfm"]
    if not mr or "models" not in mr or "xgboost" not in mr["models"]:
        raise HTTPException(status_code=503, detail="XGBoost model is not available for simulation.")

    r_sc = _quantile_score(req.recency, full_rfm["Recency"], higher_is_better=False)
    f_sc = _quantile_score(req.frequency, full_rfm["Frequency"], higher_is_better=True)
    m_sc = _quantile_score(req.monetary, full_rfm["Monetary"], higher_is_better=True)
    aov = req.monetary / req.frequency
    eff_gap = 0.0 if req.frequency == 1 else float(req.purchase_interval_avg)
    eff_tenure = max(float(req.tenure_days), float(req.recency))
    order_rate = req.frequency / max(eff_tenure / 30.0, 1.0)

    row = pd.DataFrame([{
        "Recency": req.recency,
        "Frequency": req.frequency,
        "Monetary": req.monetary,
        "avg_order_value": aov,
        "purchase_interval_avg": eff_gap,
        "tenure_days": eff_tenure,
        "order_rate_per_month": order_rate,
        "category_count": float(req.category_count),
        "R_score": r_sc,
        "F_score": f_sc,
        "M_score": m_sc,
    }])[FEATURE_COLUMNS]

    prob = float(mr["models"]["xgboost"].predict_proba(row)[0, 1])
    tier = classify_risk_tier(prob)

    if f_sc >= 4 and r_sc <= 2:
        segment = "Can't Lose Them"
    elif r_sc <= 2 and f_sc == 3:
        segment = "At Risk"
    elif r_sc == 3 and f_sc == 3:
        segment = "Needs Attention"
    elif r_sc >= 4 and f_sc >= 4:
        segment = "Champions"
    elif r_sc >= 4 and f_sc <= 2:
        segment = "Promising / New"
    elif r_sc >= 3 and f_sc >= 3:
        segment = "Loyal Customers"
    else:
        segment = "Hibernating / Lost"

    return {
        "probability": round(prob, 4),
        "risk_tier": tier,
        "segment": segment,
        "rfm_score": f"{r_sc}{f_sc}{m_sc}",
        "avg_order_value": round(aov, 2),
        "order_rate_per_month": round(order_rate, 2),
        "model_eligible": req.frequency >= MIN_ELIGIBLE_FREQUENCY,
        "playbook": PLAYBOOKS[segment],
    }


@app.get("/api/cohorts")
def cohorts(segments: str | None = None, tiers: str | None = None) -> dict[str, Any]:
    state = _store.get()
    full_rfm = state["rfm"]
    rfm = _filter_rfm(full_rfm, segments, tiers)
    if rfm.empty:
        return {"months": [], "matrix": [], "decay": [], "checkpoints": {}}

    if len(rfm) == len(full_rfm):
        coh = state["cohort"]
    else:
        tx = state["tx"]
        coh = _fast_cohort(tx[tx["customer_id"].isin(rfm["customer_id"])])

    months = sorted(int(m) for m in coh["month_index"].unique())
    piv = coh.pivot(index="cohort_month", columns="month_index", values="retention_rate").sort_index()
    sizes = coh.groupby("cohort_month")["cohort_size"].first().to_dict()
    matrix = [
        {
            "cohort": str(cohort_month),
            "size": int(sizes.get(cohort_month, 0)),
            "values": [
                None if pd.isna(piv.loc[cohort_month, m]) else round(float(piv.loc[cohort_month, m]), 4)
                for m in months
            ],
        }
        for cohort_month in piv.index
    ]

    decay_df = coh.groupby("month_index", as_index=False)["retention_rate"].mean().sort_values("month_index")
    decay = [
        {"month_index": int(r["month_index"]), "retention_rate": round(float(r["retention_rate"]), 4)}
        for r in decay_df.to_dict("records")
    ]
    dmap = {d["month_index"]: d["retention_rate"] for d in decay}
    checkpoints = {f"m{k}": dmap[k] for k in (1, 3, 6, 12) if k in dmap}
    return {"months": months, "matrix": matrix, "decay": decay, "checkpoints": checkpoints}


@app.get("/api/export/segments.xlsx")
def export_segments_xlsx(segments: str | None = None, tiers: str | None = None) -> Response:
    state = _store.get()
    rfm = _filter_rfm(state["rfm"], segments, tiers)
    out = rfm.rename(columns={"customer_id": "CustomerID"}).copy()
    cols = ["CustomerID", "Recency", "Frequency", "Monetary", "Segment", "ChurnProbability"]
    buf = io.BytesIO()
    out[cols].to_excel(buf, index=False, sheet_name="Customer Segments", engine="openpyxl")
    return Response(
        content=buf.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="customer_segments.xlsx"'},
    )


@app.get("/api/export/segments.csv")
def export_segments_csv(segments: str | None = None, tiers: str | None = None) -> Response:
    state = _store.get()
    rfm = _filter_rfm(state["rfm"], segments, tiers)
    cols = ["customer_id", "Segment", "RFM_Score", "Recency", "Frequency", "Monetary", "ChurnProbability", "RiskTier"]
    return Response(
        content=rfm[cols].to_csv(index=False).encode("utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="customer_segments.csv"'},
    )


@app.get("/api/export/eda.json")
def export_eda_json() -> Response:
    state = _store.get()
    if state["eda_cache"] is None:
        state["eda_cache"] = run_eda_on_frame(state["tx"], state["snapshot_date"])
    return Response(
        content=json.dumps(state["eda_cache"], indent=2).encode("utf-8"),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="eda_results.json"'},
    )


@app.get("/api/export/model.json")
def export_model_json() -> Response:
    state = _store.get()
    mr = state["model_res"]
    if not mr:
        raise HTTPException(status_code=404, detail="No model report available.")
    serializable = {k: v for k, v in mr.items() if k not in {"models", "customer_outputs"}}
    return Response(
        content=json.dumps(serializable, indent=2).encode("utf-8"),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="churn_model_results.json"'},
    )


# Serve the built React SPA when frontend/dist exists (single-command production run).
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and FRONTEND_DIST.resolve() in candidate.parents:
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
