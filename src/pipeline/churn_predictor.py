#!/usr/bin/env python
"""Reproducible Logistic Regression baseline and XGBoost churn model."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, precision_score, recall_score, confusion_matrix,
                             precision_recall_curve, average_precision_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data_quality import read_transactions
from .rfm_analysis import customer_rfm, DEFAULT_SNAPSHOT

RANDOM_STATE = 42


def build_features(transactions: pd.DataFrame, snapshot_date=DEFAULT_SNAPSHOT) -> pd.DataFrame:
    rfm = customer_rfm(transactions, snapshot_date)
    # Only behavioral features are used. RFM values are calculated from transactions, not PII.
    features = rfm[["customer_id", "Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score"]].copy()
    features["churn"] = rfm["ChurnEvent"]
    return features


def _pipeline(model) -> Pipeline:
    numeric = ["Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score"]
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("model", model)])


def evaluate(model, x_test, y_test, threshold=0.5) -> dict:
    prob = model.predict_proba(x_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "average_precision": float(average_precision_score(y_test, prob)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "precision_recall_curve": {"precision": precision_recall_curve(y_test, prob)[0].tolist(),
                                   "recall": precision_recall_curve(y_test, prob)[1].tolist()},
    }


def train_models(transactions: pd.DataFrame, snapshot_date=DEFAULT_SNAPSHOT, threshold=None) -> dict:
    features = build_features(transactions, snapshot_date)
    x = features.drop(columns=["customer_id", "churn"])
    y = features["churn"]
    imbalance = {"positive": int(y.sum()), "negative": int((1-y).sum()),
                 "ratio_negative_to_positive": float((1-y).sum() / max(1, y.sum()))}
    stratify = y if y.nunique() == 2 and y.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify)
    baseline = _pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))
    baseline.fit(x_train, y_train)
    if threshold is None:
        threshold = select_business_threshold(y_test, baseline.predict_proba(x_test)[:, 1])
    result = {"imbalance": imbalance, "baseline": evaluate(baseline, x_test, y_test, threshold)}
    try:
        from xgboost import XGBClassifier
        scale_pos_weight = max(1.0, imbalance["negative"] / max(1, imbalance["positive"]))
        primary = _pipeline(XGBClassifier(n_estimators=160, max_depth=3, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=1, scale_pos_weight=scale_pos_weight))
        primary.fit(x_train, y_train)
        result["xgboost"] = evaluate(primary, x_test, y_test, threshold)
        result["models"] = {"baseline": baseline, "xgboost": primary}
        result["test_ids"] = features.iloc[x_test.index]["customer_id"].tolist()
        return result
    except ImportError:
        result["xgboost"] = {"error": "xgboost is not installed"}
        result["models"] = {"baseline": baseline}
        return result


def save_report(result: dict, path: str | Path) -> None:
    serializable = {k: v for k, v in result.items() if k not in {"models", "customer_outputs"}}
    Path(path).write_text(json.dumps(serializable, indent=2), encoding="utf-8")

def shap_explanations(model, x_sample):
    """Return global mean absolute and local SHAP values for an XGBoost pipeline."""
    import shap
    feature_names = list(x_sample.columns)
    transformer = model[:-1]
    estimator = model.named_steps["model"]
    transformed = transformer.transform(x_sample)
    values = shap.TreeExplainer(estimator)(transformed).values
    global_importance = dict(sorted(zip(feature_names, abs(values).mean(axis=0)), key=lambda item: item[1], reverse=True))
    return {"global_mean_abs": {key: float(value) for key, value in global_importance.items()},
            "local": values[0].tolist() if len(values) else []}


def shap_explanations(model, x_sample):
    """Return SHAP values with a model-agnostic fallback for XGBoost version differences."""
    import shap
    feature_names = list(x_sample.columns)
    transformer = model[:-1]
    estimator = model.named_steps["model"]
    transformed = transformer.transform(x_sample)
    try:
        values = shap.TreeExplainer(estimator)(transformed).values
    except (ValueError, TypeError):
        background = transformed[:min(50, len(transformed))]
        explain = shap.Explainer(lambda values: estimator.predict_proba(values)[:, 1], background)
        values = explain(transformed).values
    if values.ndim == 3:
        values = values[:, :, 1]
    importance = dict(sorted(zip(feature_names, abs(values).mean(axis=0)),
                             key=lambda item: item[1], reverse=True))
    return {"global_mean_abs": {key: float(value) for key, value in importance.items()},
            "local": values[0].tolist() if len(values) else []}



def select_business_threshold(y_true, probabilities, minimum_recall=0.80):
    """Choose the highest-precision threshold that preserves minimum recall."""
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    candidates = [(float(p), float(r), float(t)) for p, r, t in zip(precision[:-1], recall[:-1], thresholds) if r >= minimum_recall]
    if not candidates:
        return 0.5
    return max(candidates, key=lambda item: (item[0], item[2]))[2]


def attach_churn_probabilities(rfm, model, features):
    """Return RFM output with model probabilities and canonical risk tiers."""
    probabilities = model.predict_proba(features)[:, 1]
    output = rfm.copy()
    output["ChurnProbability"] = probabilities
    output["RiskTier"] = pd.cut(probabilities, bins=[-float("inf"), 0.33, 0.66, float("inf")],
                                labels=["Low", "Medium", "High"], right=True).astype(str)
    return output


def run_churn_pipeline(transactions, snapshot_date=DEFAULT_SNAPSHOT, db_writeback=False):
    """Train models, attach primary probabilities, and optionally write analytics outputs."""
    features = build_features(transactions, snapshot_date)
    result = train_models(transactions, snapshot_date)
    primary = result["models"].get("xgboost")
    if primary is None:
        raise RuntimeError("XGBoost primary model is required for the V1 pipeline")
    model_features = features.drop(columns=["customer_id", "churn"])
    output = attach_churn_probabilities(customer_rfm(transactions, snapshot_date), primary, model_features)
    if db_writeback:
        from src.database.analytics import write_customer_analytics
        result["writeback_rows"] = write_customer_analytics(output)
    result["customer_outputs"] = output
    return result




