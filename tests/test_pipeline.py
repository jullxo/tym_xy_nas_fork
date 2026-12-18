"""Unit tests for Milestones 1-4 logic (no running stack required)."""

from __future__ import annotations

import ast
import importlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.feature_engineering import MODEL_FEATURES, ROLLING_FEATURES
from src.common.modeling import (
    best_profit_threshold,
    build_pipeline,
    business_profit,
    evaluate,
    temporal_split,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- Milestone 1
@pytest.fixture(scope="module")
def spark():
    from src.common.spark_session import get_spark_session

    session = get_spark_session("pytest-features", master="local[1]", shuffle_partitions=1)
    yield session
    session.stop()


def _daily_frame(days: int = 40) -> pd.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for d in range(days):
        rows.append(
            {
                "emp_id": "EMP_0001",
                "event_timestamp": start + timedelta(days=d),
                "daily_hours": float(d),  # strictly increasing -> any look-ahead is visible
                "is_weekend_work": int(d % 7 in (5, 6)),
                "billable_ratio": 1.0 if d % 2 == 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_rolling_features_are_trailing_only(spark) -> None:
    from src.common.feature_engineering import add_rolling_features

    pdf = _daily_frame()
    sdf = spark.createDataFrame(pdf)
    out = add_rolling_features(sdf).orderBy("event_timestamp").toPandas()

    for d in (0, 3, 6, 10, 29, 39):
        row = out.iloc[d]
        lo7, lo30 = max(0, d - 6), max(0, d - 29)
        assert row["avg_daily_hours_7d"] == pytest.approx(np.mean(range(lo7, d + 1)))
        assert row["avg_daily_hours_30d"] == pytest.approx(np.mean(range(lo30, d + 1)))
        # overtime = days with hours > 9 within the trailing 7 rows
        assert row["overtime_days_7d"] == sum(1 for h in range(lo7, d + 1) if h > 9.0)
        assert row["weekend_work_days_30d"] == sum(1 for h in range(lo30, d + 1) if h % 7 in (5, 6))
    assert set(ROLLING_FEATURES).issubset(out.columns)
    assert "created_timestamp" in out.columns


def test_feast_definitions() -> None:
    features = importlib.import_module("feature_repo.features")
    fv = features.employee_churn_features
    assert fv.name == "employee_churn_features"
    assert fv.online is True
    assert features.employee.join_key == "emp_id"
    src = features.employee_features_source
    assert src.timestamp_field == "event_timestamp"
    assert src.created_timestamp_column == "created_timestamp"
    assert features.OFFLINE_FEATURES_URI.startswith("s3://feast-offline/")
    assert set(MODEL_FEATURES).issubset({f.name for f in fv.schema})


# --------------------------------------------------------------------------- Milestone 2
def test_business_profit_formula() -> None:
    y_true = [1, 1, 0, 0, 0]
    y_pred = [1, 0, 1, 1, 0]  # TP=1, FP=2
    assert business_profit(y_true, y_pred) == 1 * 13_000 - 2 * 2_000


def test_best_threshold_maximizes_profit() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.85, 0.2, 0.1, 0.05])
    threshold, profit = best_profit_threshold(y, proba)
    assert profit == 2 * 13_000 - 1 * 2_000
    assert 0.2 < threshold <= 0.8
    metrics = evaluate(y, proba, threshold)
    assert metrics["business_profit_eur"] == profit
    assert {"roc_auc", "f1", "business_profit_eur"}.issubset(metrics)


def _toy_training_frame(n_days: int = 60, n_emp: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2026-04-01", tz="UTC")
    rows = []
    for e in range(n_emp):
        for d in range(n_days):
            row = {c: float(rng.normal()) for c in MODEL_FEATURES}
            row.update(department="Data", seniority_level="Mid", work_mode="Remote")
            row.update(emp_id=f"EMP_{e:04d}", event_timestamp=start + pd.Timedelta(days=d))
            row["churned_within_30d"] = int(row["daily_hours"] > 1.0)
            rows.append(row)
    return pd.DataFrame(rows)


def test_temporal_split_is_strictly_chronological() -> None:
    df = _toy_training_frame()
    split = temporal_split(df, "2026-05-15")
    assert split.train["event_timestamp"].max() < pd.Timestamp("2026-05-15", tz="UTC")
    assert split.val["event_timestamp"].min() >= pd.Timestamp("2026-05-15", tz="UTC")
    assert len(split.train) + len(split.val) == len(df)
    embargoed = temporal_split(df, "2026-05-15", embargo_days=10)
    assert embargoed.train["event_timestamp"].max() < pd.Timestamp("2026-05-05", tz="UTC")


@pytest.mark.parametrize("family", ["logreg", "lightgbm"])
def test_pipelines_tolerate_missing_enps(family: str) -> None:
    df = _toy_training_frame()
    model = build_pipeline(family).fit(df[MODEL_FEATURES], df["churned_within_30d"])
    scoring = df[MODEL_FEATURES].head(50).copy()
    scoring.loc[scoring.index[:10], "enps_score"] = np.nan  # T2 upstream bug
    proba = model.predict_proba(scoring)[:, 1]
    assert np.isfinite(proba).all()


# --------------------------------------------------------------------------- Milestone 3
def test_batch_inference_is_decoupled_from_training_code() -> None:
    tree = ast.parse((REPO_ROOT / "src" / "03_batch_inference.py").read_text("utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert not any("train" in m or "modeling" in m for m in imported), imported
    source = (REPO_ROOT / "src" / "03_batch_inference.py").read_text("utf-8")
    assert "models:/" in source
    assert ".pkl" not in source and "joblib" not in source


# --------------------------------------------------------------------------- Milestone 4
def _evidently_like_result(psi: dict[str, float], share: float, count: int) -> dict:
    metrics = [
        {
            "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
            "value": {"count": float(count), "share": share},
        }
    ]
    metrics += [
        {"config": {"type": "evidently:metric_v2:ValueDrift", "column": c}, "value": v}
        for c, v in psi.items()
    ]
    return {"metrics": metrics, "tests": []}


def _current_frame(enps_null_share: float, hours: float) -> pd.DataFrame:
    n = 100
    df = pd.DataFrame(
        {
            "daily_hours": [hours] * n,
            "enps_score": [5.0] * n,
            "prediction_proba": [0.1] * n,
            "model_uri": ["models:/corptech_employee_churn@champion"] * n,
            "model_version": ["3"] * n,
        }
    )
    df.loc[: int(n * enps_null_share) - 1, "enps_score"] = np.nan
    return df


def test_drift_summary_stable_vs_drift() -> None:
    mon = importlib.import_module("src.04_drift_monitoring")

    stable = mon.summarize(
        _evidently_like_result(
            {"daily_hours": 0.004, "months_since_promotion": 1.3, "prediction_proba": 0.02},
            share=0.125,
            count=2,
        ),
        _current_frame(0.0, 5.3),
        "T1_normal",
        None,
    )
    assert stable.dataset_drift_detected is False  # calendar features alone never trigger
    assert stable.model_name == "corptech_employee_churn"
    assert stable.model_version == "3"
    assert stable.max_psi_feature == "months_since_promotion"

    drift = mon.summarize(
        _evidently_like_result(
            {"daily_hours": 4.41, "enps_score": 0.01, "prediction_proba": 0.35},
            share=0.188,
            count=3,
        ),
        _current_frame(0.15, 7.4),
        "T2_drift",
        None,
    )
    assert drift.dataset_drift_detected is True
    assert drift.prediction_drift_score == pytest.approx(0.35)
    assert drift.enps_missing_ratio == pytest.approx(0.15)
    assert drift.max_psi_feature == "daily_hours"
    assert "prediction_proba" not in drift.feature_psi


def test_push_metrics_uses_grafana_metric_names(monkeypatch) -> None:
    mon = importlib.import_module("src.04_drift_monitoring")
    captured = {}

    def fake_push(url, job, registry, grouping_key):
        captured.update(url=url, job=job, grouping_key=grouping_key)
        captured["names"] = {m.name for m in registry.collect()}

    import prometheus_client

    monkeypatch.setattr(prometheus_client, "push_to_gateway", fake_push)
    summary = mon.summarize(
        _evidently_like_result({"daily_hours": 4.4, "prediction_proba": 0.3}, 0.2, 3),
        _current_frame(0.15, 7.4),
        "T2_drift",
        None,
    )
    mon.push_metrics(summary, "http://pushgateway:9091")
    assert captured["job"] == "corptech_churn_drift"
    assert captured["grouping_key"] == {"batch": "T2_drift"}
    assert {
        "mlops_dataset_drift_detected",
        "mlops_dataset_drift_share",
        "mlops_prediction_drift_score",
        "mlops_data_drift_psi",
        "mlops_missing_value_ratio",
        "mlops_mean_predicted_churn_prob",
    }.issubset(captured["names"])
