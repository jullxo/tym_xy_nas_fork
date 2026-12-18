"""Milestone 4: Evidently drift detection -> Prometheus Pushgateway & Postgres/Grafana.

1. Reference = labelled `T0` (raw); current = scored production batch (`T1_normal`/`T2_drift`).
   For prediction drift the reference also needs `prediction_proba`: it is taken from the
   reference file itself or merged from `--reference-predictions`
   (`data/predictions_T0_reference.parquet`, produced by `make infer`).
2. Evidently 0.7: `DataDriftPreset(method="psi")` over the monitored columns,
   `ValueDrift(prediction_proba, psi)` and `MissingValueCount(enps_score)`; HTML report saved.
3. Summary metrics -> Prometheus Pushgateway (job `corptech_churn_drift`, grouping key `batch`).
4. One audit row -> Postgres `mlops_monitoring.drift_runs`.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

logger = logging.getLogger("drift_monitoring")

MONITORED_FEATURES = [
    "department",
    "seniority_level",
    "work_mode",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]
PREDICTION_COL = "prediction_proba"
DEFAULT_REFERENCE_PREDICTIONS = Path("data/predictions_T0_reference.parquet")

PSI_FEATURE_THRESHOLD = 0.1  # Evidently default: column counts as drifted above this PSI
DATASET_DRIFT_SHARE_THRESHOLD = 0.3  # >= 30% of monitored columns drifted
PREDICTION_PSI_THRESHOLD = 0.2  # PSI >= 0.2 on prediction_proba = significant shift
SEVERE_FEATURE_PSI_THRESHOLD = 1.0  # any single input with PSI >= 1.0 = severe covariate shift
# Features that grow deterministically with the calendar (see data dictionary). They are still
# reported (PSI gauges + drifted share) but cannot alone trigger the severe-shift rule.
CALENDAR_DRIFT_FEATURES = {"tenure_years", "months_since_promotion"}


@dataclass
class DriftSummary:
    batch_name: str
    model_name: str
    model_version: str | None
    dataset_drift_detected: bool
    drifted_features_share: float
    drifted_features_count: int
    max_feature_psi: float
    max_psi_feature: str | None
    prediction_drift_score: float
    enps_missing_ratio: float
    daily_hours_mean: float
    mean_predicted_prob: float
    report_path: str | None
    drift_reasons: list[str] = field(default_factory=list)
    feature_psi: dict[str, float] = field(default_factory=dict)
    missing_ratio: dict[str, float] = field(default_factory=dict)


def attach_reference_predictions(ref: pd.DataFrame, reference_predictions: Path | None):
    """Bring `prediction_proba` into the reference frame when available."""
    if PREDICTION_COL in ref.columns:
        return ref
    if reference_predictions is None or not reference_predictions.exists():
        logger.warning(
            "Reference has no %s and %s not found -> prediction drift skipped "
            "(run `make infer` to score T0 as reference)",
            PREDICTION_COL,
            reference_predictions,
        )
        return ref
    preds = pd.read_parquet(
        reference_predictions, columns=["emp_id", "event_timestamp", PREDICTION_COL]
    )
    for frame in (ref, preds):
        frame["event_timestamp"] = pd.to_datetime(frame["event_timestamp"], utc=True)
    merged = ref.merge(preds, on=["emp_id", "event_timestamp"], how="left")
    logger.info("Merged reference %s from %s", PREDICTION_COL, reference_predictions)
    return merged


def run_evidently(ref_df: pd.DataFrame, curr_df: pd.DataFrame, html_report_path: Path | None):
    """Run the Evidently 0.7 report and return (result dict, monitored columns)."""
    from evidently import Report
    from evidently.metrics import MissingValueCount, ValueDrift
    from evidently.presets import DataDriftPreset

    has_pred = PREDICTION_COL in ref_df.columns and PREDICTION_COL in curr_df.columns
    columns = [c for c in MONITORED_FEATURES if c in ref_df.columns and c in curr_df.columns]
    if has_pred:
        columns.append(PREDICTION_COL)

    metrics = [DataDriftPreset(method="psi", columns=columns)]
    if has_pred:
        metrics.append(ValueDrift(column=PREDICTION_COL, method="psi"))
    metrics.append(MissingValueCount(column="enps_score"))

    report = Report(metrics, include_tests=True)
    snapshot = report.run(reference_data=ref_df[columns], current_data=curr_df[columns])
    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_report_path))
        logger.info("Saved Evidently HTML report -> %s", html_report_path)
    return snapshot.dict(), columns


def parse_result(result: dict) -> tuple[dict[str, float], float, int]:
    """Extract per-column PSI and the drifted-columns count/share from `snapshot.dict()`."""
    feature_psi: dict[str, float] = {}
    share, count = 0.0, 0
    for metric in result["metrics"]:
        cfg = metric.get("config", {})
        mtype = cfg.get("type", "")
        if mtype.endswith("ValueDrift") and cfg.get("column") not in feature_psi:
            feature_psi[cfg["column"]] = float(metric["value"])
        elif mtype.endswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
            count = int(metric["value"]["count"])
    return feature_psi, share, count


def summarize(
    result: dict,
    curr_df: pd.DataFrame,
    batch_name: str,
    html_report_path: Path | None,
) -> DriftSummary:
    feature_psi, share, count = parse_result(result)
    prediction_psi = feature_psi.get(PREDICTION_COL, 0.0)
    input_psi = {k: v for k, v in feature_psi.items() if k != PREDICTION_COL}
    max_feature = max(input_psi, key=input_psi.get) if input_psi else None
    max_psi = input_psi.get(max_feature, 0.0) if max_feature else 0.0

    reasons = []
    if share >= DATASET_DRIFT_SHARE_THRESHOLD:
        reasons.append(f"drifted share {share:.3f} >= {DATASET_DRIFT_SHARE_THRESHOLD}")
    if prediction_psi >= PREDICTION_PSI_THRESHOLD:
        reasons.append(f"prediction PSI {prediction_psi:.3f} >= {PREDICTION_PSI_THRESHOLD}")
    for feature, value in sorted(input_psi.items(), key=lambda kv: -kv[1]):
        if feature not in CALENDAR_DRIFT_FEATURES and value >= SEVERE_FEATURE_PSI_THRESHOLD:
            reasons.append(f"{feature} PSI {value:.3f} >= {SEVERE_FEATURE_PSI_THRESHOLD}")

    missing = {c: float(curr_df[c].isna().mean()) for c in MONITORED_FEATURES if c in curr_df}
    model_name = "unknown"
    model_version = None
    if "model_uri" in curr_df.columns and curr_df["model_uri"].notna().any():
        uri = str(curr_df["model_uri"].dropna().iloc[0])
        model_name = uri.removeprefix("models:/").split("@")[0].split("/")[0]
    if "model_version" in curr_df.columns and curr_df["model_version"].notna().any():
        model_version = str(curr_df["model_version"].dropna().iloc[0])

    return DriftSummary(
        batch_name=batch_name,
        model_name=model_name,
        model_version=model_version,
        dataset_drift_detected=bool(reasons),
        drifted_features_share=share,
        drifted_features_count=count,
        max_feature_psi=float(max_psi),
        max_psi_feature=max_feature,
        prediction_drift_score=float(prediction_psi),
        enps_missing_ratio=float(curr_df["enps_score"].isna().mean()),
        daily_hours_mean=float(curr_df["daily_hours"].mean()),
        mean_predicted_prob=float(curr_df[PREDICTION_COL].mean())
        if PREDICTION_COL in curr_df
        else 0.0,
        report_path=str(html_report_path) if html_report_path else None,
        drift_reasons=reasons,
        feature_psi=input_psi,
        missing_ratio=missing,
    )


def push_metrics(summary: DriftSummary, pushgateway_url: str) -> None:
    """Publish gauges to Prometheus Pushgateway (job + `batch` grouping key)."""
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    registry = CollectorRegistry()
    Gauge(
        METRIC_DATASET_DRIFT_DETECTED,
        "1 when dataset or prediction drift exceeds threshold",
        registry=registry,
    ).set(1.0 if summary.dataset_drift_detected else 0.0)
    Gauge(
        METRIC_DATASET_DRIFT_SHARE,
        "Share of monitored columns with detected drift",
        registry=registry,
    ).set(summary.drifted_features_share)
    Gauge(METRIC_PREDICTION_DRIFT_SCORE, "PSI on prediction_proba", registry=registry).set(
        summary.prediction_drift_score
    )
    Gauge(METRIC_MEAN_PREDICTED_PROB, "Mean predicted churn probability", registry=registry).set(
        summary.mean_predicted_prob
    )

    psi = Gauge(METRIC_DATA_DRIFT_PSI, "Per-feature PSI score", ["feature"], registry=registry)
    for feature, value in summary.feature_psi.items():
        psi.labels(feature=feature).set(value)

    missing = Gauge(
        METRIC_MISSING_VALUE_RATIO,
        "Missing-value share per feature",
        ["feature"],
        registry=registry,
    )
    for feature, value in summary.missing_ratio.items():
        missing.labels(feature=feature).set(value)

    push_to_gateway(
        pushgateway_url,
        job=PUSHGATEWAY_JOB_NAME,
        registry=registry,
        grouping_key={"batch": summary.batch_name},
    )
    logger.info(
        "Pushed metrics to %s (job=%s, batch=%s)",
        pushgateway_url,
        PUSHGATEWAY_JOB_NAME,
        summary.batch_name,
    )


def insert_drift_run(summary: DriftSummary, dsn: str) -> None:
    """Append one audit row to `mlops_monitoring.drift_runs`."""
    import psycopg2

    sql = """
        INSERT INTO drift_runs (
            batch_name, model_name, model_version, dataset_drift_detected,
            drifted_features_share, max_feature_psi, prediction_drift_score,
            enps_missing_ratio, daily_hours_mean, mean_predicted_prob, report_path
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    params = (
        summary.batch_name,
        summary.model_name,
        summary.model_version,
        summary.dataset_drift_detected,
        summary.drifted_features_share,
        summary.max_feature_psi,
        summary.prediction_drift_score,
        summary.enps_missing_ratio,
        summary.daily_hours_mean,
        summary.mean_predicted_prob,
        summary.report_path,
    )
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
    logger.info("Inserted drift_runs row for %s", summary.batch_name)


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
    reference_predictions: Path | None = DEFAULT_REFERENCE_PREDICTIONS,
    push: bool = True,
    persist: bool = True,
) -> DriftSummary:
    """Compute data/prediction drift with Evidently and publish to Prometheus + Postgres."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for path in (reference_path, current_path):
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

    settings = Settings.from_env()
    ref_df = attach_reference_predictions(pd.read_parquet(reference_path), reference_predictions)
    curr_df = pd.read_parquet(current_path)

    result, columns = run_evidently(ref_df, curr_df, html_report_path)
    summary = summarize(result, curr_df, batch_name, html_report_path)

    logger.info(
        "[%s] drift=%s share=%.3f (%d/%d cols) max_psi=%.4f (%s) pred_psi=%.4f "
        "enps_null=%.3f daily_hours_mean=%.2f mean_proba=%.4f",
        batch_name,
        "DRIFT" if summary.dataset_drift_detected else "STABLE",
        summary.drifted_features_share,
        summary.drifted_features_count,
        len(columns),
        summary.max_feature_psi,
        summary.max_psi_feature,
        summary.prediction_drift_score,
        summary.enps_missing_ratio,
        summary.daily_hours_mean,
        summary.mean_predicted_prob,
    )
    logger.info(
        "Per-feature PSI: %s",
        json.dumps({k: round(v, 4) for k, v in sorted(summary.feature_psi.items())}),
    )
    if summary.drift_reasons:
        logger.warning("Drift reasons: %s", "; ".join(summary.drift_reasons))

    if html_report_path is not None:
        html_report_path.with_suffix(".json").write_text(
            json.dumps(asdict(summary), indent=2), encoding="utf-8"
        )
    if push:
        push_metrics(summary, settings.pushgateway_url)
    if persist:
        insert_drift_run(summary, settings.monitoring_postgres_dsn)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference dataset Parquet (e.g. data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
    )
    parser.add_argument(
        "--reference-predictions",
        type=Path,
        default=DEFAULT_REFERENCE_PREDICTIONS,
        help="Scored T0 used as prediction_proba reference (default: "
        f"{DEFAULT_REFERENCE_PREDICTIONS}).",
    )
    parser.add_argument("--no-push", action="store_true", help="Skip Pushgateway export.")
    parser.add_argument("--no-db", action="store_true", help="Skip Postgres drift_runs insert.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
        reference_predictions=args.reference_predictions,
        push=not args.no_push,
        persist=not args.no_db,
    )
