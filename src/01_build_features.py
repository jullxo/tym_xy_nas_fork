"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

Pipeline:
1. Read the raw `T0` Parquet with PySpark (UTC session timezone).
2. Compute leak-free rolling 7d/30d behavioural features per `emp_id` with `Window`
   functions (`rowsBetween(-6, 0)` / `rowsBetween(-29, 0)`), see
   `src/common/feature_engineering.py`.
3. Write the feature table as a single Parquet object to MinIO
   (`s3://feast-offline/features/employee_churn_features.parquet`) with UTC timestamps.
4. `feast apply` the definitions from `feature_repo/features.py`, materialize into Redis and
   verify point-in-time-correct historical retrieval + online lookups.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from feature_repo.features import FEATURE_VIEW_NAME, OFFLINE_FEATURES_URI
from src.common.config import Settings
from src.common.feature_engineering import (
    CATEGORICAL_FEATURES,
    CREATED_TIMESTAMP_COL,
    ENTITY_KEY,
    RAW_NUMERIC_FEATURES,
    ROLLING_FEATURES,
    TIMESTAMP_COL,
    add_rolling_features,
)

logger = logging.getLogger("build_features")

FEATURE_TABLE_COLUMNS = (
    [ENTITY_KEY, TIMESTAMP_COL]
    + ROLLING_FEATURES
    + CATEGORICAL_FEATURES
    + RAW_NUMERIC_FEATURES
    + [CREATED_TIMESTAMP_COL]
)


def compute_features(input_path: Path) -> pd.DataFrame:
    """Compute rolling features with PySpark and return them as a UTC-aware pandas frame."""
    from src.common.spark_session import get_spark_session

    spark = get_spark_session("build-features")
    try:
        raw = spark.read.parquet(str(input_path))
        features = add_rolling_features(raw).select(*FEATURE_TABLE_COLUMNS)
        # Spark writes to a local staging dir; pyarrow then publishes ONE Parquet object to
        # MinIO (Feast's file offline store reads a single object most reliably, and this
        # avoids depending on Spark<->Arrow JVM flags for toPandas()).
        with tempfile.TemporaryDirectory(prefix="churn_features_") as tmp:
            staging = str(Path(tmp) / "features.parquet")
            features.orderBy(ENTITY_KEY, TIMESTAMP_COL).write.mode("overwrite").parquet(staging)
            pdf = pd.read_parquet(staging)
    finally:
        spark.stop()
    pdf = pdf.sort_values([ENTITY_KEY, TIMESTAMP_COL]).reset_index(drop=True)
    return normalize_timestamps(pdf)


def normalize_timestamps(pdf: pd.DataFrame) -> pd.DataFrame:
    """Ensure event/created timestamps are timezone-aware UTC (Spark returns naive UTC)."""
    for col in (TIMESTAMP_COL, CREATED_TIMESTAMP_COL):
        ts = pd.to_datetime(pdf[col])
        pdf[col] = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
    for col in ("overtime_days_7d", "weekend_work_days_30d", "is_weekend_work"):
        pdf[col] = pdf[col].astype("int32")
    return pdf


def write_offline_table(pdf: pd.DataFrame, output_uri: str, settings: Settings) -> None:
    """Write the feature frame as a single Parquet object (MinIO `s3://` or local path)."""
    table = pa.Table.from_pandas(pdf, preserve_index=False)
    if output_uri.startswith("s3://"):
        import s3fs

        fs = s3fs.S3FileSystem(
            key=settings.aws_access_key_id,
            secret=settings.aws_secret_access_key,
            client_kwargs={"endpoint_url": settings.s3_endpoint_url},
        )
        target = output_uri.removeprefix("s3://")
        if fs.exists(target):
            fs.rm(target, recursive=True)
        pq.write_table(table, target, filesystem=fs)
    else:
        Path(output_uri).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, output_uri)
    logger.info("Wrote %s feature rows -> %s", f"{len(pdf):,}", output_uri)


def sync_feast(feast_repo: Path, pdf: pd.DataFrame) -> None:
    """Apply Feast definitions, materialize to Redis and verify historical + online reads."""
    from feast import FeatureStore

    from feature_repo.features import employee, employee_churn_features, employee_features_source

    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([employee, employee_features_source, employee_churn_features])
    logger.info("Feast apply done (entity=emp_id, feature_view=%s)", FEATURE_VIEW_NAME)

    start = pdf[TIMESTAMP_COL].min().to_pydatetime() - timedelta(seconds=1)
    end = pdf[TIMESTAMP_COL].max().to_pydatetime() + timedelta(seconds=1)
    store.materialize(start_date=start, end_date=end, feature_views=[FEATURE_VIEW_NAME])
    logger.info("Materialized %s -> %s into Redis online store", start, end)

    verify_point_in_time(store, pdf)
    verify_online(store, pdf)


def verify_point_in_time(store, pdf: pd.DataFrame, sample_size: int = 500) -> None:
    """Prove the PIT join never returns a feature row stamped *after* the entity timestamp.

    For sampled rows at day D we query Feast at `D - 1 second`; a leak-free join must
    return the row from day `D - 1` (never day D itself).
    """
    refs = [f"{FEATURE_VIEW_NAME}:{c}" for c in ROLLING_FEATURES]
    offline = pdf.set_index([ENTITY_KEY, TIMESTAMP_COL])

    sample = pdf[[ENTITY_KEY, TIMESTAMP_COL]].sample(n=min(sample_size, len(pdf)), random_state=7)
    sample = sample[sample[TIMESTAMP_COL] > pdf[TIMESTAMP_COL].min()]
    probe = sample.assign(**{TIMESTAMP_COL: sample[TIMESTAMP_COL] - pd.Timedelta(seconds=1)})

    hist = store.get_historical_features(entity_df=probe, features=refs).to_df()
    assert len(hist) == len(probe), "PIT join must preserve the entity row count"

    hist = hist.sort_values([ENTITY_KEY, TIMESTAMP_COL]).reset_index(drop=True)
    expected_keys = list(
        zip(hist[ENTITY_KEY], hist[TIMESTAMP_COL] + pd.Timedelta(seconds=1) - pd.Timedelta(days=1))
    )
    expected = offline.loc[expected_keys, "avg_daily_hours_7d"].to_numpy()
    mismatches = int((~pd.Series(hist["avg_daily_hours_7d"].to_numpy()).eq(expected)).sum())
    assert mismatches == 0, f"Point-in-time leak detected in {mismatches} rows"
    logger.info(
        "PIT check OK: %d probes at D-1s returned the D-1 snapshot (no future leakage); "
        "null rolling features=%d",
        len(hist),
        int(hist[ROLLING_FEATURES].isna().sum().sum()),
    )


def verify_online(store, pdf: pd.DataFrame) -> None:
    """Read the latest materialized values for one active employee from Redis."""
    emp = "EMP_0001" if (pdf[ENTITY_KEY] == "EMP_0001").any() else pdf[ENTITY_KEY].iloc[0]
    refs = [f"{FEATURE_VIEW_NAME}:{c}" for c in ROLLING_FEATURES + ["enps_score", "department"]]
    online = store.get_online_features(features=refs, entity_rows=[{ENTITY_KEY: emp}]).to_dict()
    logger.info("Online features for %s (Redis): %s", emp, online)
    assert online["avg_daily_hours_7d"][0] is not None, "Online store returned no features"


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path} (run `make seed-data`)")

    settings = Settings.from_env()
    pdf = compute_features(input_path)
    write_offline_table(pdf, output_uri, settings)

    if skip_materialize:
        logger.info("--skip-materialize set: skipping Feast apply/materialize")
        return
    sync_feast(feast_repo, pdf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
