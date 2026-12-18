"""Shared, leak-free PySpark feature engineering for training (M1) and batch inference (M3).

Both `01_build_features.py` and `03_batch_inference.py` call `add_rolling_features` so the
exact same feature definitions are used offline and in production scoring. This module holds
*feature* logic only — it knows nothing about models, hyperparameters, or MLflow.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pyspark.sql import DataFrame

ENTITY_KEY = "emp_id"
TIMESTAMP_COL = "event_timestamp"
CREATED_TIMESTAMP_COL = "created_timestamp"
TARGET_COL = "churned_within_30d"

OVERTIME_HOURS_THRESHOLD = 9.0
WINDOW_7D_ROWS = 7  # current day + 6 previous daily snapshots
WINDOW_30D_ROWS = 30  # current day + 29 previous daily snapshots

ROLLING_FEATURES = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]

CATEGORICAL_FEATURES = ["department", "seniority_level", "work_mode"]

RAW_NUMERIC_FEATURES = [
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

NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ROLLING_FEATURES
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def add_rolling_features(df: DataFrame) -> DataFrame:
    """Append trailing 7d/30d behavioural features per employee without future leakage.

    Windows are partitioned by `emp_id`, ordered by `event_timestamp`, and bounded by
    `rowsBetween(-(N-1), 0)`: each row only aggregates the current day and the N-1 *preceding*
    daily snapshots, never rows that come later in time. The daily snapshot data is dense
    (one row per employee per calendar day), so N rows == N calendar days.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    ordered = Window.partitionBy(ENTITY_KEY).orderBy(F.col(TIMESTAMP_COL).asc())
    w7 = ordered.rowsBetween(-(WINDOW_7D_ROWS - 1), Window.currentRow)
    w30 = ordered.rowsBetween(-(WINDOW_30D_ROWS - 1), Window.currentRow)

    overtime_flag = F.when(F.col("daily_hours") > OVERTIME_HOURS_THRESHOLD, 1).otherwise(0)

    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(w7))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(w30))
        .withColumn("overtime_days_7d", F.sum(overtime_flag).over(w7).cast("int"))
        .withColumn(
            "weekend_work_days_30d",
            F.sum(F.coalesce(F.col("is_weekend_work"), F.lit(0))).over(w30).cast("int"),
        )
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(w30))
        .withColumn(CREATED_TIMESTAMP_COL, F.current_timestamp())
    )
