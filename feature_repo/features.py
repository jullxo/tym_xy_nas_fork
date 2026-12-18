"""Feast Feature Store definitions for CorpTech Employee Churn (Milestone 1).

- Entity `employee` keyed by `emp_id`.
- `FileSource` over the PySpark-built offline Parquet table in MinIO
  (`s3://feast-offline/features/employee_churn_features.parquet`).
- `FeatureView` `employee_churn_features` (online-enabled -> Redis) exposing rolling 7d/30d
  behavioural features plus profile & survey attributes.

Apply with `feast -c feature_repo apply` (or `FeatureStore(...).apply(...)` in
`src/01_build_features.py`).
"""

from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int32, String

OFFLINE_FEATURES_URI = os.getenv(
    "FEAST_OFFLINE_FEATURES_URI",
    "s3://feast-offline/features/employee_churn_features.parquet",
)
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
DEFAULT_FEATURE_TTL = timedelta(days=365)
FEATURE_VIEW_NAME = "employee_churn_features"

employee = Entity(
    name="emp_id",
    join_keys=["emp_id"],
    value_type=ValueType.STRING,
    description="CorpTech employee (EMP_0001 ... EMP_1200).",
)

employee_features_source = FileSource(
    name="employee_churn_features_source",
    path=OFFLINE_FEATURES_URI,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    s3_endpoint_override=S3_ENDPOINT_URL if OFFLINE_FEATURES_URI.startswith("s3://") else None,
    description="PySpark rolling behavioural + profile/survey features (01_build_features).",
)

employee_churn_features = FeatureView(
    name=FEATURE_VIEW_NAME,
    entities=[employee],
    ttl=DEFAULT_FEATURE_TTL,
    online=True,
    source=employee_features_source,
    schema=[
        # Rolling behavioural features (PySpark Window, leak-free)
        Field(name="avg_daily_hours_7d", dtype=Float64),
        Field(name="avg_daily_hours_30d", dtype=Float64),
        Field(name="overtime_days_7d", dtype=Int32),
        Field(name="weekend_work_days_30d", dtype=Int32),
        Field(name="avg_billable_ratio_30d", dtype=Float64),
        # Profile attributes
        Field(name="department", dtype=String),
        Field(name="seniority_level", dtype=String),
        Field(name="work_mode", dtype=String),
        Field(name="hourly_rate_eur", dtype=Float64),
        Field(name="compa_ratio", dtype=Float64),
        Field(name="tenure_years", dtype=Float64),
        Field(name="months_since_promotion", dtype=Float64),
        Field(name="distance_km", dtype=Float64),
        # Daily activity
        Field(name="daily_hours", dtype=Float64),
        Field(name="is_weekend_work", dtype=Int32),
        Field(name="billable_ratio", dtype=Float64),
        # Pulse survey drivers
        Field(name="enps_score", dtype=Float64),
        Field(name="work_life_balance", dtype=Float64),
        Field(name="compensation_fairness", dtype=Float64),
        Field(name="manager_support", dtype=Float64),
        Field(name="career_growth", dtype=Float64),
    ],
    tags={"team": "people-analytics", "domain": "employee_churn"},
)
