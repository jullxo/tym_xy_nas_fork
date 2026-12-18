"""Helpers around Feast's file offline store."""

from __future__ import annotations

import logging

import pandas as pd

from src.common.feature_engineering import ENTITY_KEY, TIMESTAMP_COL

logger = logging.getLogger(__name__)


def get_historical_features_chunked(
    store,
    entity_df: pd.DataFrame,
    features: list[str],
    employees_per_chunk: int = 150,
) -> pd.DataFrame:
    """Run `store.get_historical_features` in employee batches.

    Feast's `file` offline store implements the point-in-time join as a per-key merge followed
    by a timestamp filter, so a single call over the full T0 spine (~1,200 employees x ~180 days
    on both sides) materializes tens of millions of intermediate rows and can exhaust memory.
    Batching by `emp_id` keeps the exact same PIT semantics (keys never cross batches) with a
    bounded memory footprint.
    """
    employees = entity_df[ENTITY_KEY].drop_duplicates().sort_values().to_list()
    parts = []
    for start in range(0, len(employees), employees_per_chunk):
        batch = set(employees[start : start + employees_per_chunk])
        chunk = entity_df[entity_df[ENTITY_KEY].isin(batch)]
        parts.append(store.get_historical_features(entity_df=chunk, features=features).to_df())
        logger.info(
            "Feast PIT join: %d/%d employees",
            min(start + employees_per_chunk, len(employees)),
            len(employees),
        )
    out = pd.concat(parts, ignore_index=True)
    out[TIMESTAMP_COL] = pd.to_datetime(out[TIMESTAMP_COL], utc=True)
    return out
