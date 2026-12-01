"""Part 1 Task 6 (Recent Period Shift & Repair) + Shared Request-Time Features (Task 8).

Owner: Person 5 — Recent Data & Deployment
Contract:
    - Used by BOTH training (modeling.py / local_k.py) AND inference (predict.py).
    - Must NEVER read post-request columns or raw pack CSVs at inference time.
    - Must handle unseen customer_id, driver_id, categories, and missing values gracefully.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd


REQUEST_TIME_COLUMNS = [
    "trip_id",
    "customer_id",
    "driver_id",
    "request_ts",
    "pickup_zone",
    "dropoff_zone",
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "weather",
    "payment_method",
    "service_level",
]


def repair_requests(
    df: pd.DataFrame,
    zones_lookup: dict[str, Any],
) -> pd.DataFrame:
    """Apply zone-name normalization and unit-shift repair to raw request rows."""
    raise NotImplementedError("Person 5 TODO: implement zone-name & unit-shift repairs.")


def build_features(
    df: pd.DataFrame,
    zones_lookup: dict[str, Any],
    entity_priors: dict[str, Any],
) -> pd.DataFrame:
    """Build sanitized request-time feature matrix from raw request rows."""
    raise NotImplementedError("Person 5 TODO: implement leakage-free request-time features.")


def evaluate_recent_repair(
    pack_dir: str | Path,
    artifacts_dir: str | Path,
) -> dict[str, Any]:
    """Measure recall@15% on recent_labelled.csv before and after applying the shift repair.

    Returns:
        {"investigation": {"recall_before_fix": float, "recall_after_fix": float}}
    """
    raise NotImplementedError("Person 5 TODO: implement Task 6 recent_labelled before/after evaluation.")
