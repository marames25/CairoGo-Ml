"""Part 1 Task 6 (Recent Period Shift & Repair) + Shared Request-Time Features (Task 8).

Owners:
    - Person 1 — Data Audit: `build_zones_lookup` & `repair_requests` (zone-name & unit-shift repairs)
    - Person 5 — Recent Data & Deployment: `build_features` & `evaluate_recent_repair`
Contract:
    - Used by BOTH training (modeling.py / local_k.py) AND inference (predict.py).
    - Must NEVER read post-request columns or raw pack CSVs at inference time.
    - Must handle unseen customer_id, driver_id, categories, and missing values gracefully.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd


SHIFT_START_DATE = "2026-08-31"
MILES_TO_KM = 1.60934
NUMERIC_REQUEST_COLUMNS = (
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
)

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


def build_zones_lookup(pack_dir: str | Path) -> dict[str, Any]:
    """Build serializable zones_lookup config from zones.csv for training and artifacts/."""
    zones = pd.read_csv(Path(pack_dir) / "zones.csv")
    zones["zone_name"] = zones["zone_name"].astype("string").str.strip()
    zones["legacy_name"] = zones["legacy_name"].astype("string").str.strip()
    zones["zone_type"] = zones["zone_type"].astype("string").str.strip()

    legacy_rows = zones.loc[
        zones["legacy_name"].notna() & (zones["legacy_name"] != zones["zone_name"]),
        ["legacy_name", "zone_name"],
    ]
    legacy_map = {
        str(old): str(new)
        for old, new in zip(legacy_rows["legacy_name"], legacy_rows["zone_name"])
    }
    zone_meta = {
        str(row["zone_name"]): {
            "zone_type": str(row["zone_type"]),
            "has_metro": int(row["has_metro"]),
        }
        for _, row in zones.iterrows()
    }
    return {
        "legacy_map": legacy_map,
        "zone_meta": zone_meta,
        "shift_day": SHIFT_START_DATE,
        "miles_to_km": MILES_TO_KM,
    }


def repair_requests(
    df: pd.DataFrame,
    zones_lookup: dict[str, Any],
) -> pd.DataFrame:
    """Apply zone-name normalization and unit-shift repair to raw request rows (Owner: Person 1)."""
    out = df.copy()
    legacy_map = zones_lookup.get("legacy_map", {})
    shift_day = pd.Timestamp(zones_lookup.get("shift_day", SHIFT_START_DATE))
    miles_to_km = float(zones_lookup.get("miles_to_km", MILES_TO_KM))

    for col in ("pickup_zone", "dropoff_zone"):
        if col in out.columns:
            cleaned = out[col].astype("string").str.strip()
            if legacy_map:
                cleaned = cleaned.replace(legacy_map)
            out[col] = cleaned

    for col in NUMERIC_REQUEST_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "request_ts" in out.columns and "distance_km" in out.columns:
        ts = pd.to_datetime(out["request_ts"], format="mixed", errors="coerce")
        shift_mask = ts.notna() & (ts >= shift_day) & out["distance_km"].notna()
        out.loc[shift_mask, "distance_km"] = out.loc[shift_mask, "distance_km"] * miles_to_km

    return out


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
