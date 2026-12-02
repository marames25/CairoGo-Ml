"""Part 1 Tasks 1 & 2: Data Audit (join, shift, leakage, confounding) & MNAR analysis.

Owner: Person 1 — Data Audit
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def audit_zone_join(pack_dir: str | Path) -> dict[str, Any]:
    """Audit pickup_zone join against zones.csv and verify legacy_name repair."""
    pack_path = Path(pack_dir)
    zones = pd.read_csv(pack_path / "zones.csv")
    trips = pd.read_csv(pack_path / "trips.csv", usecols=["pickup_zone", "dropoff_zone"])

    zones["zone_name"] = zones["zone_name"].astype("string").str.strip()
    zones["legacy_name"] = zones["legacy_name"].astype("string").str.strip()
    pickup = trips["pickup_zone"].astype("string").str.strip()
    dropoff = trips["dropoff_zone"].astype("string").str.strip()

    valid_zones = set(zones["zone_name"].dropna())
    unmatched_mask = ~pickup.isin(valid_zones)
    unmatched_before = round(float(unmatched_mask.mean()), 6)
    unmatched_zones = sorted(pickup[unmatched_mask].dropna().unique().tolist())

    legacy_rows = zones.loc[
        zones["legacy_name"].notna() & (zones["legacy_name"] != zones["zone_name"]),
        ["legacy_name", "zone_name"],
    ]
    legacy_map = dict(zip(legacy_rows["legacy_name"], legacy_rows["zone_name"]))

    repaired_pickup = pickup.replace(legacy_map)
    repaired_dropoff = dropoff.replace(legacy_map)
    remaining_pickup = int((~repaired_pickup.isin(valid_zones)).sum())
    remaining_dropoff = int((~repaired_dropoff.isin(valid_zones)).sum())
    if remaining_pickup or remaining_dropoff:
        raise ValueError(
            f"Zone join still has unmatched rows after legacy_name repair "
            f"(pickup={remaining_pickup}, dropoff={remaining_dropoff})."
        )

    mapping_desc = ", ".join(f"{old} -> {new}" for old, new in sorted(legacy_map.items()))
    return {
        "unmatched_before": unmatched_before,
        "unmatched_zones": unmatched_zones,
        "fix": f"Map legacy_name to zone_name from zones.csv ({mapping_desc}) after whitespace strip.",
    }


def run_audit_and_mnar(pack_dir: str | Path) -> dict[str, Any]:
    """Run Task 1 (join, shift, leakage, confounding) and Task 2 (mnar).

    Returns a dictionary matching top-level keys of results.json:
        {
            "join": {"unmatched_before": float, "unmatched_zones": list[str], "fix": str},
            "shift": {"field": str, "day_estimate": str},
            "leakage": {"columns_removed": list[str], "single_feature_auc": dict[str, float]},
            "mnar": {
                "weather_missing_share": float,
                "weather_missing_fail_diff": float,
                "rating_missing_share": float,
                "rating_missing_fail_diff": float,
                "interpretation": "informative" | "random",
            },
            "confounding": {"global_slope": float, "within_slope": float, "confounder": str},
        }
    """
    pack_path = Path(pack_dir)
    # TODO(Person 1): add shift (Task 1.2), leakage (Task 1.3), confounding (Task 1.4), and mnar (Task 2).
    return {
        "join": audit_zone_join(pack_path),
    }
