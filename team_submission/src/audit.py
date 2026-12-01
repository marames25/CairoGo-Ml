"""Part 1 Tasks 1 & 2: Data Audit (join, shift, leakage, confounding) & MNAR analysis.

Owner: Person 1 — Data Audit
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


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
    raise NotImplementedError("Person 1 TODO: implement Task 1 audit & Task 2 MNAR checks.")
