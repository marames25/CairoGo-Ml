"""Part 1 Task 5: Simplified Local-k research experiment (from scratch).

Owner: Person 4 — Local-k & Decision Policy
Reference: CairoGo_common/LOCAL_K_NOTES.md
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def run_local_k(pack_dir: str | Path) -> dict[str, Any]:
    """Run from-scratch Local-k selection & >=5 forward-in-time comparisons.

    Returns a dictionary matching results.json keys:
        {
            "validation_local_k": {"auc": float, "recall_at_15": float, "brier": float, "cost": float},
            "local_k": {
                "k_selected_on": "train_only",
                "n_resamples": int,
                "delta_cost_mean": float,
                "delta_cost_std": float,
                "claim": str,
                "mean_k_by_zone_type": dict[str, float],
                "failure_case_trip_ids": list[int],
                "failure_reasons": list[str],
            },
        }
    """
    raise NotImplementedError("Person 4 TODO: implement Local-k & forward-in-time evaluation.")
