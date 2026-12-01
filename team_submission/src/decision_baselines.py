"""Part 2: Public holdout decision baseline comparisons (no_action, top_risk_contact, cost_aware, proposed).

Owner: Person 4 — Local-k & Decision Policy
Reference: CairoGo_common/DECISION_NOTES.md
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def compute_public_holdout_baselines(
    pack_dir: str | Path,
    submission_dir: str | Path,
) -> dict[str, Any]:
    """Run all 4 published policies on holdout_inputs.csv + holdout_predictions.csv.

    Returns a dictionary matching results.json -> decision keys:
        {
            "decision": {
                "rules_version": "V4",
                "policy_name": str,
                "public_holdout": {
                    "n_requests": int,
                    "capacity": int,
                    "budget": float,
                    "n_actions": int,
                    "total_cost": float,
                    "est_benefit": {
                        "no_action": 0,
                        "top_risk_contact": float,
                        "cost_aware": float,
                        "proposed": float,
                    },
                },
            }
        }
    """
    raise NotImplementedError("Person 4 TODO: compute Part 2 public_holdout baseline comparisons.")
