"""Part 1 Task 4 (Customer Segments) + Part 2 Segment Policy Test & Zone-Type Error Analysis.

Owner: Person 3 — Segmentation & NLP
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def run_segmentation_and_eval(
    pack_dir: str | Path,
    submission_dir: str | Path,
) -> dict[str, Any]:
    """Run K-means segmentation (writes segments.csv) + Part 2 segment policy test & error_by_group.

    Returns a dictionary matching results.json keys:
        {
            "segmentation": {
                "method": "kmeans",
                "k": int,
                "features": list[str],
                "scaled": bool,
                "silhouette": float,
                "stability_ari": float,
                "stability_method": str,
            },
            "segment_interpretations": dict[str, str],
            "decision": {
                "segments_analysis": {
                    "validation": str,
                    "policy_without_segments_sim": float,
                    "policy_with_segments_sim": float,
                    "difference": float,
                    "difference_std": float,
                    "claim": "helps" | "no_difference" | "hurts",
                    "explanation": str,
                    "segment_table": list[dict[str, Any]],
                },
                "error_by_group": {
                    "group": "pickup_zone_type",
                    "miss_rate": dict[str, float],
                    "worst_group": str,
                },
            },
        }
    """
    raise NotImplementedError("Person 3 TODO: implement Task 4 segmentation & Part 2 segment/group-miss analysis.")
