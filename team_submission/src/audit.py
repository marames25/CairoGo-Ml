"""Part 1 Tasks 1 & 2: Data Audit (join, shift, leakage, confounding) & MNAR analysis.

Owner: Person 1 — Data Audit
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SHIFT_CANDIDATE_FIELDS = ("distance_km", "est_fare")


def _load_zone_reference(pack_path: Path) -> tuple[set[str], dict[str, str]]:
    """Load valid zone_name set and legacy_name -> zone_name map from zones.csv."""
    zones = pd.read_csv(pack_path / "zones.csv")
    zones["zone_name"] = zones["zone_name"].astype("string").str.strip()
    zones["legacy_name"] = zones["legacy_name"].astype("string").str.strip()
    valid_zones = set(zones["zone_name"].dropna())
    legacy_rows = zones.loc[
        zones["legacy_name"].notna() & (zones["legacy_name"] != zones["zone_name"]),
        ["legacy_name", "zone_name"],
    ]
    return valid_zones, dict(zip(legacy_rows["legacy_name"], legacy_rows["zone_name"]))


def audit_zone_join(pack_dir: str | Path) -> dict[str, Any]:
    """Audit pickup_zone join against zones.csv and verify legacy_name repair."""
    pack_path = Path(pack_dir)
    valid_zones, legacy_map = _load_zone_reference(pack_path)
    trips = pd.read_csv(pack_path / "trips.csv", usecols=["pickup_zone", "dropoff_zone"])

    pickup = trips["pickup_zone"].astype("string").str.strip()
    dropoff = trips["dropoff_zone"].astype("string").str.strip()

    unmatched_mask = ~pickup.isin(valid_zones)
    unmatched_before = round(float(unmatched_mask.mean()), 6)
    unmatched_zones = sorted(pickup[unmatched_mask].dropna().unique().tolist())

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


def _best_step_changepoint(days: list[str], values: np.ndarray) -> dict[str, Any]:
    """Find the single-day step changepoint maximizing R^2 gain in log(values)."""
    if np.any(values <= 0):
        raise ValueError("Daily values must be strictly positive for log-scale changepoint detection.")
    log_vals = np.log(values.astype(float))
    n_days = len(log_vals)
    min_side = min(5, max(1, n_days // 4))
    if n_days < 2 * min_side:
        raise ValueError(f"Need at least {2 * min_side} days for changepoint detection, got {n_days}.")

    total_sse = float(((log_vals - log_vals.mean()) ** 2).sum())
    best: dict[str, Any] | None = None
    for idx in range(min_side, n_days - min_side + 1):
        pre = log_vals[:idx]
        post = log_vals[idx:]
        split_sse = float(((pre - pre.mean()) ** 2).sum() + ((post - post.mean()) ** 2).sum())
        r2_gain = (total_sse - split_sse) / total_sse if total_sse > 0 else 0.0
        pooled_sd = float(np.sqrt(split_sse / max(n_days - 2, 1)))
        se = pooled_sd * float(np.sqrt(1.0 / len(pre) + 1.0 / len(post)))
        t_stat = abs(float(post.mean() - pre.mean())) / se if se > 0 else 0.0
        if best is None or r2_gain > best["r2_gain"]:
            best = {
                "day_estimate": days[idx],
                "r2_gain": r2_gain,
                "t_stat": t_stat,
                "mean_before": float(values[:idx].mean()),
                "mean_after": float(values[idx:].mean()),
                "ratio_before_to_after": float(values[:idx].mean() / values[idx:].mean()),
            }
    assert best is not None
    return best


def analyze_unit_shift(pack_dir: str | Path) -> dict[str, Any]:
    """Detect unit shift on trips.csv + recent_labelled.csv (never holdout) with supporting diagnostics."""
    pack_path = Path(pack_dir)
    usecols = ["request_ts", "pickup_zone", "dropoff_zone", "distance_km", "est_fare"]
    frames = []
    for fname in ("trips.csv", "recent_labelled.csv"):
        part = pd.read_csv(pack_path / fname, usecols=usecols)
        part["source_file"] = fname
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)

    # trips.csv uses %m/%d/%Y %H:%M while recent_labelled.csv uses ISO timestamps.
    df["ts"] = pd.to_datetime(df["request_ts"], format="mixed")
    df["day"] = df["ts"].dt.strftime("%Y-%m-%d")

    daily = (
        df.groupby("day", as_index=False)
        .agg(
            source_file=("source_file", lambda s: ",".join(sorted(set(s)))),
            n_trips=("distance_km", "size"),
            distance_km_mean=("distance_km", "mean"),
            distance_km_median=("distance_km", "median"),
            est_fare_mean=("est_fare", "mean"),
            est_fare_median=("est_fare", "median"),
        )
        .sort_values("day")
        .reset_index(drop=True)
    )
    daily["fare_per_km_mean"] = daily["est_fare_mean"] / daily["distance_km_mean"]

    days = daily["day"].tolist()
    field_scores = {
        field: _best_step_changepoint(days, daily[f"{field}_mean"].to_numpy(dtype=float))
        for field in SHIFT_CANDIDATE_FIELDS
    }
    best_field = max(field_scores, key=lambda f: field_scores[f]["r2_gain"])
    day_estimate = field_scores[best_field]["day_estimate"]

    # Same-route comparison after legacy zone repair checks whether shift holds within fixed routes.
    _, legacy_map = _load_zone_reference(pack_path)
    for col in ("pickup_zone", "dropoff_zone"):
        df[col] = df[col].astype("string").str.strip().replace(legacy_map)

    def _route_stats(sub: pd.DataFrame, suffix: str) -> pd.DataFrame:
        return sub.groupby(["pickup_zone", "dropoff_zone"]).agg(
            **{
                f"n_{suffix}": ("distance_km", "size"),
                f"dist_mean_{suffix}": ("distance_km", "mean"),
                f"dist_med_{suffix}": ("distance_km", "median"),
                f"fare_mean_{suffix}": ("est_fare", "mean"),
                f"fare_med_{suffix}": ("est_fare", "median"),
            }
        )

    routes = _route_stats(df[df["day"] < day_estimate], "pre").join(
        _route_stats(df[df["day"] >= day_estimate], "post"), how="inner"
    )
    routes = routes[(routes["n_pre"] >= 3) & (routes["n_post"] >= 3)].copy()
    routes["dist_mean_ratio_pre_post"] = routes["dist_mean_pre"] / routes["dist_mean_post"]
    routes["dist_med_ratio_pre_post"] = routes["dist_med_pre"] / routes["dist_med_post"]
    routes["fare_mean_ratio_pre_post"] = routes["fare_mean_pre"] / routes["fare_mean_post"]
    routes["fare_med_ratio_pre_post"] = routes["fare_med_pre"] / routes["fare_med_post"]

    # Continuity check across dataset boundary (check for missing calendar days).
    parsed_days = pd.to_datetime(daily["day"])
    expected_days = int((parsed_days.max() - parsed_days.min()).days) + 1
    missing_calendar_days = expected_days - len(parsed_days)

    # Also check within-source stability so we verify the shift isn't masked by other breaks.
    within_trips_r2 = {
        f: _best_step_changepoint(
            daily.loc[daily["source_file"] == "trips.csv", "day"].tolist(),
            daily.loc[daily["source_file"] == "trips.csv", f"{f}_mean"].to_numpy(dtype=float),
        )["r2_gain"]
        for f in SHIFT_CANDIDATE_FIELDS
    }
    within_recent_r2 = {
        f: _best_step_changepoint(
            daily.loc[daily["source_file"] == "recent_labelled.csv", "day"].tolist(),
            daily.loc[daily["source_file"] == "recent_labelled.csv", f"{f}_mean"].to_numpy(dtype=float),
        )["r2_gain"]
        for f in SHIFT_CANDIDATE_FIELDS
    }

    return {
        "field": best_field,
        "day_estimate": day_estimate,
        "field_scores": field_scores,
        "within_source_max_r2": {"trips.csv": within_trips_r2, "recent_labelled.csv": within_recent_r2},
        "daily": daily,
        "routes": routes,
        "missing_calendar_days": missing_calendar_days,
    }


def audit_unit_shift(pack_dir: str | Path) -> dict[str, str]:
    """Return schema-exact Task 1.2 unit shift findings."""
    analysis = analyze_unit_shift(pack_dir)
    return {
        "field": analysis["field"],
        "day_estimate": analysis["day_estimate"],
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
    # TODO(Person 1): add leakage (Task 1.3), confounding (Task 1.4), and mnar (Task 2).
    return {
        "join": audit_zone_join(pack_path),
        "shift": audit_unit_shift(pack_path),
    }
