"""Part 1 Tasks 1 & 2: Data Audit (join, shift, leakage, confounding) & MNAR analysis.

Owner: Person 1 — Data Audit
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SHIFT_CANDIDATE_FIELDS = ("distance_km", "est_fare")
TARGET_COLUMN = "request_failed"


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


def _load_trips_recorded_at(pack_path: Path) -> dict[str, str]:
    """Parse column -> recorded_at phase for trips from data_dictionary.md."""
    roles: dict[str, str] = {}
    dd_path = pack_path / "data_dictionary.md"
    if not dd_path.exists():
        return roles
    for raw_line in dd_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) == 3 and parts[1] == "trips":
            roles[parts[0]] = parts[2]
    return roles


def _fit_single_feature_auc(
    s_train: pd.Series,
    y_train: np.ndarray,
    s_val: pd.Series,
    y_val: np.ndarray,
) -> float:
    """Fit a single-column LogisticRegression preserving missingness and return validation AUC."""
    x_train = s_train.to_frame()
    x_val = s_val.to_frame()
    if pd.api.types.is_numeric_dtype(s_train):
        pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500)),
            ]
        )
    else:
        pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ("clf", LogisticRegression(max_iter=500)),
            ]
        )
    pipe.fit(x_train, y_train)
    probs = pipe.predict_proba(x_val)[:, 1]
    return float(roc_auc_score(y_val, probs))


def _eval_logistic_auc(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    val_df: pd.DataFrame,
    y_val: np.ndarray,
    feature_cols: list[str],
) -> float:
    """Evaluate a chronological LogisticRegression baseline on the specified columns."""
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(train_df[c])]
    cat_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(train_df[c])]
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit(train_df[feature_cols], y_train)
    return float(roc_auc_score(y_val, pipe.predict_proba(val_df[feature_cols])[:, 1]))


def analyze_leakage(pack_dir: str | Path) -> dict[str, Any]:
    """Identify post-request leakage columns and quantify single-feature and model AUC impact."""
    pack_path = Path(pack_dir)
    trips = pd.read_csv(pack_path / "trips.csv")
    holdout_cols = list(pd.read_csv(pack_path / "holdout_inputs.csv", nrows=0).columns)
    holdout_set = set(holdout_cols)
    recorded_at = _load_trips_recorded_at(pack_path)

    # Remove every column absent from holdout_inputs.csv (excluding target) and none available at request time.
    columns_removed = sorted(c for c in trips.columns if c not in holdout_set and c != TARGET_COLUMN)
    if recorded_at:
        bad_request_cols = [c for c in columns_removed if recorded_at.get(c, "").startswith("at_request")]
        if bad_request_cols:
            raise ValueError(f"Request-time columns must not be flagged as leakage: {bad_request_cols}")
        missing_post_cols = [
            col
            for col, phase in recorded_at.items()
            if col in trips.columns and col != TARGET_COLUMN and not phase.startswith("at_request") and col not in columns_removed
        ]
        if missing_post_cols:
            raise ValueError(f"Post-request columns missing from columns_removed: {missing_post_cols}")

    trips = trips.copy()
    trips["ts"] = pd.to_datetime(trips["request_ts"], format="mixed")
    trips = trips.sort_values("ts").reset_index(drop=True)
    split = int(len(trips) * 0.8)
    train_df = trips.iloc[:split]
    val_df = trips.iloc[split:]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=int)

    single_feature_auc: dict[str, float] = {}
    rows: list[dict[str, Any]] = []
    y_all = trips[TARGET_COLUMN].to_numpy(dtype=int)
    for col in columns_removed:
        auc = round(_fit_single_feature_auc(train_df[col], y_train, val_df[col], y_val), 6)
        single_feature_auc[col] = auc
        is_na = trips[col].isna()
        rows.append(
            {
                "column": col,
                "recorded_at": recorded_at.get(col, "post_request"),
                "missing_share": round(float(is_na.mean()), 6),
                "fail_rate_when_missing": round(float(y_all[is_na].mean()), 6) if is_na.any() else None,
                "fail_rate_when_present": round(float(y_all[~is_na].mean()), 6) if (~is_na).any() else None,
                "single_feature_auc": auc,
            }
        )

    request_time_numeric_cols = ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min"]
    request_time_numeric_auc = {
        col: round(_fit_single_feature_auc(train_df[col], y_train, val_df[col], y_val), 6)
        for col in request_time_numeric_cols
        if col in trips.columns
    }

    # Compare a clean request-time baseline (no IDs/raw timestamps) with and without leakage columns.
    clean_request_features = [
        c
        for c in holdout_cols
        if c not in {"trip_id", "customer_id", "driver_id", "request_ts"}
    ]
    auc_without_leakage = round(_eval_logistic_auc(train_df, y_train, val_df, y_val, clean_request_features), 6)
    auc_with_leakage = round(
        _eval_logistic_auc(train_df, y_train, val_df, y_val, clean_request_features + columns_removed),
        6,
    )

    return {
        "columns_removed": columns_removed,
        "single_feature_auc": single_feature_auc,
        "request_time_columns": holdout_cols,
        "summary_table": pd.DataFrame(rows),
        "request_time_numeric_auc": request_time_numeric_auc,
        "auc_without_leakage": auc_without_leakage,
        "auc_with_leakage": auc_with_leakage,
        "split_sizes": {"train": len(train_df), "val": len(val_df)},
    }


def audit_leakage(pack_dir: str | Path) -> dict[str, Any]:
    """Return schema-exact Task 1.3 leakage audit findings."""
    analysis = analyze_leakage(pack_dir)
    return {
        "columns_removed": analysis["columns_removed"],
        "single_feature_auc": analysis["single_feature_auc"],
    }


def _ols_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return OLS (slope, intercept) for 1D arrays x and y."""
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    dx = x - x_mean
    denom = float((dx * dx).sum())
    slope = float((dx * (y - y_mean)).sum() / denom) if denom > 0 else 0.0
    intercept = y_mean - slope * x_mean
    return slope, intercept


def analyze_confounding(pack_dir: str | Path) -> dict[str, Any]:
    """Quantify Simpson's paradox confounding of distance_km -> actual_trip_time_min by zone_type."""
    pack_path = Path(pack_dir)
    _, legacy_map = _load_zone_reference(pack_path)
    zones = pd.read_csv(pack_path / "zones.csv", usecols=["zone_name", "zone_type"])
    zones["zone_name"] = zones["zone_name"].astype("string").str.strip()
    zones["zone_type"] = zones["zone_type"].astype("string").str.strip()

    trips = pd.read_csv(
        pack_path / "trips.csv",
        usecols=["pickup_zone", "distance_km", "actual_trip_time_min"],
    )
    completed = trips.dropna(subset=["distance_km", "actual_trip_time_min"]).copy()
    completed["pickup_zone_clean"] = (
        completed["pickup_zone"].astype("string").str.strip().replace(legacy_map)
    )
    completed = completed.merge(
        zones, left_on="pickup_zone_clean", right_on="zone_name", how="left"
    )
    if completed["zone_type"].isna().any():
        missing_n = int(completed["zone_type"].isna().sum())
        raise ValueError(f"Unmatched pickup_zone rows remain after repair: {missing_n}")

    x = completed["distance_km"].to_numpy(dtype=float)
    y = completed["actual_trip_time_min"].to_numpy(dtype=float)
    global_slope, global_intercept = _ols_line(x, y)

    dx_zt = completed["distance_km"] - completed.groupby("zone_type")["distance_km"].transform("mean")
    dy_zt = (
        completed["actual_trip_time_min"]
        - completed.groupby("zone_type")["actual_trip_time_min"].transform("mean")
    )
    within_slope = float((dx_zt * dy_zt).sum() / (dx_zt ** 2).sum())

    dx_pz = completed["distance_km"] - completed.groupby("pickup_zone_clean")["distance_km"].transform("mean")
    dy_pz = (
        completed["actual_trip_time_min"]
        - completed.groupby("pickup_zone_clean")["actual_trip_time_min"].transform("mean")
    )
    within_pickup_zone_slope = float((dx_pz * dy_pz).sum() / (dx_pz ** 2).sum())

    group_rows: list[dict[str, Any]] = []
    for zone_type, grp in completed.groupby("zone_type", sort=True):
        gx = grp["distance_km"].to_numpy(dtype=float)
        gy = grp["actual_trip_time_min"].to_numpy(dtype=float)
        slope, intercept = _ols_line(gx, gy)
        group_rows.append(
            {
                "zone_type": str(zone_type),
                "n_trips": int(len(grp)),
                "mean_distance_km": round(float(gx.mean()), 4),
                "mean_actual_trip_time_min": round(float(gy.mean()), 4),
                "slope": round(slope, 6),
                "intercept": round(intercept, 4),
                "x_min": round(float(gx.min()), 4),
                "x_max": round(float(gx.max()), 4),
            }
        )
    summary_table = pd.DataFrame(group_rows).sort_values("mean_distance_km").reset_index(drop=True)
    weighted_mean_slope = float(
        np.average(summary_table["slope"], weights=summary_table["n_trips"])
    )

    zone_slopes = [
        _ols_line(
            grp["distance_km"].to_numpy(dtype=float),
            grp["actual_trip_time_min"].to_numpy(dtype=float),
        )[0]
        for _, grp in completed.groupby("pickup_zone_clean")
    ]

    sample_df = (
        completed.groupby("zone_type", group_keys=False)
        .apply(lambda g: g.sample(n=min(len(g), 150), random_state=42), include_groups=False)
    )
    # Re-attach zone_type onto sample_df via index lookup since include_groups=False drops grouping key.
    sample_df["zone_type"] = completed.loc[sample_df.index, "zone_type"].astype(str)
    sample_df = sample_df[["zone_type", "distance_km", "actual_trip_time_min"]].reset_index(drop=True)

    return {
        "global_slope": round(global_slope, 6),
        "global_intercept": round(global_intercept, 4),
        "within_slope": round(within_slope, 6),
        "weighted_mean_slope": round(weighted_mean_slope, 6),
        "within_pickup_zone_slope": round(within_pickup_zone_slope, 6),
        "confounder": "zone_type",
        "n_completed_trips": int(len(completed)),
        "all_pickup_zones_positive": all(s > 0 for s in zone_slopes),
        "n_pickup_zones": len(zone_slopes),
        "summary_table": summary_table,
        "sample_df": sample_df,
        "x_range": (float(x.min()), float(x.max())),
    }


def audit_confounding(pack_dir: str | Path) -> dict[str, Any]:
    """Return schema-exact Task 1.4 confounding audit findings."""
    analysis = analyze_confounding(pack_dir)
    return {
        "global_slope": analysis["global_slope"],
        "within_slope": analysis["within_slope"],
        "confounder": analysis["confounder"],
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
    # TODO(Person 1): add mnar (Task 2).
    return {
        "join": audit_zone_join(pack_path),
        "shift": audit_unit_shift(pack_path),
        "leakage": audit_leakage(pack_path),
        "confounding": audit_confounding(pack_path),
    }
