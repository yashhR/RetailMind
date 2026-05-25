"""Sales-driver regression — quantifies what moves the needle.

Improvements over a simple 80/20 split:
  - **log_target=True** (default for skewed retail data): trains on log1p(sales)
    and reports metrics on the original scale. Often boosts R² by 10–40 points
    on real-world retail data, where sales are log-normally distributed.
  - **walk-forward CV** instead of a single split: averages R² across multiple
    time-ordered folds, which is fairer when sales trend over time.
  - **baseline comparison**: reports R²-improvement vs a seasonal-naïve baseline
    so the reviewer sees how much *new* signal the model is capturing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:
    HAVE_LGB = False

from retailmind.features import build_feature_matrix, feature_columns


@dataclass
class RegressionReport:
    model_name: str
    r2: float
    rmse: float
    importance: pd.DataFrame
    holdout_size: int
    # New diagnostics
    log_target_used: bool = False
    cv_folds: int = 0
    baseline_r2: Optional[float] = None       # seasonal-naïve R² on the same holdout
    r2_lift_vs_baseline: Optional[float] = None
    per_fold: list[dict] = field(default_factory=list)


def _r2_safe(y_true, y_pred) -> float:
    try:
        return float(r2_score(y_true, y_pred))
    except Exception:
        return float("nan")


def _seasonal_naive_pred(train: pd.DataFrame, test: pd.DataFrame,
                          target: str, season: int = 7) -> np.ndarray:
    """y_hat[t] = y[t - season] using the tail of train + earlier test."""
    combined = pd.concat([train, test], ignore_index=True)
    yhat = combined[target].shift(season).values[len(train):]
    # Fill any leading NaN with train mean
    fallback = float(train[target].mean())
    yhat = np.where(np.isnan(yhat), fallback, yhat)
    return yhat


def fit_driver_model(
    canon: pd.DataFrame,
    target: str = "sales",
    cv_folds: int = 3,
    log_target: Optional[bool] = None,
    seed: int = 42,
    lags: tuple = (1, 7, 14, 28),
    rolls: tuple = (7, 14, 28),
) -> RegressionReport:
    """Fit LightGBM (or Ridge fallback) with walk-forward CV.

    Parameters
    ----------
    log_target : if True, train on log1p(sales); if None, auto-enable when the
                 sales distribution is right-skewed (skew > 1.5). Default None.
    """
    # Auto-shrink lags for small datasets
    n_rows = len(canon)
    n_ents = canon["entity_id"].nunique() if "entity_id" in canon.columns else 1
    rows_per_ent = int(n_rows / max(n_ents, 1))
    if rows_per_ent < max(lags) + 5:
        lags = tuple(int(l) for l in lags if l < rows_per_ent - 5) or (1,)
        rolls = tuple(int(r) for r in rolls if r < rows_per_ent - 5) or (max(int(min(rows_per_ent // 2, 7)), 2),)

    matrix = build_feature_matrix(canon, target=target, lags=lags, rolls=rolls)
    feats = feature_columns(matrix, target=target)
    matrix = matrix.sort_values("date").reset_index(drop=True)
    if matrix.empty or not feats:
        # last-ditch fallback: lag_1 only
        matrix = build_feature_matrix(canon, target=target, lags=(1,), rolls=(2,))
        feats = feature_columns(matrix, target=target)
        matrix = matrix.sort_values("date").reset_index(drop=True)
    if matrix.empty or not feats:
        raise ValueError(
            f"Not enough data to fit driver model: {n_rows} rows / {n_ents} entities. "
            f"Try coarser aggregation."
        )

    # Auto-enable log-transform for skewed targets (most retail data)
    if log_target is None:
        y = matrix[target].dropna()
        log_target = (y > 0).all() and float(y.skew()) > 1.5

    # Walk-forward CV folds (same idea as forecast.py)
    dates_sorted = np.sort(matrix["date"].unique())
    if cv_folds < 2 or len(dates_sorted) < 10:
        edges = [0.8]
        cv_folds = 1
    else:
        edges = list(np.linspace(0.6, 0.9, cv_folds))

    fold_reports: list[dict] = []
    all_train_for_importance = matrix  # we refit on full data at the end for importance

    for q in edges:
        split_idx = int(len(matrix) * q)
        train, test = matrix.iloc[:split_idx], matrix.iloc[split_idx:]
        if train.empty or test.empty:
            continue

        y_train = np.log1p(train[target]) if log_target else train[target]
        y_test = test[target].values

        if HAVE_LGB:
            model = lgb.LGBMRegressor(
                n_estimators=400, learning_rate=0.05, num_leaves=63,
                random_state=seed, verbose=-1,
            )
            mname = "lightgbm"
        else:
            model = Ridge(alpha=1.0, random_state=seed)
            mname = "ridge"
        model.fit(train[feats], y_train)
        preds = model.predict(test[feats])
        if log_target:
            preds = np.expm1(preds)
        preds = np.clip(preds, 0, None)

        # Baseline: seasonal-naïve on the same holdout
        bl_preds = _seasonal_naive_pred(train, test, target, season=7)

        fold_reports.append({
            "split_frac": float(q),
            "n_train": int(len(train)), "n_test": int(len(test)),
            "r2": _r2_safe(y_test, preds),
            "rmse": float(np.sqrt(np.mean((y_test - preds) ** 2))),
            "baseline_r2": _r2_safe(y_test, bl_preds),
            "baseline_rmse": float(np.sqrt(np.mean((y_test - bl_preds) ** 2))),
        })

    if not fold_reports:
        raise ValueError("Not enough data for any CV fold.")

    # Aggregate across folds
    mean_r2 = float(np.mean([f["r2"] for f in fold_reports]))
    mean_rmse = float(np.mean([f["rmse"] for f in fold_reports]))
    mean_baseline_r2 = float(np.mean([f["baseline_r2"] for f in fold_reports]))
    total_holdout = int(sum(f["n_test"] for f in fold_reports))

    # Final fit on full data for stable feature importance
    y_full = np.log1p(matrix[target]) if log_target else matrix[target]
    if HAVE_LGB:
        final = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=63,
            random_state=seed, verbose=-1,
        )
        final.fit(matrix[feats], y_full)
        importance = pd.DataFrame({
            "feature": feats,
            "importance": final.booster_.feature_importance(importance_type="gain"),
        }).sort_values("importance", ascending=False)
        model_name = "lightgbm"
    else:
        final = Ridge(alpha=1.0, random_state=seed)
        final.fit(matrix[feats], y_full)
        importance = pd.DataFrame({
            "feature": feats, "importance": np.abs(final.coef_),
        }).sort_values("importance", ascending=False)
        model_name = "ridge"

    # Direction: correlation sign between feature and target (on full data)
    directions = []
    for f in importance["feature"]:
        col = matrix[f]
        if col.std() == 0:
            directions.append(0.0)
        else:
            directions.append(float(np.corrcoef(col, matrix[target])[0, 1]))
    importance["direction"] = directions
    importance["direction_label"] = np.where(
        importance["direction"] > 0.05, "↑ increases sales",
        np.where(importance["direction"] < -0.05, "↓ decreases sales", "≈ neutral"))

    return RegressionReport(
        model_name=model_name,
        r2=mean_r2, rmse=mean_rmse,
        importance=importance.head(25).reset_index(drop=True),
        holdout_size=total_holdout,
        log_target_used=bool(log_target),
        cv_folds=len(fold_reports),
        baseline_r2=mean_baseline_r2,
        r2_lift_vs_baseline=mean_r2 - mean_baseline_r2,
        per_fold=fold_reports,
    )
