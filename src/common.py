"""Shared constants, data loading, feature engineering, splitting, and metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import holidays
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
TZ = "Europe/Istanbul"

# EÜAŞ Bursa Natural Gas Combined Cycle Power Plant nominal/installed capacity (MW).
# Source: EÜAŞ official nominal capacity (1432 MW); EPİAŞ plant metadata (id=687,
# shortName='BURSA DGKÇ', EIC='40W000000000201X') does not expose licensed MW.
CAPACITY_MW: float = 1432.0
CAPACITY_SOURCE: str = "EÜAŞ Bursa NGCCPP nominal capacity (1432 MW; EPİAŞ plant ID 687 / EIC 40W000000000201X)"

MODEL_COLORS: dict[str, str] = {
    "actual": "#111827",
    "naive_s24": "#94A3B8",
    "naive_s168": "#64748B",
    "arima": "#D97706",
    "ridge": "#2563EB",
    "mlp": "#7C3AED",
    "wavelet_arima": "#059669",
}

MODEL_LABELS: dict[str, str] = {
    "actual": "Actual",
    "naive_s24": "Seasonal Naive (24 h)",
    "naive_s168": "Seasonal Naive (168 h)",
    "arima": "ARIMA",
    "ridge": "Ridge Regression",
    "mlp": "MLP ANN",
    "wavelet_arima": "Wavelet-ARIMA",
}

NON_FEATURE_COLS = {"datetime", "generation_mwh", "is_imputed"}


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_data(path: str | Path = "data/processed/bursa_ccpp_hourly.csv") -> pd.DataFrame:
    """Load processed hourly Bursa CCPP dataset with timezone-aware +03:00 index order."""
    p = resolve_path(path)
    df = pd.read_csv(p)
    dt = pd.to_datetime(df["datetime"])
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(TZ)
    else:
        dt = dt.dt.tz_convert(TZ)
    df["datetime"] = dt
    df["generation_mwh"] = df["generation_mwh"].astype(float).clip(lower=0.0)
    if "is_imputed" in df.columns:
        df["is_imputed"] = df["is_imputed"].astype(bool)
    else:
        df["is_imputed"] = False
    for col in ("ptf", "load_plan"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df = df.sort_values("datetime").reset_index(drop=True)
    return df


def _compute_val_test_days(
    df: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.1
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compute chronological validation-start and test-start local-day boundaries."""
    dates = df["datetime"].dt.normalize()
    unique_days = np.sort(dates.unique())
    n_days = len(unique_days)
    n_train_days = int(n_days * train_frac)
    n_train_val_days = int(n_days * (train_frac + val_frac))
    n_train_days = max(1, min(n_train_days, n_days - 2))
    n_train_val_days = max(n_train_days + 1, min(n_train_val_days, n_days - 1))
    return pd.Timestamp(unique_days[n_train_days]), pd.Timestamp(unique_days[n_train_val_days])


def _compute_split_day(df: pd.DataFrame, train_frac: float = 0.8) -> pd.Timestamp:
    """Compute the first test day at an exact local-day boundary."""
    dates = df["datetime"].dt.normalize()
    unique_days = np.sort(dates.unique())
    n_train_days = int(len(unique_days) * train_frac)
    n_train_days = max(1, min(n_train_days, len(unique_days) - 1))
    return pd.Timestamp(unique_days[n_train_days])


def get_train_val_test_split(
    df: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.1
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological 70% train / 10% validation / 20% test split at day boundaries.

    Respects `df.attrs['val_day']` and `df.attrs['split_day']` when called on feature
    DataFrames produced by `build_features` so dropping initial lag NaNs never shifts
    either boundary.
    """
    val_day = df.attrs.get("val_day")
    split_day = df.attrs.get("split_day")
    if val_day is None or split_day is None:
        calc_val, calc_test = _compute_val_test_days(
            df, train_frac=train_frac, val_frac=val_frac
        )
        if val_day is None:
            val_day = calc_val
        if split_day is None:
            split_day = calc_test
    dates = df["datetime"].dt.normalize()
    train_df = df.loc[dates < val_day].copy().reset_index(drop=True)
    val_df = df.loc[(dates >= val_day) & (dates < split_day)].copy().reset_index(drop=True)
    test_df = df.loc[dates >= split_day].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def get_split(
    df: pd.DataFrame, train_frac: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/test split at a day boundary (first 80% days train, last 20% test).

    Respects `df.attrs['split_day']` when called on feature DataFrames produced by
    `build_features` so that dropping initial lag NaNs never shifts the test boundary.
    """
    split_day = df.attrs.get("split_day")
    if split_day is None:
        split_day = _compute_split_day(df, train_frac=train_frac)
    dates = df["datetime"].dt.normalize()
    train_df = df.loc[dates < split_day].copy().reset_index(drop=True)
    test_df = df.loc[dates >= split_day].copy().reset_index(drop=True)
    return train_df, test_df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal day-ahead features for day D using info <= D-1 23:00
    plus day-D calendar features and optional day-ahead exogenous variables (ptf, load_plan).

    Drops initial rows with NaNs (at the start of train only) and preserves the
    original 70/10/20 split boundaries in `attrs['val_day']` and `attrs['split_day']`.
    """
    work = df.sort_values("datetime").reset_index(drop=True)
    calc_val_day, calc_split_day = _compute_val_test_days(work, train_frac=0.7, val_frac=0.1)
    val_day = work.attrs.get("val_day") or calc_val_day
    split_day = work.attrs.get("split_day") or calc_split_day

    dt = work["datetime"]
    y = work["generation_mwh"].astype(float)

    out = pd.DataFrame(index=work.index)
    out["datetime"] = dt
    out["generation_mwh"] = y

    # Autoregressive lags at multiples of 24 h (strictly <= D-1 23:00)
    for lag in (24, 48, 72, 168, 336):
        out[f"lag_{lag}"] = y.shift(lag)

    # D-1 daily summary statistics (mean, min, max) and D-1 23:00 value
    local_date = dt.dt.normalize()
    daily_stats = y.groupby(local_date).agg(["mean", "min", "max"])
    prev_date = local_date - pd.Timedelta(days=1)
    out["prev_day_mean"] = prev_date.map(daily_stats["mean"]).astype(float)
    out["prev_day_min"] = prev_date.map(daily_stats["min"]).astype(float)
    out["prev_day_max"] = prev_date.map(daily_stats["max"]).astype(float)

    h23_mask = dt.dt.hour == 23
    h23_map = pd.Series(y.loc[h23_mask].to_numpy(), index=local_date.loc[h23_mask])
    out["prev_day_h23"] = prev_date.map(h23_map).astype(float)

    # 7-day mean of the same hour across days D-7 .. D-1
    same_hour_lags = pd.concat([y.shift(24 * k) for k in range(1, 8)], axis=1)
    out["same_hour_7d_mean"] = same_hour_lags.mean(axis=1, skipna=False)

    # Cyclical hour-of-day and month encodings
    hour = dt.dt.hour.astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    # Day-of-week one-hot (0=Mon .. 6=Sun) and weekend indicator
    dow = dt.dt.day_of_week
    for d in range(7):
        out[f"dow_{d}"] = (dow == d).astype(float)
    out["is_weekend"] = (dow >= 5).astype(float)

    month = dt.dt.month.astype(float)
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    # Turkish public holidays
    years = sorted(dt.dt.year.unique().tolist())
    tr_holidays = holidays.country_holidays("TR", years=years)
    out["is_holiday"] = dt.dt.date.map(lambda d: 1.0 if d in tr_holidays else 0.0)

    # Optional day-ahead known exogenous variables at time t
    for exog in ("ptf", "load_plan"):
        if exog in work.columns and work[exog].notna().all():
            out[exog] = work[exog].astype(float)

    # Drop NaN rows (start of train only: first 336 hours)
    out = out.dropna().reset_index(drop=True)
    out.attrs["val_day"] = val_day
    out.attrs["split_day"] = split_day
    return out


def get_feature_columns(feat_df: pd.DataFrame) -> list[str]:
    """Return ordered list of model input feature columns."""
    return [c for c in feat_df.columns if c not in NON_FEATURE_COLS]


def compute_metrics(
    y_true: Iterable[float],
    y_pred: Iterable[float],
    capacity_mw: float = CAPACITY_MW,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute day-ahead forecasting accuracy metrics on test set."""
    yt = np.asarray(list(y_true), dtype=float)
    yp = np.asarray(list(y_pred), dtype=float)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    nrmse_pct = float((rmse / capacity_mw) * 100.0)
    r2 = float(r2_score(yt, yp))
    denom = np.abs(yt) + np.abs(yp) + eps
    smape_pct = float(100.0 * np.mean(2.0 * np.abs(yp - yt) / denom))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "nRMSE_pct": nrmse_pct,
        "R2": r2,
        "sMAPE_pct": smape_pct,
    }
