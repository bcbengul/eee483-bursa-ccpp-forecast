"""Causal rolling Wavelet-ARIMA and plain ARIMA (ablation) day-ahead forecasters.

Protocol (per PROJECT_SPEC.md):
- Chronological 70/10/20 day-boundary split via ``common.get_train_val_test_split(df)``.
- For each validation/test day D, take the causal trailing window of W=672 hours (28 days)
  ending at D-1 23:00.
- Wavelet-ARIMA: decompose each trailing window independently with
  ``pywt.mra(window, 'db4', level=3, transform='swt')`` -> [A3, D3, D2, D1]
  (exact additive MRA; never decompose the full series).
- Orders (p, d, q) in p in 0..3, d in 0..1, q in 0..2 are selected once per
  component (and once for plain ARIMA) by ADF+mean AIC across representative
  trailing windows strictly inside the 70% training set.
- Selected orders are evaluated causally on the 10% validation split and then on
  the untouched 20% test split.
- Forecast 24 steps ahead per component, sum reconstructions, and clip to
  [0, CAPACITY_MW].
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

# Avoid BLAS thread oversubscription when running joblib worker processes
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pywt
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import common  # noqa: E402

WINDOW_HOURS = 672  # 28 days = 84 * 2^3 (divisible by 8 for SWT level 3)
HORIZON_HOURS = 24
WAVELET_NAME = "db4"
DECOMP_LEVEL = 3
COMPONENT_NAMES = ("A3", "D3", "D2", "D1")


def decompose_window_mra(
    window: np.ndarray,
    wavelet: str = WAVELET_NAME,
    level: int = DECOMP_LEVEL,
    boundary: str = "symmetric_reflect",
) -> list[np.ndarray]:
    """Decompose a 1D causal window into additive SWT-MRA components [A3, D3, D2, D1].

    When `boundary='symmetric_reflect'` (default), the causal trailing window is
    extended solely with its own reversed copy `[window, window[::-1]]` prior to
    `pywt.mra(..., transform='swt')`, then sliced to `[:len(window)]`. This uses
    zero future information, removes periodic wrap-around cliffs at the forecast
    origin, and preserves exact additivity (`sum(comps) == window`).
    """
    arr = np.asarray(window, dtype=np.float64)
    n = len(arr)
    if n % (2**level) != 0:
        raise ValueError(
            f"Window length {n} must be divisible by 2**{level}={2**level}."
        )
    if boundary == "symmetric_reflect":
        w_ext = np.concatenate([arr, arr[::-1]])
        raw_comps = pywt.mra(w_ext, wavelet, level=level, transform="swt")
        comps = [np.asarray(c[:n], dtype=np.float64) for c in raw_comps]
    elif boundary == "periodic":
        raw_comps = pywt.mra(arr, wavelet, level=level, transform="swt")
        comps = [np.asarray(c, dtype=np.float64) for c in raw_comps]
    else:
        raise ValueError(f"Unsupported boundary mode: {boundary}")

    recon_err = float(np.max(np.abs(np.sum(comps, axis=0) - arr)))
    assert recon_err < 1e-6, f"MRA reconstruction error {recon_err:.3e} >= 1e-6"
    return comps


def _fit_single_arima_aic(
    series: np.ndarray, order: tuple[int, int, int]
) -> float | None:
    """Fit ARIMA(order) on one window and return AIC, or None on failure."""
    if np.ptp(series) < 1e-6:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        for enforce in (True, False):
            try:
                model = ARIMA(
                    series,
                    order=order,
                    enforce_stationarity=enforce,
                    enforce_invertibility=enforce,
                )
                res = model.fit()
                aic = float(res.aic)
                if np.isfinite(aic):
                    return aic
            except Exception:
                continue
    return None


def _eval_order_across_windows(
    key: str, windows: list[np.ndarray], order: tuple[int, int, int]
) -> dict:
    """Evaluate one (p, d, q) order across training windows."""
    aics = []
    for w in windows:
        aic = _fit_single_arima_aic(w, order)
        if aic is not None:
            aics.append(aic)
    n_valid = len(aics)
    mean_aic = float(np.mean(aics)) if n_valid > 0 else float("inf")
    return {
        "key": key,
        "order": order,
        "n_converged": n_valid,
        "n_total": len(windows),
        "mean_aic": mean_aic,
    }


def _determine_d_adf(windows: list[np.ndarray], alpha: float = 0.05) -> int:
    """Determine differencing order d in {0, 1} via median ADF test p-value.

    Comparing raw AIC across different `d` values in statsmodels is invalid because
    differencing changes the effective sample size and likelihood scale. Determining
    d via unit-root testing on training windows first, then selecting (p, q) by AIC,
    follows the standard Box-Jenkins / Hyndman-Khandakar procedure.
    """
    p_vals: list[float] = []
    for w in windows:
        if np.ptp(w) < 1e-6:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = adfuller(w, autolag="AIC")
            p_vals.append(float(res[1]))
        except Exception:
            continue
    if not p_vals:
        return 0
    return 1 if float(np.median(p_vals)) >= alpha else 0


def select_orders_batch_aic(
    series_windows_map: dict[str, list[np.ndarray]],
    p_vals: tuple[int, ...] = (0, 1, 2, 3),
    q_vals: tuple[int, ...] = (0, 1, 2),
    n_jobs: int = -1,
) -> dict[str, tuple[int, int, int]]:
    """Determine d in {0, 1} via ADF and select (p, q) by mean AIC on train windows."""
    tasks = []
    non_const_map: dict[str, list[np.ndarray]] = {}
    d_map: dict[str, int] = {}
    for key, windows_1d in series_windows_map.items():
        non_const = [w for w in windows_1d if np.ptp(w) >= 1e-6]
        non_const_map[key] = non_const
        if non_const:
            d_opt = _determine_d_adf(non_const)
            d_map[key] = d_opt
            for p in p_vals:
                for q in q_vals:
                    tasks.append((key, non_const, (p, d_opt, q)))

    raw_results = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_eval_order_across_windows)(key, wins, order)
        for key, wins, order in tasks
    )

    best_orders: dict[str, tuple[int, int, int]] = {}
    for key, non_const in non_const_map.items():
        if not non_const:
            best_orders[key] = (1, 0, 0)
            continue
        key_res = [r for r in raw_results if r["key"] == key]
        min_converged = max(1, len(non_const) // 2)
        feasible = [
            r
            for r in key_res
            if r["n_converged"] >= min_converged and np.isfinite(r["mean_aic"])
        ]
        if not feasible:
            feasible = [r for r in key_res if np.isfinite(r["mean_aic"])]
        if not feasible:
            best_orders[key] = (1, d_map[key], 0)
        else:
            best = min(feasible, key=lambda r: r["mean_aic"])
            best_orders[key] = tuple(best["order"])
    return best_orders


def _sample_training_windows(
    train_y: np.ndarray,
    window_len: int = WINDOW_HOURS,
    n_windows: int = 12,
) -> list[np.ndarray]:
    """Sample evenly spaced causal windows of length `window_len` from training data."""
    if len(train_y) < window_len:
        raise ValueError(
            f"Training series length {len(train_y)} < window length {window_len}."
        )
    # Candidate window end indices (inclusive slice [end-window_len : end])
    end_indices = np.linspace(window_len, len(train_y), num=n_windows, dtype=int)
    windows: list[np.ndarray] = []
    seen_ends: set[int] = set()
    for end_idx in end_indices:
        end_i = int(end_idx)
        if end_i in seen_ends:
            continue
        seen_ends.add(end_i)
        w = train_y[end_i - window_len : end_i]
        if np.ptp(w) >= 1e-6:
            windows.append(w)
    # If too few active windows were hit by uniform spacing, scan train for active windows
    if len(windows) < min(4, n_windows):
        step = max(24, (len(train_y) - window_len) // max(1, n_windows * 2))
        for end_i in range(window_len, len(train_y) + 1, step):
            if end_i in seen_ends:
                continue
            w = train_y[end_i - window_len : end_i]
            if np.ptp(w) >= 1e-6:
                windows.append(w)
                seen_ends.add(end_i)
            if len(windows) >= n_windows:
                break
    return windows


def _fit_and_forecast_1d(
    series: np.ndarray,
    order: tuple[int, int, int],
    steps: int = HORIZON_HOURS,
    max_abs_bound: float = 5.0 * common.CAPACITY_MW,
) -> tuple[np.ndarray, bool]:
    """Fit ARIMA(order) on 1D series and forecast `steps` ahead.

    Returns (forecast_array, used_fallback).
    """
    if np.ptp(series) < 1e-6:
        return np.full(steps, float(series[-1]), dtype=np.float64), False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        for enforce in (True, False):
            try:
                model = ARIMA(
                    series,
                    order=order,
                    enforce_stationarity=enforce,
                    enforce_invertibility=enforce,
                )
                res = model.fit()
                fc = np.asarray(res.forecast(steps=steps), dtype=np.float64)
                if np.all(np.isfinite(fc)) and np.max(np.abs(fc)) <= max_abs_bound:
                    return fc, False
            except Exception:
                continue

        # Secondary fallback: simple AR(1)
        try:
            res = ARIMA(series, order=(1, 0, 0)).fit()
            fc = np.asarray(res.forecast(steps=steps), dtype=np.float64)
            if np.all(np.isfinite(fc)) and np.max(np.abs(fc)) <= max_abs_bound:
                return fc, True
        except Exception:
            pass

    # Last-resort fallback: 24-hour seasonal persistence from the end of the window
    fallback_fc = np.asarray(series[-steps:], dtype=np.float64)
    return fallback_fc, True


def _forecast_single_day(
    window: np.ndarray,
    wavelet_orders: dict[str, tuple[int, int, int]],
    plain_order: tuple[int, int, int] | None,
    capacity_mw: float,
    horizon: int = HORIZON_HOURS,
    boundary: str = "symmetric_reflect",
    periodic_orders: dict[str, tuple[int, int, int]] | None = None,
) -> dict:
    """Run Wavelet-ARIMA (and optionally Plain ARIMA + periodic ablation) on one 672-h window."""
    # 1. Wavelet-ARIMA (primary: causal symmetric reflection padding)
    t0 = time.perf_counter()
    comps = decompose_window_mra(
        window, wavelet=WAVELET_NAME, level=DECOMP_LEVEL, boundary=boundary
    )
    comp_forecasts = []
    wa_fallbacks = 0
    for name, comp in zip(COMPONENT_NAMES, comps):
        fc, fb = _fit_and_forecast_1d(comp, wavelet_orders[name], steps=horizon)
        comp_forecasts.append(fc)
        if fb:
            wa_fallbacks += 1
    wa_pred = np.sum(comp_forecasts, axis=0)
    wa_pred = np.clip(wa_pred, 0.0, capacity_mw)
    wa_time = time.perf_counter() - t0

    out: dict = {
        "wa_pred": wa_pred,
        "wa_fallbacks": wa_fallbacks,
        "wa_time": wa_time,
    }

    # 2. Plain ARIMA (ablation)
    if plain_order is not None:
        t1 = time.perf_counter()
        ar_pred, ar_fb = _fit_and_forecast_1d(window, plain_order, steps=horizon)
        ar_pred = np.clip(ar_pred, 0.0, capacity_mw)
        ar_time = time.perf_counter() - t1
        out["ar_pred"] = ar_pred
        out["ar_fallback"] = int(ar_fb)
        out["ar_time"] = ar_time

    # 3. Unpadded periodic-boundary Wavelet-ARIMA ablation (if requested)
    if periodic_orders is not None:
        t2 = time.perf_counter()
        p_comps = decompose_window_mra(
            window, wavelet=WAVELET_NAME, level=DECOMP_LEVEL, boundary="periodic"
        )
        p_forecasts = []
        p_fb = 0
        for name, comp in zip(COMPONENT_NAMES, p_comps):
            fc, fb = _fit_and_forecast_1d(comp, periodic_orders[name], steps=horizon)
            p_forecasts.append(fc)
            if fb:
                p_fb += 1
        p_pred = np.clip(np.sum(p_forecasts, axis=0), 0.0, capacity_mw)
        p_time = time.perf_counter() - t2
        out["per_pred"] = p_pred
        out["per_fallbacks"] = p_fb
        out["per_time"] = p_time

    return out


def _save_outputs(
    model_key: str,
    test_dt: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict[str, float],
    extra_meta: dict,
    results_dir: Path,
) -> None:
    """Save predictions CSV and metrics JSON for one model."""
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_path = results_dir / f"{model_key}_predictions.csv"
    metrics_path = results_dir / f"{model_key}_metrics.json"

    pred_df = pd.DataFrame(
        {
            "datetime": test_dt.dt.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "y_true": y_true,
            "y_pred": y_pred,
        }
    )
    # Format +0300 -> +03:00 for clean ISO-8601 consistency
    pred_df["datetime"] = pred_df["datetime"].str.replace(
        r"([+-]\d{2})(\d{2})$", r"\1:\2", regex=True
    )
    pred_df.to_csv(pred_path, index=False)

    payload = {
        "model": model_key,
        **metrics,
        **extra_meta,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _select_illustrative_window(
    y_all: np.ndarray,
    dt_all: pd.Series,
    test_start_idx: int,
) -> tuple[pd.Series, np.ndarray]:
    """Select an active, low-outage 672-h trailing window in late train for MRA figure."""
    best_end = test_start_idx
    best_score = -1e18
    # Search trailing windows inside the last ~365 days of train for active operation
    search_start = max(WINDOW_HOURS, test_start_idx - 24 * 365)
    for end_idx in range(search_start, test_start_idx + 1, 24 * 7):
        w = y_all[end_idx - WINDOW_HOURS : end_idx]
        active_frac = float(np.mean(w > 10.0))
        score = active_frac * 1000.0 + float(np.std(w))
        if score > best_score:
            best_score = score
            best_end = end_idx
    sl = slice(best_end - WINDOW_HOURS, best_end)
    return dt_all.iloc[sl].reset_index(drop=True), y_all[sl]


def plot_wavelet_decomposition(
    dt_win: pd.Series,
    window: np.ndarray,
    figures_dir: Path,
) -> Path:
    """Plot example 672-h window and its causal reflection-padded SWT-MRA components.

    Overlaps unpadded periodic A3 on the A3 panel to illustrate the boundary
    wrap-around artefact eliminated by causal symmetric reflection padding.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    comps = decompose_window_mra(
        window, wavelet=WAVELET_NAME, level=DECOMP_LEVEL, boundary="symmetric_reflect"
    )
    comps_periodic = decompose_window_mra(
        window, wavelet=WAVELET_NAME, level=DECOMP_LEVEL, boundary="periodic"
    )
    recon_err = float(np.max(np.abs(np.sum(comps, axis=0) - window)))

    fig, axes = plt.subplots(
        5, 1, figsize=(10.5, 8.8), sharex=True, constrained_layout=True
    )

    series_list = [
        ("Original Generation (y)", window, common.MODEL_COLORS["actual"]),
        ("Approximation A3 (> 16 h trend)", comps[0], common.MODEL_COLORS["wavelet_arima"]),
        ("Detail D3 (8-16 h cycles)", comps[1], "#0284C7"),
        ("Detail D2 (4-8 h fluctuations)", comps[2], "#7C3AED"),
        ("Detail D1 (2-4 h high-frequency)", comps[3], "#D97706"),
    ]

    dt_vals = dt_win.dt.tz_localize(None)

    for idx, (ax, (title, vals, color)) in enumerate(zip(axes, series_list)):
        if idx == 1:
            ax.plot(
                dt_vals,
                vals,
                color=color,
                linewidth=1.3,
                label="A3 (causal symmetric reflection)",
            )
            ax.plot(
                dt_vals,
                comps_periodic[0],
                color="#DC2626",
                linewidth=1.0,
                linestyle="--",
                alpha=0.85,
                label="A3 (unpadded periodic wrap-around)",
            )
            ax.legend(loc="lower right", ncol=2, fontsize=8, frameon=True)
        else:
            ax.plot(dt_vals, vals, color=color, linewidth=1.1)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylabel("MWh", fontsize=9)
        if title.startswith("Original"):
            ax.set_title(
                f"{title}  |  W = {len(window)} h, Mean = {np.mean(vals):.1f} MWh, Std = {np.std(vals):.1f} MWh",
                loc="left",
                fontsize=10,
                fontweight="bold",
            )
        else:
            ax.axhline(0.0, color="#64748B", linewidth=0.6, alpha=0.6)
            mean_val = 0.0 if abs(float(np.mean(vals))) < 1e-9 else float(np.mean(vals))
            ax.set_title(
                f"{title}  |  Mean = {mean_val:.1f} MWh, Std = {np.std(vals):.1f} MWh",
                loc="left",
                fontsize=10,
                fontweight="bold",
            )

    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=4))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    axes[-1].set_xlabel("Timestamp (Local Time, +03:00)", fontsize=10)
    plt.setp(axes[-1].get_xticklabels(), rotation=20, ha="right")

    fig.suptitle(
        f"Causal SWT Multi-Resolution Analysis (db4, Level 3, Symmetric Reflection) — Recon Err: {recon_err:.2e} MWh",
        fontsize=11.5,
        fontweight="bold",
    )

    out_path = figures_dir / "wavelet_decomposition.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _pick_representative_test_week(
    test_dt: pd.Series,
    y_true: np.ndarray,
) -> tuple[int, int]:
    """Select a 168-h (7-day) active test week aligned to day boundaries."""
    n_days = len(y_true) // HORIZON_HOURS
    best_day = 0
    best_score = -1e18
    for d in range(0, max(1, n_days - 6)):
        s = d * HORIZON_HOURS
        e = s + 168
        seg = y_true[s:e]
        active_frac = float(np.mean(seg > 10.0))
        # Strongly prefer continuous active weeks with clear diurnal swings
        score = active_frac * 1000.0 + float(np.std(seg)) + 0.1 * float(np.mean(seg))
        if score > best_score:
            best_score = score
            best_day = d
    start = best_day * HORIZON_HOURS
    return start, start + 168


def plot_wavelet_forecast_week(
    test_dt: pd.Series,
    y_true: np.ndarray,
    y_pred_wa: np.ndarray,
    y_pred_ar: np.ndarray,
    figures_dir: Path,
) -> Path:
    """Plot 7-day test comparison: Actual vs Wavelet-ARIMA vs Plain ARIMA."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    s, e = _pick_representative_test_week(test_dt, y_true)
    dt_seg = test_dt.iloc[s:e].dt.tz_localize(None)
    yt = y_true[s:e]
    ywa = y_pred_wa[s:e]
    yar = y_pred_ar[s:e]

    wa_mae = float(np.mean(np.abs(ywa - yt)))
    ar_mae = float(np.mean(np.abs(yar - yt)))

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10.5, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )

    ax1.plot(
        dt_seg,
        yt,
        color=common.MODEL_COLORS["actual"],
        linewidth=1.8,
        label=common.MODEL_LABELS["actual"],
    )
    ax1.plot(
        dt_seg,
        ywa,
        color=common.MODEL_COLORS["wavelet_arima"],
        linewidth=1.6,
        label=f"{common.MODEL_LABELS['wavelet_arima']} (Week MAE: {wa_mae:.1f} MWh)",
    )
    ax1.plot(
        dt_seg,
        yar,
        color=common.MODEL_COLORS["arima"],
        linewidth=1.4,
        linestyle="--",
        label=f"{common.MODEL_LABELS['arima']} (Week MAE: {ar_mae:.1f} MWh)",
    )
    ax1.set_ylabel("Generation (MWh)", fontsize=10)
    y_min = float(min(yt.min(), ywa.min(), yar.min()))
    y_max = float(max(yt.max(), ywa.max(), yar.max()))
    ax1.set_ylim(y_min - 40.0, y_max + 150.0)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)
    ax1.set_title(
        f"Day-Ahead Forecast Comparison (Test Week: {dt_seg.iloc[0]:%Y-%m-%d} to {dt_seg.iloc[-1]:%Y-%m-%d})",
        fontsize=11.5,
        fontweight="bold",
    )

    ax2.plot(
        dt_seg,
        ywa - yt,
        color=common.MODEL_COLORS["wavelet_arima"],
        linewidth=1.3,
        label="Wavelet-ARIMA Error",
    )
    ax2.plot(
        dt_seg,
        yar - yt,
        color=common.MODEL_COLORS["arima"],
        linewidth=1.2,
        linestyle="--",
        label="Plain ARIMA Error",
    )
    ax2.axhline(0.0, color="#64748B", linewidth=0.8)
    ax2.set_ylabel("Forecast Error (MWh)", fontsize=10)
    ax2.set_xlabel("Timestamp (Local Time, +03:00)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)

    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.setp(ax2.get_xticklabels(), rotation=15, ha="right")

    out_path = figures_dir / "wavelet_forecast_week.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def run_pipeline(
    data_path: str | Path = "data/processed/bursa_ccpp_hourly.csv",
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
    n_jobs: int = -1,
    n_aic_windows: int = 8,
) -> dict:
    """Execute end-to-end Wavelet-ARIMA + plain ARIMA ablation pipeline."""
    t_total_start = time.perf_counter()

    df = common.load_data(data_path)
    train_df, val_df, test_df = common.get_train_val_test_split(df)

    # Verify strict chronological hourly alignment
    n_train = len(train_df)
    n_val = len(val_df)
    n_test = len(test_df)
    if n_val % HORIZON_HOURS != 0:
        raise ValueError(f"Validation set length {n_val} is not a multiple of {HORIZON_HOURS}.")
    if n_test % HORIZON_HOURS != 0:
        raise ValueError(f"Test set length {n_test} is not a multiple of {HORIZON_HOURS}.")

    # Ensure full_df concatenation matches train -> val -> test seamlessly
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    y_all = full_df["generation_mwh"].to_numpy(dtype=np.float64)
    dt_all = full_df["datetime"]

    # Verify val and test days have exact 24h progression
    val_hours = val_df["datetime"].dt.hour.to_numpy()
    if not np.array_equal(val_hours, np.tile(np.arange(HORIZON_HOURS), n_val // HORIZON_HOURS)):
        raise ValueError("Validation timestamps are not aligned to complete 00:00..23:00 days.")
    test_hours = test_df["datetime"].dt.hour.to_numpy()
    expected_hours = np.tile(np.arange(HORIZON_HOURS), n_test // HORIZON_HOURS)
    if not np.array_equal(test_hours, expected_hours):
        raise ValueError("Test timestamps are not aligned to complete 00:00..23:00 days.")

    # 1. Sample trailing training windows strictly from 70% train_df for ADF+AIC order selection
    train_y = train_df["generation_mwh"].to_numpy(dtype=np.float64)
    train_windows = _sample_training_windows(
        train_y, window_len=WINDOW_HOURS, n_windows=n_aic_windows
    )

    # Decompose each training window causally (symmetric reflection + periodic ablation)
    t_aic_start = time.perf_counter()
    series_windows_map: dict[str, list[np.ndarray]] = {
        name: [] for name in COMPONENT_NAMES
    }
    periodic_windows_map: dict[str, list[np.ndarray]] = {
        f"per_{name}": [] for name in COMPONENT_NAMES
    }
    for w in train_windows:
        comps = decompose_window_mra(
            w, wavelet=WAVELET_NAME, level=DECOMP_LEVEL, boundary="symmetric_reflect"
        )
        for name, c in zip(COMPONENT_NAMES, comps):
            series_windows_map[name].append(c)
        p_comps = decompose_window_mra(
            w, wavelet=WAVELET_NAME, level=DECOMP_LEVEL, boundary="periodic"
        )
        for name, c in zip(COMPONENT_NAMES, p_comps):
            periodic_windows_map[f"per_{name}"].append(c)

    series_windows_map["raw"] = train_windows
    all_windows_map = {**series_windows_map, **periodic_windows_map}

    selected_orders = select_orders_batch_aic(all_windows_map, n_jobs=n_jobs)
    aic_total_time = time.perf_counter() - t_aic_start

    wavelet_orders = {name: selected_orders[name] for name in COMPONENT_NAMES}
    periodic_orders = {name: selected_orders[f"per_{name}"] for name in COMPONENT_NAMES}
    plain_order = selected_orders["raw"]

    # Apportion AIC selection time proportionally across primary (4), ablation (4), plain (1)
    aic_wa_time = aic_total_time * (4.0 / 9.0)
    aic_per_time = aic_total_time * (4.0 / 9.0)
    aic_ar_time = aic_total_time * (1.0 / 9.0)

    print(
        f"[AIC] Selected orders ({len(train_windows)} train-70% windows, {aic_total_time:.2f}s): "
        f"Wavelet(reflect)={wavelet_orders}, Plain ARIMA={plain_order}, "
        f"Wavelet(periodic ablation)={periodic_orders}",
        flush=True,
    )

    # 2a. Causal rolling 24h day-ahead evaluation on 10% Validation split
    n_val_days = n_val // HORIZON_HOURS
    windows_for_val = [
        y_all[n_train + d * HORIZON_HOURS - WINDOW_HOURS : n_train + d * HORIZON_HOURS]
        for d in range(n_val_days)
    ]
    val_results = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_forecast_single_day)(
            win,
            wavelet_orders,
            plain_order,
            common.CAPACITY_MW,
            HORIZON_HOURS,
            "symmetric_reflect",
            periodic_orders,
        )
        for win in windows_for_val
    )
    y_val_true = val_df["generation_mwh"].to_numpy(dtype=np.float64)
    y_val_pred_wa = np.concatenate([r["wa_pred"] for r in val_results])
    y_val_pred_ar = np.concatenate([r["ar_pred"] for r in val_results])
    y_val_pred_per = np.concatenate([r["per_pred"] for r in val_results])
    val_wa_metrics = common.compute_metrics(y_val_true, y_val_pred_wa)
    val_ar_metrics = common.compute_metrics(y_val_true, y_val_pred_ar)
    val_per_metrics = common.compute_metrics(y_val_true, y_val_pred_per)
    val_wa_fallbacks = int(sum(r["wa_fallbacks"] for r in val_results))
    val_ar_fallbacks = int(sum(r["ar_fallback"] for r in val_results))
    val_per_fallbacks = int(sum(r["per_fallbacks"] for r in val_results))

    # 2b. Causal rolling 24h day-ahead forecasts over untouched 20% Test days
    n_test_days = n_test // HORIZON_HOURS
    test_offset = n_train + n_val
    windows_for_test = [
        y_all[test_offset + d * HORIZON_HOURS - WINDOW_HOURS : test_offset + d * HORIZON_HOURS]
        for d in range(n_test_days)
    ]

    t_roll_start = time.perf_counter()
    day_results = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_forecast_single_day)(
            win,
            wavelet_orders,
            plain_order,
            common.CAPACITY_MW,
            HORIZON_HOURS,
            "symmetric_reflect",
            periodic_orders,
        )
        for win in windows_for_test
    )
    wall_roll_time = time.perf_counter() - t_roll_start

    y_pred_wa = np.concatenate([r["wa_pred"] for r in day_results])
    y_pred_ar = np.concatenate([r["ar_pred"] for r in day_results])
    y_pred_per = np.concatenate([r["per_pred"] for r in day_results])
    y_true = test_df["generation_mwh"].to_numpy(dtype=np.float64)

    wa_cpu_time = sum(r["wa_time"] for r in day_results)
    ar_cpu_time = sum(r["ar_time"] for r in day_results)
    per_cpu_time = sum(r["per_time"] for r in day_results)
    total_cpu = wa_cpu_time + ar_cpu_time + per_cpu_time + 1e-9

    wa_roll_wall = wall_roll_time * (wa_cpu_time / total_cpu)
    ar_roll_wall = wall_roll_time * (ar_cpu_time / total_cpu)
    per_roll_wall = wall_roll_time * (per_cpu_time / total_cpu)

    wa_fallbacks = int(sum(r["wa_fallbacks"] for r in day_results))
    ar_fallbacks = int(sum(r["ar_fallback"] for r in day_results))
    per_fallbacks = int(sum(r["per_fallbacks"] for r in day_results))

    wa_metrics = common.compute_metrics(y_true, y_pred_wa)
    ar_metrics = common.compute_metrics(y_true, y_pred_ar)
    per_metrics = common.compute_metrics(y_true, y_pred_per)

    wa_total_time = aic_wa_time + wa_roll_wall
    ar_total_time = aic_ar_time + ar_roll_wall
    per_total_time = aic_per_time + per_roll_wall

    res_dir = common.resolve_path(results_dir)
    fig_dir = common.resolve_path(figures_dir)
    split_protocol = (
        "70% Train / 10% Validation / 20% Test "
        "(chronological day boundary; orders selected on 70% Train)"
    )

    _save_outputs(
        "wavelet_arima",
        test_df["datetime"],
        y_true,
        y_pred_wa,
        wa_metrics,
        {
            "split_protocol": split_protocol,
            "fit_time_sec": round(aic_wa_time, 3),
            "predict_time_sec": round(wa_roll_wall, 3),
            "total_time_sec": round(wa_total_time, 3),
            "cpu_time_sec": round(wa_cpu_time, 3),
            "n_train": n_train,
            "n_val": n_val,
            "n_val_days": n_val_days,
            "n_test": n_test,
            "n_test_days": n_test_days,
            "val_start": val_df["datetime"].iloc[0].isoformat(),
            "val_end": val_df["datetime"].iloc[-1].isoformat(),
            "test_start": test_df["datetime"].iloc[0].isoformat(),
            "test_end": test_df["datetime"].iloc[-1].isoformat(),
            "val_metrics": {**val_wa_metrics, "fallback_count": val_wa_fallbacks},
            "val_ablation_periodic": {**val_per_metrics, "fallback_count": val_per_fallbacks},
            "window_hours": WINDOW_HOURS,
            "wavelet": WAVELET_NAME,
            "level": DECOMP_LEVEL,
            "transform": "swt",
            "boundary": "symmetric reflection padding, causal",
            "orders": {k: list(v) for k, v in wavelet_orders.items()},
            "n_aic_train_windows": len(train_windows),
            "fallback_count": wa_fallbacks,
            "ablation_periodic_boundary": {
                **per_metrics,
                "boundary": "periodization (unpadded)",
                "orders": {k: list(v) for k, v in periodic_orders.items()},
                "fit_time_sec": round(aic_per_time, 3),
                "predict_time_sec": round(per_roll_wall, 3),
                "total_time_sec": round(per_total_time, 3),
                "fallback_count": per_fallbacks,
            },
        },
        res_dir,
    )

    _save_outputs(
        "arima",
        test_df["datetime"],
        y_true,
        y_pred_ar,
        ar_metrics,
        {
            "split_protocol": split_protocol,
            "fit_time_sec": round(aic_ar_time, 3),
            "predict_time_sec": round(ar_roll_wall, 3),
            "total_time_sec": round(ar_total_time, 3),
            "cpu_time_sec": round(ar_cpu_time, 3),
            "n_train": n_train,
            "n_val": n_val,
            "n_val_days": n_val_days,
            "n_test": n_test,
            "n_test_days": n_test_days,
            "val_start": val_df["datetime"].iloc[0].isoformat(),
            "val_end": val_df["datetime"].iloc[-1].isoformat(),
            "test_start": test_df["datetime"].iloc[0].isoformat(),
            "test_end": test_df["datetime"].iloc[-1].isoformat(),
            "val_metrics": {**val_ar_metrics, "fallback_count": val_ar_fallbacks},
            "window_hours": WINDOW_HOURS,
            "orders": {"series": list(plain_order)},
            "n_aic_train_windows": len(train_windows),
            "fallback_count": ar_fallbacks,
        },
        res_dir,
    )

    # 3. Figures (300 DPI PNG)
    dt_ex, win_ex = _select_illustrative_window(y_all, dt_all, n_train)
    fig_decomp = plot_wavelet_decomposition(dt_ex, win_ex, fig_dir)
    fig_week = plot_wavelet_forecast_week(
        test_df["datetime"], y_true, y_pred_wa, y_pred_ar, fig_dir
    )

    total_wall = time.perf_counter() - t_total_start
    print(
        f"[Val 10%] WA RMSE={val_wa_metrics['RMSE']:.2f}, MAE={val_wa_metrics['MAE']:.2f} | "
        f"Plain RMSE={val_ar_metrics['RMSE']:.2f}, MAE={val_ar_metrics['MAE']:.2f}",
        flush=True,
    )
    print(
        f"[Wavelet-ARIMA (reflect)] MAE={wa_metrics['MAE']:.2f}, RMSE={wa_metrics['RMSE']:.2f}, "
        f"nRMSE={wa_metrics['nRMSE_pct']:.2f}%, R2={wa_metrics['R2']:.4f}, "
        f"sMAPE={wa_metrics['sMAPE_pct']:.2f}% | wall={wa_total_time:.2f}s "
        f"(fallbacks={wa_fallbacks})",
        flush=True,
    )
    print(
        f"[Wavelet-ARIMA (periodic)] MAE={per_metrics['MAE']:.2f}, RMSE={per_metrics['RMSE']:.2f}, "
        f"nRMSE={per_metrics['nRMSE_pct']:.2f}%, R2={per_metrics['R2']:.4f}, "
        f"sMAPE={per_metrics['sMAPE_pct']:.2f}% | wall={per_total_time:.2f}s "
        f"(fallbacks={per_fallbacks})",
        flush=True,
    )
    print(
        f"[Plain ARIMA]              MAE={ar_metrics['MAE']:.2f}, RMSE={ar_metrics['RMSE']:.2f}, "
        f"nRMSE={ar_metrics['nRMSE_pct']:.2f}%, R2={ar_metrics['R2']:.4f}, "
        f"sMAPE={ar_metrics['sMAPE_pct']:.2f}% | wall={ar_total_time:.2f}s "
        f"(fallbacks={ar_fallbacks})",
        flush=True,
    )
    print(
        f"[Total Wall Time] {total_wall:.2f}s | Figures: {fig_decomp}, {fig_week}",
        flush=True,
    )

    return {
        "wavelet_arima": wa_metrics,
        "ablation_periodic_boundary": per_metrics,
        "arima": ar_metrics,
        "wavelet_orders": wavelet_orders,
        "periodic_orders": periodic_orders,
        "plain_order": plain_order,
        "total_wall_sec": total_wall,
        "wa_total_sec": wa_total_time,
        "ar_total_sec": ar_total_time,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run causal rolling Wavelet-ARIMA and plain ARIMA models."
    )
    parser.add_argument(
        "--data",
        default="data/processed/bursa_ccpp_hourly.csv",
        help="Path to processed hourly CSV (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory to write predictions CSV and metrics JSON.",
    )
    parser.add_argument(
        "--figures-dir",
        default="figures",
        help="Directory to write 300 DPI PNG figures.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Number of joblib parallel workers (-1 for all cores).",
    )
    parser.add_argument(
        "--n-aic-windows",
        type=int,
        default=8,
        help="Number of trailing training windows for AIC order selection.",
    )
    args = parser.parse_args()

    run_pipeline(
        data_path=args.data,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        n_jobs=args.n_jobs,
        n_aic_windows=args.n_aic_windows,
    )


if __name__ == "__main__":
    main()
