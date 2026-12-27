"""Day-ahead Ridge Regression and MLP ANN forecasting models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import common

RIDGE_ALPHAS = np.logspace(-3, 3, 13)
MLP_HIDDEN_GRID: tuple[tuple[int, ...], ...] = ((64,), (128, 64), (64, 32))
MLP_ALPHA_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2)
MLP_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "lag_24": "Lag 24 h (D-1 same hour)",
    "lag_48": "Lag 48 h (D-2 same hour)",
    "lag_72": "Lag 72 h (D-3 same hour)",
    "lag_168": "Lag 168 h (D-7 same hour)",
    "lag_336": "Lag 336 h (D-14 same hour)",
    "prev_day_mean": "D-1 Daily Mean Gen.",
    "prev_day_min": "D-1 Daily Min Gen.",
    "prev_day_max": "D-1 Daily Max Gen.",
    "prev_day_h23": "D-1 23:00 Gen.",
    "same_hour_7d_mean": "7-Day Mean (Same Hour)",
    "hour_sin": "Hour of Day (sin)",
    "hour_cos": "Hour of Day (cos)",
    "dow_0": "Day of Week: Mon",
    "dow_1": "Day of Week: Tue",
    "dow_2": "Day of Week: Wed",
    "dow_3": "Day of Week: Thu",
    "dow_4": "Day of Week: Fri",
    "dow_5": "Day of Week: Sat",
    "dow_6": "Day of Week: Sun",
    "is_weekend": "Weekend Flag",
    "month_sin": "Month of Year (sin)",
    "month_cos": "Month of Year (cos)",
    "is_holiday": "Turkish Public Holiday",
    "ptf": "Day-Ahead MCP (PTF)",
    "load_plan": "National Load Plan",
}


def _format_iso_series(dt_series: pd.Series) -> pd.Series:
    """Format timezone-aware timestamps consistently as ISO-8601 strings."""
    return dt_series.map(lambda ts: ts.isoformat())


def _prepare_splits(
    data_path: str | Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Load data, engineer causal features, and split chronologically 70/10/20."""
    raw_df = common.load_data(data_path)
    feat_df = common.build_features(raw_df)
    train_df, val_df, test_df = common.get_train_val_test_split(feat_df)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    feature_cols = common.get_feature_columns(feat_df)

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["generation_mwh"].to_numpy(dtype=float)
    X_val = val_df[feature_cols].to_numpy(dtype=float)
    y_val = val_df["generation_mwh"].to_numpy(dtype=float)
    X_train_val = train_val_df[feature_cols].to_numpy(dtype=float)
    y_train_val = train_val_df["generation_mwh"].to_numpy(dtype=float)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    y_test = test_df["generation_mwh"].to_numpy(dtype=float)
    return (
        train_df,
        val_df,
        train_val_df,
        test_df,
        feature_cols,
        X_train,
        y_train,
        X_val,
        y_val,
        X_train_val,
        y_train_val,
        X_test,
        y_test,
    )


def _save_predictions_csv(
    out_path: Path,
    dt_series: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    pred_df = pd.DataFrame(
        {
            "datetime": _format_iso_series(dt_series),
            "y_true": y_true,
            "y_pred": y_pred,
        }
    )
    pred_df.to_csv(out_path, index=False)


def _plot_ridge_coefficients(
    feature_cols: list[str],
    coefs: np.ndarray,
    best_alpha: float,
    out_path: Path,
) -> None:
    """Plot top-10 standardized Ridge coefficients as a horizontal bar chart."""
    order = np.argsort(np.abs(coefs))[::-1][:10]
    order_asc = order[::-1]

    names = [FEATURE_DISPLAY_NAMES.get(feature_cols[i], feature_cols[i]) for i in order_asc]
    vals = coefs[order_asc]
    pos_color = common.MODEL_COLORS["ridge"]
    neg_color = "#DC2626"
    colors = [pos_color if v >= 0 else neg_color for v in vals]

    fig, ax = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color=colors, height=0.64, edgecolor="none")
    ax.axvline(0.0, color="#374151", linewidth=1.0)

    max_abs = float(np.max(np.abs(vals))) if len(vals) else 1.0
    x_min = float(np.min(vals))
    x_max = float(np.max(vals))
    pad = max(max_abs * 0.22, 1.0)
    left_lim = min(0.0, x_min) - (pad if x_min < 0 else pad * 0.25)
    right_lim = max(0.0, x_max) + (pad if x_max > 0 else pad * 0.25)
    ax.set_xlim(left_lim, right_lim)

    offset = max_abs * 0.025
    for idx, val in enumerate(vals):
        ha = "left" if val >= 0 else "right"
        x_text = val + offset if val >= 0 else val - offset
        ax.text(
            x_text,
            idx,
            f"{val:+.1f}",
            va="center",
            ha=ha,
            fontsize=9,
            color="#111827",
            fontweight="normal",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("Standardized Coefficient (MWh per 1 SD)", fontsize=10)
    ax.set_title(
        f"Ridge Regression: Top-10 Standardized Feature Coefficients ($\\alpha = {best_alpha:g}$)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        mpatches.Patch(color=pos_color, label="Positive effect"),
        mpatches.Patch(color=neg_color, label="Negative effect"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92, fontsize=9)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_ridge(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    capacity_mw: float,
    data_label: str,
    results_dir: Path,
    figures_dir: Path,
) -> dict[str, object]:
    """Tune on 70%->10% chronological split, refit on Train+Val (80%), test on 20%."""
    val_records: list[dict[str, float]] = []

    t_val_start = time.perf_counter()
    for alpha in RIDGE_ALPHAS:
        pipe = Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=float(alpha)))]
        )
        pipe.fit(X_train, y_train)
        val_pred = np.clip(pipe.predict(X_val), 0.0, capacity_mw)
        val_records.append(
            {
                "alpha": float(alpha),
                "val_rmse": float(root_mean_squared_error(y_val, val_pred)),
                "val_mae": float(mean_absolute_error(y_val, val_pred)),
                "val_r2": float(r2_score(y_val, val_pred)),
            }
        )
    val_time_s = time.perf_counter() - t_val_start

    best_rec = min(val_records, key=lambda r: r["val_rmse"])
    best_alpha = float(best_rec["alpha"])

    t_fit_start = time.perf_counter()
    final_pipe = Pipeline(
        [("scaler", StandardScaler()), ("ridge", Ridge(alpha=best_alpha))]
    )
    final_pipe.fit(X_train_val, y_train_val)
    refit_time_s = time.perf_counter() - t_fit_start

    t_pred_start = time.perf_counter()
    y_pred = np.clip(final_pipe.predict(X_test), 0.0, capacity_mw)
    predict_time_s = time.perf_counter() - t_pred_start

    metrics = common.compute_metrics(y_test, y_pred, capacity_mw=capacity_mw)
    coefs = final_pipe.named_steps["ridge"].coef_

    _save_predictions_csv(
        results_dir / "ridge_predictions.csv", test_df["datetime"], y_test, y_pred
    )

    top_idx = np.argsort(np.abs(coefs))[::-1][:10]
    top_coefs = [
        {
            "feature": feature_cols[i],
            "label": FEATURE_DISPLAY_NAMES.get(feature_cols[i], feature_cols[i]),
            "standardized_coef": float(coefs[i]),
        }
        for i in top_idx
    ]

    payload: dict[str, object] = {
        "model": "ridge",
        "label": common.MODEL_LABELS["ridge"],
        "split_protocol": (
            "70% Train / 10% Validation / 20% Test "
            "(chronological day boundary; final refit on Train+Val)"
        ),
        "data_path": data_label,
        "capacity_mw": float(capacity_mw),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_train_val": int(len(train_val_df)),
        "n_test": int(len(test_df)),
        "n_features": int(len(feature_cols)),
        "val_start": val_df["datetime"].iloc[0].isoformat(),
        "val_end": val_df["datetime"].iloc[-1].isoformat(),
        "test_start": test_df["datetime"].iloc[0].isoformat(),
        "test_end": test_df["datetime"].iloc[-1].isoformat(),
        "best_alpha": best_alpha,
        "val_best_rmse": float(best_rec["val_rmse"]),
        "val_best_mae": float(best_rec["val_mae"]),
        "val_best_r2": float(best_rec["val_r2"]),
        "val_time_s": float(val_time_s),
        "fit_time_s": float(refit_time_s),
        "predict_time_s": float(predict_time_s),
        "clipped_range": [0.0, float(capacity_mw)],
        "top_10_coefficients": top_coefs,
        "val_results": val_records,
        **metrics,
    }
    (results_dir / "ridge_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    _plot_ridge_coefficients(
        feature_cols=feature_cols,
        coefs=coefs,
        best_alpha=best_alpha,
        out_path=figures_dir / "ridge_coefficients.png",
    )

    print(
        f"[ridge] best_alpha={best_alpha:g} | Val RMSE={best_rec['val_rmse']:.2f} | "
        f"Test MAE={metrics['MAE']:.2f} MWh | RMSE={metrics['RMSE']:.2f} MWh | "
        f"nRMSE={metrics['nRMSE_pct']:.2f}% | R2={metrics['R2']:.4f} | "
        f"sMAPE={metrics['sMAPE_pct']:.2f}% | fit={refit_time_s:.3f}s (val={val_time_s:.2f}s)"
    )
    return payload


def _plot_mlp_cv_and_loss(
    cv_matrix: np.ndarray,
    best_hls: tuple[int, ...],
    best_alpha: float,
    loss_curves: dict[int, list[float]],
    out_path: Path,
) -> None:
    """Plot MLP hyperparameter CV RMSE heatmap and 5-seed training loss convergence."""
    fig, (ax_hm, ax_loss) = plt.subplots(
        1, 2, figsize=(11.2, 4.6), constrained_layout=True
    )

    im = ax_hm.imshow(cv_matrix, cmap="Purples", aspect="auto")
    hls_labels = [str(h) for h in MLP_HIDDEN_GRID]
    alpha_labels = [f"{a:g}" for a in MLP_ALPHA_GRID]

    ax_hm.set_xticks(np.arange(len(alpha_labels)))
    ax_hm.set_xticklabels(alpha_labels, fontsize=9.5)
    ax_hm.set_yticks(np.arange(len(hls_labels)))
    ax_hm.set_yticklabels(hls_labels, fontsize=9.5)
    ax_hm.set_xlabel("L2 Regularization ($\\alpha$)", fontsize=10)
    ax_hm.set_ylabel("Hidden Layer Sizes", fontsize=10)
    ax_hm.set_title("10% Validation RMSE (MWh)", fontsize=11, fontweight="bold")

    vmax = float(np.max(cv_matrix))
    vmin = float(np.min(cv_matrix))
    mid = vmin + 0.55 * (vmax - vmin)
    best_r = MLP_HIDDEN_GRID.index(best_hls)
    best_c = MLP_ALPHA_GRID.index(best_alpha)

    for i in range(cv_matrix.shape[0]):
        for j in range(cv_matrix.shape[1]):
            val = cv_matrix[i, j]
            txt_color = "#FFFFFF" if val >= mid else "#111827"
            weight = "bold" if (i == best_r and j == best_c) else "normal"
            ax_hm.text(
                j,
                i,
                f"{val:.1f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.5,
                fontweight=weight,
            )

    rect = mpatches.Rectangle(
        (best_c - 0.5, best_r - 0.5),
        1.0,
        1.0,
        fill=False,
        edgecolor="#111827",
        linewidth=2.2,
    )
    ax_hm.add_patch(rect)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.set_label("Validation RMSE (MWh)", fontsize=9)

    mlp_color = common.MODEL_COLORS["mlp"]
    for idx, seed in enumerate(MLP_SEEDS):
        curve = loss_curves[seed]
        epochs = np.arange(1, len(curve) + 1)
        if seed == 42:
            ax_loss.plot(
                epochs,
                curve,
                color=mlp_color,
                linewidth=2.2,
                label=f"Seed 42 (final={curve[-1]:.4f})",
                zorder=4,
            )
        else:
            label = "Seeds 43–46" if idx == 1 else None
            ax_loss.plot(
                epochs,
                curve,
                color="#9CA3AF",
                linewidth=1.2,
                alpha=0.8,
                label=label,
                zorder=2,
            )

    ax_loss.set_xlabel("Training Epoch", fontsize=10)
    ax_loss.set_ylabel("Standardized MSE Loss", fontsize=10)
    ax_loss.set_title(
        f"MLP Convergence: {best_hls}, $\\alpha={best_alpha:g}$",
        fontsize=11,
        fontweight="bold",
    )
    ax_loss.grid(True, linestyle="--", alpha=0.35, color="#9CA3AF")
    ax_loss.spines["top"].set_visible(False)
    ax_loss.spines["right"].set_visible(False)
    ax_loss.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _select_representative_week(test_df: pd.DataFrame, y_true: np.ndarray) -> slice:
    """Pick a representative Monday-start 168-hour window in the test set."""
    n = len(test_df)
    if n <= 168:
        return slice(0, n)

    dt = test_df["datetime"]
    candidates: list[tuple[int, float]] = []
    for start in range(0, n - 168 + 1, 24):
        if int(dt.iloc[start].day_of_week) == 0 and int(dt.iloc[start].hour) == 0:
            seg = y_true[start : start + 168]
            std = float(np.std(seg))
            if std > 1e-3:
                candidates.append((start, std))

    if not candidates:
        return slice(0, 168)

    candidates.sort(key=lambda item: item[1])
    chosen_start = candidates[int(0.6 * (len(candidates) - 1))][0]
    return slice(chosen_start, chosen_start + 168)


def _plot_mlp_forecast_week(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    preds_by_seed: dict[int, np.ndarray],
    out_path: Path,
) -> None:
    """Plot a representative 7-day test forecast comparing Actual vs MLP (5-seed band)."""
    sl = _select_representative_week(test_df, y_true)
    dt_week = test_df["datetime"].iloc[sl]
    actual_week = y_true[sl]

    stacked = np.vstack([preds_by_seed[s][sl] for s in MLP_SEEDS])
    seed42_week = preds_by_seed[42][sl]
    band_min = np.min(stacked, axis=0)
    band_max = np.max(stacked, axis=0)

    fig, ax = plt.subplots(figsize=(10.5, 4.4), constrained_layout=True)
    ax.fill_between(
        dt_week,
        band_min,
        band_max,
        color=common.MODEL_COLORS["mlp"],
        alpha=0.18,
        label="MLP 5-seed range",
    )
    ax.plot(
        dt_week,
        actual_week,
        color=common.MODEL_COLORS["actual"],
        linewidth=2.0,
        label=common.MODEL_LABELS["actual"],
    )
    ax.plot(
        dt_week,
        seed42_week,
        color=common.MODEL_COLORS["mlp"],
        linewidth=1.8,
        linestyle="--",
        label=f"{common.MODEL_LABELS['mlp']} (seed 42)",
    )

    start_str = dt_week.iloc[0].strftime("%Y-%m-%d")
    end_str = dt_week.iloc[-1].strftime("%Y-%m-%d")
    ax.set_title(
        f"MLP ANN Day-Ahead Forecast vs. Actual ({start_str} to {end_str})",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax.set_ylabel("Generation (MWh)", fontsize=10)
    ax.set_xlabel("Date (Europe/Istanbul +03:00)", fontsize=10)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1, tz=dt_week.dt.tz))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d", tz=dt_week.dt.tz))
    ax.grid(True, linestyle="--", alpha=0.35, color="#9CA3AF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    y_lo = float(min(np.min(actual_week), np.min(band_min)))
    y_hi = float(max(np.max(actual_week), np.max(band_max)))
    span = max(y_hi - y_lo, 100.0)
    ax.set_ylim(max(0.0, y_lo - 0.06 * span), y_hi + 0.14 * span)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _eval_mlp_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hls: tuple[int, ...],
    alpha: float,
    capacity_mw: float,
) -> tuple[float, float, float]:
    """Fit on 70% Train and evaluate on 10% Validation (leak-free scalers)."""
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_tr_s = x_scaler.fit_transform(X_train)
    y_tr_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    X_val_s = x_scaler.transform(X_val)

    mlp = MLPRegressor(
        hidden_layer_sizes=hls,
        alpha=float(alpha),
        solver="adam",
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=False,
        random_state=42,
    )
    mlp.fit(X_tr_s, y_tr_s)
    y_val_s = mlp.predict(X_val_s)
    y_val_pred = np.clip(
        y_scaler.inverse_transform(y_val_s.reshape(-1, 1)).ravel(),
        0.0,
        capacity_mw,
    )
    return (
        float(root_mean_squared_error(y_val, y_val_pred)),
        float(mean_absolute_error(y_val, y_val_pred)),
        float(r2_score(y_val, y_val_pred)),
    )


def _fit_mlp_seed(
    seed: int,
    X_train_s: np.ndarray,
    y_train_s: np.ndarray,
    X_test_s: np.ndarray,
    y_test: np.ndarray,
    y_scaler_full: StandardScaler,
    best_hls: tuple[int, ...],
    best_alpha: float,
    capacity_mw: float,
) -> tuple[int, np.ndarray, list[float], dict[str, object]]:
    """Train and evaluate one MLP random seed on standardized train/test arrays."""
    t_fit = time.perf_counter()
    model = MLPRegressor(
        hidden_layer_sizes=best_hls,
        alpha=best_alpha,
        solver="adam",
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(X_train_s, y_train_s)
    fit_time = time.perf_counter() - t_fit

    t_pred = time.perf_counter()
    y_pred_s = model.predict(X_test_s)
    y_pred = np.clip(
        y_scaler_full.inverse_transform(y_pred_s.reshape(-1, 1)).ravel(),
        0.0,
        capacity_mw,
    )
    pred_time = time.perf_counter() - t_pred

    m = common.compute_metrics(y_test, y_pred, capacity_mw=capacity_mw)
    loss_curve = [float(v) for v in model.loss_curve_]
    entry: dict[str, object] = {
        "seed": int(seed),
        "n_iter": int(model.n_iter_),
        "final_loss": float(model.loss_curve_[-1]),
        "fit_time_s": float(fit_time),
        "predict_time_s": float(pred_time),
        **m,
    }
    return seed, y_pred, loss_curve, entry


def run_mlp(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    capacity_mw: float,
    data_label: str,
    results_dir: Path,
    figures_dir: Path,
) -> dict[str, object]:
    """Tune on 70%->10% chronological split, refit 5 seeds on Train+Val (80%), test on 20%."""
    grid_tasks = [
        (i, j, hls, float(alpha))
        for i, hls in enumerate(MLP_HIDDEN_GRID)
        for j, alpha in enumerate(MLP_ALPHA_GRID)
    ]

    t_val_start = time.perf_counter()
    grid_results = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(_eval_mlp_val)(
            X_train, y_train, X_val, y_val, hls, alpha, capacity_mw
        )
        for _, _, hls, alpha in grid_tasks
    )
    val_time_s = time.perf_counter() - t_val_start

    val_records: list[dict[str, object]] = []
    val_matrix = np.zeros((len(MLP_HIDDEN_GRID), len(MLP_ALPHA_GRID)), dtype=float)
    for (i, j, hls, alpha), (val_rmse, val_mae, val_r2) in zip(grid_tasks, grid_results):
        val_matrix[i, j] = val_rmse
        val_records.append(
            {
                "hidden_layer_sizes": list(hls),
                "alpha": float(alpha),
                "val_rmse": val_rmse,
                "val_mae": val_mae,
                "val_r2": val_r2,
            }
        )

    best_rec = min(val_records, key=lambda r: float(r["val_rmse"]))
    best_hls = tuple(int(x) for x in best_rec["hidden_layer_sizes"])  # type: ignore[union-attr]
    best_alpha = float(best_rec["alpha"])

    # Fit scalers strictly on Train+Val (80%) for final 5-seed refit & Test evaluation
    x_scaler_full = StandardScaler()
    y_scaler_full = StandardScaler()
    X_tv_s = x_scaler_full.fit_transform(X_train_val)
    y_tv_s = y_scaler_full.fit_transform(y_train_val.reshape(-1, 1)).ravel()
    X_test_s = x_scaler_full.transform(X_test)

    seed_outputs = joblib.Parallel(n_jobs=min(len(MLP_SEEDS), 5))(
        joblib.delayed(_fit_mlp_seed)(
            seed,
            X_tv_s,
            y_tv_s,
            X_test_s,
            y_test,
            y_scaler_full,
            best_hls,
            best_alpha,
            capacity_mw,
        )
        for seed in MLP_SEEDS
    )

    per_seed_metrics: list[dict[str, object]] = []
    loss_curves: dict[int, list[float]] = {}
    preds_by_seed: dict[int, np.ndarray] = {}
    for seed, y_pred, loss_curve, entry in seed_outputs:
        per_seed_metrics.append(entry)
        loss_curves[seed] = loss_curve
        preds_by_seed[seed] = y_pred

    seed42_entry = next(r for r in per_seed_metrics if r["seed"] == 42)
    _save_predictions_csv(
        results_dir / "mlp_predictions.csv",
        test_df["datetime"],
        y_test,
        preds_by_seed[42],
    )

    metric_keys = ("MAE", "RMSE", "nRMSE_pct", "R2", "sMAPE_pct", "fit_time_s")
    multi_seed_mean = {
        k: float(np.mean([float(r[k]) for r in per_seed_metrics])) for k in metric_keys
    }
    multi_seed_std = {
        k: float(np.std([float(r[k]) for r in per_seed_metrics], ddof=1))
        for k in metric_keys
    }

    payload: dict[str, object] = {
        "model": "mlp",
        "label": common.MODEL_LABELS["mlp"],
        "split_protocol": (
            "70% Train / 10% Validation / 20% Test "
            "(chronological day boundary; final 5-seed refit on Train+Val)"
        ),
        "data_path": data_label,
        "capacity_mw": float(capacity_mw),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_train_val": int(len(train_val_df)),
        "n_test": int(len(test_df)),
        "n_features": int(len(feature_cols)),
        "val_start": val_df["datetime"].iloc[0].isoformat(),
        "val_end": val_df["datetime"].iloc[-1].isoformat(),
        "test_start": test_df["datetime"].iloc[0].isoformat(),
        "test_end": test_df["datetime"].iloc[-1].isoformat(),
        "best_params": {
            "hidden_layer_sizes": list(best_hls),
            "alpha": best_alpha,
            "solver": "adam",
            "learning_rate_init": 1e-3,
            "max_iter": 500,
            "early_stopping": False,
        },
        "val_best_rmse": float(best_rec["val_rmse"]),
        "val_best_mae": float(best_rec["val_mae"]),
        "val_best_r2": float(best_rec["val_r2"]),
        "val_time_s": float(val_time_s),
        "predictions_seed": 42,
        "seeds": list(MLP_SEEDS),
        "clipped_range": [0.0, float(capacity_mw)],
        # Top-level metrics correspond to predictions_seed (42) for exact CSV consistency
        "MAE": seed42_entry["MAE"],
        "RMSE": seed42_entry["RMSE"],
        "nRMSE_pct": seed42_entry["nRMSE_pct"],
        "R2": seed42_entry["R2"],
        "sMAPE_pct": seed42_entry["sMAPE_pct"],
        "fit_time_s": seed42_entry["fit_time_s"],
        "predict_time_s": seed42_entry["predict_time_s"],
        "multi_seed_mean": multi_seed_mean,
        "multi_seed_std": multi_seed_std,
        "per_seed_metrics": per_seed_metrics,
        "val_results": val_records,
    }
    (results_dir / "mlp_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    _plot_mlp_cv_and_loss(
        cv_matrix=val_matrix,
        best_hls=best_hls,
        best_alpha=best_alpha,
        loss_curves=loss_curves,
        out_path=figures_dir / "mlp_cv_and_loss.png",
    )
    _plot_mlp_forecast_week(
        test_df=test_df,
        y_true=y_test,
        preds_by_seed=preds_by_seed,
        out_path=figures_dir / "mlp_forecast_week.png",
    )

    print(
        f"[mlp] best={best_hls}, alpha={best_alpha:g} | Val RMSE={best_rec['val_rmse']:.2f} | "
        f"seed42 RMSE={seed42_entry['RMSE']:.2f} | "
        f"5-seed MAE={multi_seed_mean['MAE']:.2f}±{multi_seed_std['MAE']:.2f} | "
        f"RMSE={multi_seed_mean['RMSE']:.2f}±{multi_seed_std['RMSE']:.2f} | "
        f"R2={multi_seed_mean['R2']:.4f}±{multi_seed_std['R2']:.4f} | "
        f"fit={seed42_entry['fit_time_s']:.2f}s (val={val_time_s:.1f}s)"
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Ridge and MLP models.")
    parser.add_argument(
        "--data",
        default="data/processed/bursa_ccpp_hourly.csv",
        help="Path to processed hourly CSV (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Output directory for predictions and metrics.",
    )
    parser.add_argument(
        "--figures-dir",
        default="figures",
        help="Output directory for figures.",
    )
    parser.add_argument(
        "--models",
        choices=("ridge", "mlp", "all"),
        default="all",
        help="Which model(s) to run.",
    )
    parser.add_argument(
        "--capacity",
        type=float,
        default=None,
        help="Override CAPACITY_MW (defaults to common.CAPACITY_MW).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cap = float(args.capacity) if args.capacity is not None else float(common.CAPACITY_MW)
    results_dir = common.resolve_path(args.results_dir)
    figures_dir = common.resolve_path(args.figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    (
        train_df,
        val_df,
        train_val_df,
        test_df,
        feature_cols,
        X_train,
        y_train,
        X_val,
        y_val,
        X_train_val,
        y_train_val,
        X_test,
        y_test,
    ) = _prepare_splits(args.data)

    if args.models in ("ridge", "all"):
        run_ridge(
            train_df=train_df,
            val_df=val_df,
            train_val_df=train_val_df,
            test_df=test_df,
            feature_cols=feature_cols,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_train_val=X_train_val,
            y_train_val=y_train_val,
            X_test=X_test,
            y_test=y_test,
            capacity_mw=cap,
            data_label=str(args.data),
            results_dir=results_dir,
            figures_dir=figures_dir,
        )

    if args.models in ("mlp", "all"):
        run_mlp(
            train_df=train_df,
            val_df=val_df,
            train_val_df=train_val_df,
            test_df=test_df,
            feature_cols=feature_cols,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_train_val=X_train_val,
            y_train_val=y_train_val,
            X_test=X_test,
            y_test=y_test,
            capacity_mw=cap,
            data_label=str(args.data),
            results_dir=results_dir,
            figures_dir=figures_dir,
        )


if __name__ == "__main__":
    main()
