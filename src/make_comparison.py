"""Aggregate test-set metrics and generate comparison tables and figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402

MODEL_ORDER: list[str] = [
    "naive_s24",
    "naive_s168",
    "ridge",
    "mlp",
    "arima",
    "wavelet_arima",
]

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


def _extract_float(payload: dict, keys: tuple[str, ...]) -> float | None:
    """Return the first matching numeric field from payload or nested sub-dicts."""
    for key in keys:
        if key in payload and payload[key] is not None:
            try:
                return float(payload[key])
            except (TypeError, ValueError):
                pass
    for sub_key in ("metrics", "test_metrics", "mean", "summary"):
        sub = payload.get(sub_key)
        if isinstance(sub, dict):
            val = _extract_float(sub, keys)
            if val is not None:
                return val
    return None


def load_model_outputs() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load metrics JSONs and test-set prediction CSVs for all assigned models."""
    rows: list[dict] = []
    preds: dict[str, pd.DataFrame] = {}

    for key in MODEL_ORDER:
        metrics_path = RESULTS_DIR / f"{key}_metrics.json"
        preds_path = RESULTS_DIR / f"{key}_predictions.csv"
        if not metrics_path.exists() or not preds_path.exists():
            raise FileNotFoundError(
                f"Missing output for model '{key}': {metrics_path} / {preds_path}"
            )

        with metrics_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)

        pred_df = pd.read_csv(preds_path)
        pred_df["datetime"] = pd.to_datetime(pred_df["datetime"])
        pred_df = pred_df.sort_values("datetime").reset_index(drop=True)
        preds[key] = pred_df

        # Recompute canonical metrics directly from saved predictions for consistency
        recomputed = common.compute_metrics(pred_df["y_true"], pred_df["y_pred"])
        mean_block = (
            meta.get("multi_seed_mean")
            if isinstance(meta.get("multi_seed_mean"), dict)
            else meta
        )
        std_block = (
            meta.get("multi_seed_std")
            if isinstance(meta.get("multi_seed_std"), dict)
            else (meta.get("std") if isinstance(meta.get("std"), dict) else {})
        )

        fit_time = _extract_float(
            mean_block,
            ("fit_time_s", "fit_time_sec", "fit_time", "runtime_s", "elapsed_s"),
        )
        if fit_time is None:
            fit_time = _extract_float(
                meta,
                ("fit_time_s", "fit_time_sec", "fit_time", "runtime_s", "elapsed_s"),
            )

        rows.append(
            {
                "model": key,
                "label": common.MODEL_LABELS.get(key, key),
                "MAE": _extract_float(mean_block, ("MAE", "mae")) or recomputed["MAE"],
                "RMSE": _extract_float(mean_block, ("RMSE", "rmse")) or recomputed["RMSE"],
                "nRMSE_pct": (
                    _extract_float(mean_block, ("nRMSE_pct", "nrmse_pct", "nRMSE"))
                    or recomputed["nRMSE_pct"]
                ),
                "R2": (
                    val
                    if (val := _extract_float(mean_block, ("R2", "r2"))) is not None
                    else recomputed["R2"]
                ),
                "sMAPE_pct": (
                    _extract_float(mean_block, ("sMAPE_pct", "smape_pct", "sMAPE"))
                    or recomputed["sMAPE_pct"]
                ),
                "fit_time_s": fit_time if fit_time is not None else np.nan,
                "MAE_std": _extract_float(std_block, ("MAE", "mae"))
                or _extract_float(meta, ("MAE_std", "mae_std")),
                "RMSE_std": _extract_float(std_block, ("RMSE", "rmse"))
                or _extract_float(meta, ("RMSE_std", "rmse_std")),
                "nRMSE_pct_std": _extract_float(std_block, ("nRMSE_pct", "nrmse_pct"))
                or _extract_float(meta, ("nRMSE_pct_std",)),
                "R2_std": _extract_float(std_block, ("R2", "r2"))
                or _extract_float(meta, ("R2_std", "r2_std")),
                "sMAPE_std": _extract_float(std_block, ("sMAPE_pct", "sMAPE"))
                or _extract_float(meta, ("sMAPE_pct_std", "sMAPE_std", "smape_std")),
            }
        )

    summary_df = pd.DataFrame(rows)
    return summary_df, preds


def save_tables(summary_df: pd.DataFrame) -> None:
    """Save comparison tables as CSV and publication-grade LaTeX booktabs."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "comparison_table.csv"
    summary_df.to_csv(csv_path, index=False, float_format="%.4f")

    best_mae = summary_df["MAE"].idxmin()
    best_rmse = summary_df["RMSE"].idxmin()
    best_nrmse = summary_df["nRMSE_pct"].idxmin()
    best_r2 = summary_df["R2"].idxmax()
    best_smape = summary_df["sMAPE_pct"].idxmin()

    def _fmt(val: float, std_val: float | None, is_best: bool, decimals: int = 2) -> str:
        if std_val is not None and pd.notna(std_val) and std_val > 0:
            s = f"{val:.{decimals}f} $\\pm$ {std_val:.{decimals}f}"
        else:
            s = f"{val:.{decimals}f}"
        return f"\\textbf{{{s}}}" if is_best else s

    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "  \\toprule",
        "  \\textbf{Model} & \\textbf{MAE (MWh)} & \\textbf{RMSE (MWh)} & "
        "\\textbf{nRMSE (\\%)} & \\textbf{$R^2$} & \\textbf{sMAPE (\\%)} & "
        "\\textbf{Fit Time (s)} \\\\",
        "  \\midrule",
    ]
    for idx, row in summary_df.iterrows():
        ft = f"{row['fit_time_s']:.2f}" if pd.notna(row["fit_time_s"]) else "--"
        label = str(row["label"]).replace("_", "\\_")
        if row["model"] == "mlp":
            label = f"{label} (5-seed)"
        elif row["model"] == "arima":
            label = "Plain ARIMA (ablation)"
        lines.append(
            f"  {label} & "
            f"{_fmt(row['MAE'], row.get('MAE_std'), idx == best_mae)} & "
            f"{_fmt(row['RMSE'], row.get('RMSE_std'), idx == best_rmse)} & "
            f"{_fmt(row['nRMSE_pct'], row.get('nRMSE_pct_std'), idx == best_nrmse)} & "
            f"{_fmt(row['R2'], row.get('R2_std'), idx == best_r2, decimals=3)} & "
            f"{_fmt(row['sMAPE_pct'], row.get('sMAPE_std'), idx == best_smape)} & "
            f"{ft} \\\\"
        )
    lines.extend(["  \\bottomrule", "\\end{tabular}"])

    tex_path = RESULTS_DIR / "comparison_table.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_metrics_comparison(summary_df: pd.DataFrame) -> None:
    """Create 300 DPI multi-panel bar chart of test-set accuracy metrics."""
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6), constrained_layout=True)
    specs = [
        ("MAE", "MAE (MWh)", "MAE_std", True),
        ("RMSE", "RMSE (MWh)", "RMSE_std", True),
        ("R2", "R$^2$ Score", "R2_std", False),
        ("sMAPE_pct", "sMAPE (%)", "sMAPE_std", True),
    ]
    labels = summary_df["label"].tolist()
    colors = [common.MODEL_COLORS[m] for m in summary_df["model"]]
    y_pos = np.arange(len(labels))

    for ax, (col, title, std_col, lower_better) in zip(axes, specs):
        vals = summary_df[col].to_numpy(dtype=float)
        errs = (
            summary_df[std_col].fillna(0.0).to_numpy(dtype=float)
            if std_col in summary_df.columns
            else np.zeros_like(vals)
        )
        has_err = errs if np.any(errs > 0) else None
        bars = ax.barh(
            y_pos,
            vals,
            xerr=has_err,
            color=colors,
            edgecolor="#1F2937",
            linewidth=0.6,
            capsize=3,
            height=0.62,
        )
        ax.set_yticks(y_pos)
        if ax is axes[0]:
            ax.set_yticklabels(labels, fontsize=9)
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

        # Value annotations cleanly outside bar end
        span = max(float(np.nanmax(vals) - min(0.0, float(np.nanmin(vals)))), 1e-6)
        pad = 0.025 * span
        x_min = min(0.0, float(np.nanmin(vals))) - 0.08 * span
        x_max = float(np.nanmax(vals + errs)) + 0.24 * span
        ax.set_xlim(x_min, x_max)

        best_idx = int(np.argmin(vals) if lower_better else np.argmax(vals))
        for i, (bar, v, e) in enumerate(zip(bars, vals, errs)):
            txt = f"{v:.3f}" if col == "R2" else f"{v:.1f}"
            offset = v + e + pad if v >= 0 else v - e - pad
            ha = "left" if v >= 0 else "right"
            ax.text(
                offset,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha=ha,
                fontsize=8.5,
                fontweight="bold" if i == best_idx else "normal",
                color="#111827",
            )

    fig.suptitle(
        "Test-Set Performance Across Forecasting Models (Bursa NGCCPP)",
        fontsize=12,
        fontweight="bold",
    )
    out_path = FIGURES_DIR / "comparison_metrics.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _select_representative_week(base_df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Select a 7-day test window with active generation and diurnal variation."""
    df = base_df.copy()
    df["date"] = df["datetime"].dt.normalize()
    daily = df.groupby("date")["y_true"].agg(["count", "mean", "std"]).reset_index()
    full_days = daily[daily["count"] == 24].reset_index(drop=True)
    if len(full_days) < 7:
        return df["datetime"].min(), df["datetime"].max()

    best_score = -1.0
    best_start_idx = 0
    for i in range(0, len(full_days) - 6):
        window = full_days.iloc[i : i + 7]
        # Favor weeks with substantial output and healthy intraday variability
        mean_gen = float(window["mean"].mean())
        mean_std = float(window["std"].mean())
        if mean_gen < 0.1 * common.CAPACITY_MW:
            continue
        score = mean_std + 0.2 * mean_gen
        if score > best_score:
            best_score = score
            best_start_idx = i

    start_day = full_days.loc[best_start_idx, "date"]
    end_ts = start_day + pd.Timedelta(days=7) - pd.Timedelta(hours=1)
    return start_day, end_ts


def plot_forecast_week(preds: dict[str, pd.DataFrame]) -> None:
    """Plot 7-day test-set forecast overlay across actual and all models."""
    ref_df = preds["wavelet_arima"]
    start_ts, end_ts = _select_representative_week(ref_df)

    fig, ax = plt.subplots(figsize=(13.0, 4.8), constrained_layout=True)

    actual_slice = ref_df[(ref_df["datetime"] >= start_ts) & (ref_df["datetime"] <= end_ts)]
    ax.plot(
        actual_slice["datetime"],
        actual_slice["y_true"],
        color=common.MODEL_COLORS["actual"],
        linewidth=2.3,
        label=common.MODEL_LABELS["actual"],
        zorder=10,
    )

    styles = {
        "naive_s24": (":", 1.3, 0.85),
        "naive_s168": ("--", 1.3, 0.85),
        "ridge": ("-", 1.7, 0.92),
        "mlp": ("-", 1.7, 0.92),
        "arima": ("-.", 1.5, 0.88),
        "wavelet_arima": ("-", 1.9, 0.95),
    }

    for key in MODEL_ORDER:
        df_m = preds[key]
        sl = df_m[(df_m["datetime"] >= start_ts) & (df_m["datetime"] <= end_ts)]
        ls, lw, alpha = styles[key]
        ax.plot(
            sl["datetime"],
            sl["y_pred"],
            color=common.MODEL_COLORS[key],
            linestyle=ls,
            linewidth=lw,
            alpha=alpha,
            label=common.MODEL_LABELS[key],
        )

    ax.set_title(
        f"Day-Ahead Forecast vs. Actual Generation ({start_ts:%Y-%m-%d} to {end_ts:%Y-%m-%d})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylabel("Generation (MWh)", fontsize=10.5)
    ax.set_xlabel("Date (Europe/Istanbul)", fontsize=10.5)
    ax.set_ylim(bottom=0.0, top=max(common.CAPACITY_MW * 1.05, float(actual_slice["y_true"].max()) * 1.12))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n(%a)"))
    ax.grid(True, linestyle="--", alpha=0.35)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        frameon=True,
        fontsize=9,
    )

    out_path = FIGURES_DIR / "comparison_forecast_week.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_error_by_hour_and_regime(preds: dict[str, pd.DataFrame]) -> None:
    """Plot hourly MAE profile (0..23) and operating-regime MAE comparison."""
    fig, (ax_hr, ax_reg) = plt.subplots(
        1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True
    )

    cap = common.CAPACITY_MW
    regime_names = [
        "Off / Low\n(<10% Cap)",
        "Mid Load\n(10-60% Cap)",
        "High / Base\n(>60% Cap)",
    ]

    hours = np.arange(24)
    regime_records: dict[str, list[float]] = {k: [] for k in MODEL_ORDER}

    for key in MODEL_ORDER:
        df_m = preds[key].copy()
        df_m["abs_err"] = np.abs(df_m["y_true"] - df_m["y_pred"])
        df_m["hour"] = df_m["datetime"].dt.hour
        hourly_mae = df_m.groupby("hour")["abs_err"].mean().reindex(hours)

        ls = ":" if key.startswith("naive") else ("-." if key == "arima" else "-")
        lw = 1.5 if key.startswith("naive") else 2.0
        ax_hr.plot(
            hours,
            hourly_mae.values,
            marker="o",
            markersize=3.5,
            linestyle=ls,
            linewidth=lw,
            color=common.MODEL_COLORS[key],
            label=common.MODEL_LABELS[key],
        )

        low_mask = df_m["y_true"] < 0.10 * cap
        mid_mask = (df_m["y_true"] >= 0.10 * cap) & (df_m["y_true"] <= 0.60 * cap)
        high_mask = df_m["y_true"] > 0.60 * cap
        for mask in (low_mask, mid_mask, high_mask):
            regime_records[key].append(
                float(df_m.loc[mask, "abs_err"].mean()) if mask.any() else 0.0
            )

    ax_hr.set_title("MAE by Hour of Day", fontsize=11, fontweight="bold")
    ax_hr.set_xlabel("Hour of Day (UTC+03:00)", fontsize=10)
    ax_hr.set_ylabel("Mean Absolute Error (MWh)", fontsize=10)
    ax_hr.set_xticks(range(0, 24, 2))
    ax_hr.set_xlim(-0.5, 23.5)
    ax_hr.grid(True, linestyle="--", alpha=0.35)

    x = np.arange(len(regime_names))
    n_models = len(MODEL_ORDER)
    width = 0.82 / n_models
    for i, key in enumerate(MODEL_ORDER):
        offset = (i - (n_models - 1) / 2.0) * width
        ax_reg.bar(
            x + offset,
            regime_records[key],
            width=width,
            color=common.MODEL_COLORS[key],
            edgecolor="#1F2937",
            linewidth=0.4,
            label=common.MODEL_LABELS[key],
        )

    ax_reg.set_title("MAE by Operating Regime", fontsize=11, fontweight="bold")
    ax_reg.set_xticks(x)
    ax_reg.set_xticklabels(regime_names, fontsize=9)
    ax_reg.set_ylabel("Mean Absolute Error (MWh)", fontsize=10)
    ax_reg.grid(axis="y", linestyle="--", alpha=0.35)
    ax_reg.set_axisbelow(True)

    handles, labels = ax_hr.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=6,
        frameon=True,
        fontsize=8.5,
    )
    fig.suptitle(
        "Temporal and Regime-Wise Error Breakdown (Test Set)",
        fontsize=12,
        fontweight="bold",
    )
    out_path = FIGURES_DIR / "comparison_error_by_hour.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    """Run full comparison table and figure generation pipeline."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary_df, preds = load_model_outputs()
    save_tables(summary_df)
    plot_metrics_comparison(summary_df)
    plot_forecast_week(preds)
    plot_error_by_hour_and_regime(preds)
    print(summary_df[["model", "MAE", "RMSE", "nRMSE_pct", "R2", "sMAPE_pct", "fit_time_s"]].to_string(index=False))


if __name__ == "__main__":
    main()
