"""Exploratory data analysis and 300 DPI figure generation for Bursa NGCCPP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import CAPACITY_MW, MODEL_COLORS, get_train_val_test_split, load_data

FIG_DIR = ROOT / "figures"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 300,
    }
)


def plot_timeseries_overview(
    df: pd.DataFrame, val_dt: pd.Timestamp, test_dt: pd.Timestamp
) -> Path:
    """Plot 3-year hourly generation with 7-day rolling mean and 70/10/20 split."""
    fig, ax = plt.subplots(figsize=(11, 4.35), constrained_layout=True)

    dt = df["datetime"]
    y = df["generation_mwh"]
    roll_7d = y.rolling(168, min_periods=24).mean()
    end_dt = dt.iloc[-1]

    ax.axvspan(val_dt, test_dt, color="#F59E0B", alpha=0.10, zorder=0, label="Val (10%)")
    ax.axvspan(test_dt, end_dt, color="#059669", alpha=0.10, zorder=0, label="Test (20%)")

    ax.plot(
        dt,
        y,
        color="#93C5FD",
        linewidth=0.45,
        alpha=0.75,
        label="Hourly Generation",
    )
    ax.plot(
        dt,
        roll_7d,
        color=MODEL_COLORS["ridge"],
        linewidth=1.6,
        label="7-Day Rolling Mean",
    )
    ax.axhline(
        CAPACITY_MW,
        color="#DC2626",
        linestyle=":",
        linewidth=1.2,
        label=f"Nominal Capacity ({CAPACITY_MW:.0f} MW)",
    )
    ax.axvline(
        val_dt,
        color="#D97706",
        linestyle="--",
        linewidth=1.5,
        label=f"Val Start ({val_dt.strftime('%Y-%m-%d')})",
    )
    ax.axvline(
        test_dt,
        color="#111827",
        linestyle="--",
        linewidth=1.5,
        label=f"Test Start ({test_dt.strftime('%Y-%m-%d')})",
    )

    ax.set_title("Bursa NGCCPP Hourly Generation Overview (2023–2025): 70% Train / 10% Val / 20% Test")
    ax.set_xlabel("Date")
    ax.set_ylabel("Generation (MWh)")
    ax.set_ylim(-30, CAPACITY_MW * 1.18)
    ax.set_xlim(dt.iloc[0], end_dt)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=4, fontsize=8.0, frameon=True, framealpha=0.92)

    out_path = FIG_DIR / "eda_timeseries_overview.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_hour_weekday_heatmap(df: pd.DataFrame) -> Path:
    """Plot average hourly generation across hour-of-day and day-of-week."""
    work = df.copy()
    work["hour"] = work["datetime"].dt.hour
    work["dow"] = work["datetime"].dt.day_of_week
    pivot = work.pivot_table(
        index="dow", columns="hour", values="generation_mwh", aggfunc="mean"
    )
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig, ax = plt.subplots(figsize=(10.5, 4.2), constrained_layout=True)
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlGnBu")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Mean Generation (MWh)")

    ax.set_xticks(np.arange(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.set_yticks(np.arange(7))
    ax.set_yticklabels(day_names)
    ax.set_xlabel("Hour of Day (UTC+3)")
    ax.set_ylabel("Day of Week")
    ax.set_title("Bursa NGCCPP Mean Generation Profile by Hour and Weekday")

    out_path = FIG_DIR / "eda_hour_weekday_heatmap.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_distribution(df: pd.DataFrame) -> Path:
    """Plot generation histogram (highlighting zero-output share) and monthly regime."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    y = df["generation_mwh"]
    zero_share = 100.0 * float((y == 0.0).mean())
    nonzero_mean = float(y[y > 0].mean()) if (y > 0).any() else 0.0

    ax1.hist(
        y,
        bins=36,
        color=MODEL_COLORS["ridge"],
        edgecolor="white",
        alpha=0.88,
    )
    ax1.axvline(
        float(y.mean()),
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Overall Mean: {y.mean():.1f} MWh",
    )
    ax1.axvline(
        nonzero_mean,
        color=MODEL_COLORS["wavelet_arima"],
        linestyle="-.",
        linewidth=1.4,
        label=f"Active Mean (>0): {nonzero_mean:.1f} MWh",
    )
    ax1.set_title(f"Hourly Generation Distribution (Zero-Output Share: {zero_share:.1f}%)")
    ax1.set_xlabel("Generation (MWh)")
    ax1.set_ylabel("Hour Count")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    work = df.copy()
    work["month"] = work["datetime"].dt.month
    monthly_mean = work.groupby("month")["generation_mwh"].mean()
    monthly_zero = work.groupby("month")["generation_mwh"].apply(
        lambda s: 100.0 * float((s == 0.0).mean())
    )
    months = np.arange(1, 13)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    bars = ax2.bar(
        months,
        monthly_mean.reindex(months).to_numpy(),
        color=MODEL_COLORS["mlp"],
        alpha=0.82,
        label="Mean Generation (MWh)",
    )
    ax2.set_xticks(months)
    ax2.set_xticklabels(month_labels)
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Mean Generation (MWh)", color=MODEL_COLORS["mlp"])
    ax2.tick_params(axis="y", labelcolor=MODEL_COLORS["mlp"])
    ax2.set_title("Monthly Mean Generation & Zero-Output Share")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    line = ax2_r.plot(
        months,
        monthly_zero.reindex(months).to_numpy(),
        color=MODEL_COLORS["arima"],
        marker="o",
        linewidth=1.8,
        label="Zero-Output Share (%)",
    )
    ax2_r.set_ylabel("Zero-Output Share (%)", color=MODEL_COLORS["arima"])
    ax2_r.tick_params(axis="y", labelcolor=MODEL_COLORS["arima"])
    ax2_r.set_ylim(0, max(35.0, float(monthly_zero.max()) * 1.25))

    handles = [bars] + line
    labels = [h.get_label() for h in handles]
    ax2.legend(handles, labels, loc="upper left", frameon=True, framealpha=0.9)

    out_path = FIG_DIR / "eda_distribution.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA and save 300 DPI figures.")
    parser.add_argument(
        "--data",
        default="data/processed/bursa_ccpp_hourly.csv",
        help="Path to processed hourly CSV (relative to repo root or absolute).",
    )
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data)
    train_df, val_df, test_df = get_train_val_test_split(df)
    val_dt = val_df["datetime"].iloc[0]
    test_dt = test_df["datetime"].iloc[0]

    p1 = plot_timeseries_overview(df, val_dt, test_dt)
    p2 = plot_hour_weekday_heatmap(df)
    p3 = plot_distribution(df)

    zero_pct = 100.0 * float((df["generation_mwh"] == 0.0).mean())
    print(f"Loaded {len(df)} hours ({df['datetime'].iloc[0]} -> {df['datetime'].iloc[-1]})")
    print(
        f"Train hours: {len(train_df)}, Val hours: {len(val_df)} (start {val_dt}), "
        f"Test hours: {len(test_df)} (start {test_dt})"
    )
    print(f"Imputed hours: {int(df['is_imputed'].sum())}, Zero-output share: {zero_pct:.2f}%")
    print(f"Saved figures: {p1.name}, {p2.name}, {p3.name}")


if __name__ == "__main__":
    main()
