"""Seasonal naive day-ahead baseline models (s24 and s168)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import common


BASELINE_SPECS: tuple[tuple[str, int], ...] = (
    ("naive_s24", 24),
    ("naive_s168", 168),
)


def _format_iso_series(dt_series: pd.Series) -> pd.Series:
    """Format timezone-aware timestamps consistently as ISO-8601 strings."""
    return dt_series.map(lambda ts: ts.isoformat())


def evaluate_seasonal_naive(
    df: pd.DataFrame,
    model_key: str,
    lag_hours: int,
    capacity_mw: float,
    data_label: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate a seasonal naive lag baseline on the chronological test split."""
    train_df, test_df = common.get_split(df)
    split_day = test_df["datetime"].dt.normalize().iloc[0]

    t0 = time.perf_counter()
    lagged = df["generation_mwh"].shift(lag_hours)
    fit_time_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    test_mask = df["datetime"].dt.normalize() >= split_day
    y_pred = lagged.loc[test_mask].to_numpy(dtype=float)
    predict_time_s = time.perf_counter() - t1

    if np.isnan(y_pred).any():
        raise ValueError(f"{model_key}: NaN values encountered in test predictions.")

    y_true = test_df["generation_mwh"].to_numpy(dtype=float)
    metrics = common.compute_metrics(y_true, y_pred, capacity_mw=capacity_mw)

    pred_df = pd.DataFrame(
        {
            "datetime": _format_iso_series(test_df["datetime"]),
            "y_true": y_true,
            "y_pred": y_pred,
        }
    )

    payload: dict[str, object] = {
        "model": model_key,
        "label": common.MODEL_LABELS.get(model_key, model_key),
        "lag_hours": int(lag_hours),
        "data_path": data_label,
        "capacity_mw": float(capacity_mw),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "test_start": test_df["datetime"].iloc[0].isoformat(),
        "test_end": test_df["datetime"].iloc[-1].isoformat(),
        "fit_time_s": float(fit_time_s),
        "predict_time_s": float(predict_time_s),
        **metrics,
    }
    return pred_df, payload


def run_baselines(
    data_path: str | Path = "data/processed/bursa_ccpp_hourly.csv",
    results_dir: str | Path = "results",
    capacity_mw: float | None = None,
) -> dict[str, dict[str, object]]:
    """Run all seasonal naive baselines and save predictions and metrics."""
    df = common.load_data(data_path)
    cap = float(capacity_mw) if capacity_mw is not None else float(common.CAPACITY_MW)
    out_dir = common.resolve_path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: dict[str, dict[str, object]] = {}
    for model_key, lag_hours in BASELINE_SPECS:
        pred_df, payload = evaluate_seasonal_naive(
            df=df,
            model_key=model_key,
            lag_hours=lag_hours,
            capacity_mw=cap,
            data_label=str(data_path),
        )
        pred_path = out_dir / f"{model_key}_predictions.csv"
        metrics_path = out_dir / f"{model_key}_metrics.json"

        pred_df.to_csv(pred_path, index=False)
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        all_metrics[model_key] = payload
        print(
            f"[{model_key}] MAE={payload['MAE']:.2f} MWh | "
            f"RMSE={payload['RMSE']:.2f} MWh | nRMSE={payload['nRMSE_pct']:.2f}% | "
            f"R2={payload['R2']:.4f} | sMAPE={payload['sMAPE_pct']:.2f}%"
        )
    return all_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run seasonal naive day-ahead baselines.")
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
        "--capacity",
        type=float,
        default=None,
        help="Override CAPACITY_MW (defaults to common.CAPACITY_MW).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_baselines(
        data_path=args.data,
        results_dir=args.results_dir,
        capacity_mw=args.capacity,
    )


if __name__ == "__main__":
    main()
