"""Clean raw EPİAŞ Bursa NGCCPP hourly data into `data/processed/bursa_ccpp_hourly.csv`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "processed" / "bursa_ccpp_hourly.csv"
TZ = "Europe/Istanbul"

START_TS = "2023-01-01 00:00:00"
END_TS = "2025-12-31 23:00:00"


def _parse_epias_datetime(df: pd.DataFrame, date_col: str = "date") -> pd.Series:
    """Parse EPİAŞ ISO datetime column to Europe/Istanbul (+03:00)."""
    dt = pd.to_datetime(df[date_col])
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(TZ)
    else:
        dt = dt.dt.tz_convert(TZ)
    return dt.dt.floor("h")


def _impute_generation(series: pd.Series) -> tuple[pd.Series, pd.Series, dict[str, int]]:
    """Impute missing hourly generation values per PROJECT_SPEC.md rules:
    - Gaps <= 3 h: linear interpolation
    - Gaps > 3 h: 0 if adjacent neighbours are 0 (outage), else linear interpolation
    - Clip negatives to 0
    """
    s = series.astype(float).copy()
    neg_clipped = int((s < 0).sum())
    s = s.clip(lower=0.0)

    is_missing = s.isna().to_numpy()
    is_imputed = pd.Series(is_missing, index=s.index, dtype=bool)
    vals = s.to_numpy(copy=True)
    n = len(vals)

    short_gap_hours = 0
    long_outage_hours = 0
    long_interp_hours = 0

    i = 0
    while i < n:
        if not np.isnan(vals[i]):
            i += 1
            continue
        j = i
        while j < n and np.isnan(vals[j]):
            j += 1
        gap_len = j - i
        left_val = vals[i - 1] if i > 0 else None
        right_val = vals[j] if j < n else None

        if gap_len <= 3:
            short_gap_hours += gap_len
        else:
            left_zero = left_val is not None and np.isclose(left_val, 0.0, atol=1e-6)
            right_zero = right_val is not None and np.isclose(right_val, 0.0, atol=1e-6)
            if (left_zero and right_zero) or (
                left_val is None and right_zero
            ) or (right_val is None and left_zero):
                vals[i:j] = 0.0
                long_outage_hours += gap_len
            else:
                long_interp_hours += gap_len
        i = j

    s_out = pd.Series(vals, index=series.index, dtype=float)
    # Linearly interpolate remaining NaNs (short gaps and non-zero long gaps)
    if s_out.isna().any():
        s_out = s_out.interpolate(method="linear", limit_direction="both")
    s_out = s_out.clip(lower=0.0)

    stats = {
        "total_missing_raw": int(is_missing.sum()),
        "short_gap_interpolated_hours": short_gap_hours,
        "long_gap_outage_zero_hours": long_outage_hours,
        "long_gap_interpolated_hours": long_interp_hours,
        "negative_values_clipped": neg_clipped,
    }
    return s_out, is_imputed, stats


def _load_optional_series(
    filename: str, value_col: str, full_index: pd.DatetimeIndex
) -> pd.Series | None:
    """Load optional exogenous EPİAŞ series (ptf or load_plan) if available and well-populated."""
    path = RAW_DIR / filename
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    if raw.empty or "date" not in raw.columns or value_col not in raw.columns:
        return None
    raw["dt"] = _parse_epias_datetime(raw, "date")
    raw[value_col] = pd.to_numeric(raw[value_col], errors="coerce")
    s = raw.groupby("dt")[value_col].mean().reindex(full_index)
    coverage = float(s.notna().mean())
    if coverage < 0.90:
        print(f"Skipping optional {filename}: insufficient coverage ({coverage:.1%})")
        return None
    if s.isna().any():
        s = s.interpolate(method="linear", limit_direction="both")
    return s


def main() -> None:
    raw_path = RAW_DIR / "realtime_generation.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw generation file not found: {raw_path}")

    raw = pd.read_csv(raw_path)
    raw["dt"] = _parse_epias_datetime(raw, "date")

    val_col = "total" if "total" in raw.columns else "naturalGas"
    raw[val_col] = pd.to_numeric(raw[val_col], errors="coerce")

    full_index = pd.date_range(START_TS, END_TS, freq="1h", tz=TZ)
    hourly_raw = raw.groupby("dt")[val_col].mean().reindex(full_index)

    generation, is_imputed, stats = _impute_generation(hourly_raw)

    dt_iso = (
        full_index.strftime("%Y-%m-%dT%H:%M:%S%z")
        .str.replace(r"(\+03)00$", r"\1:00", regex=True)
    )
    out_df = pd.DataFrame(
        {
            "datetime": dt_iso,
            "generation_mwh": generation.round(4).to_numpy(),
            "is_imputed": is_imputed.to_numpy(),
        }
    )

    ptf = _load_optional_series("ptf.csv", "price", full_index)
    if ptf is not None:
        out_df["ptf"] = ptf.round(4).to_numpy()

    load_plan = _load_optional_series("load_plan.csv", "lep", full_index)
    if load_plan is not None:
        out_df["load_plan"] = load_plan.round(4).to_numpy()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)

    zero_hours = int((out_df["generation_mwh"] == 0.0).sum())
    summary = {
        "rows": len(out_df),
        "start": out_df["datetime"].iloc[0],
        "end": out_df["datetime"].iloc[-1],
        "columns": list(out_df.columns),
        "zero_output_hours": zero_hours,
        "zero_output_share_pct": round(100.0 * zero_hours / len(out_df), 2),
        "min_mwh": float(out_df["generation_mwh"].min()),
        "mean_mwh": round(float(out_df["generation_mwh"].mean()), 2),
        "max_mwh": float(out_df["generation_mwh"].max()),
        **stats,
    }
    print("Cleaning summary:")
    print(json.dumps(summary, indent=2))
    (RAW_DIR / "cleaning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
