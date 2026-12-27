"""Generate realistic synthetic hourly Bursa NGCCPP data for pipeline testing ONLY.

Synthetic data must never be used for final results or presentation figures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "data" / "synthetic" / "bursa_ccpp_hourly_synthetic.csv"
TZ = "Europe/Istanbul"
CAPACITY_MW = 1432.0


def generate_synthetic(seed: int = 42) -> pd.DataFrame:
    """Create a 3-year hourly synthetic dataset matching the processed schema."""
    rng = np.random.default_rng(seed)
    dt = pd.date_range("2023-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz=TZ)
    n = len(dt)

    hour = dt.hour.to_numpy(dtype=float)
    dow = dt.day_of_week.to_numpy(dtype=float)
    doy = dt.day_of_year.to_numpy(dtype=float)
    year_frac = np.arange(n, dtype=float) / n

    # National load estimation plan (MWh)
    diurnal_load = (
        0.18 * np.sin(2 * np.pi * (hour - 8) / 24.0)
        - 0.08 * np.cos(2 * np.pi * (hour - 19) / 24.0)
    )
    seasonal_load = 0.10 * np.cos(2 * np.pi * (doy - 210) / 365.25) + 0.06 * np.cos(
        2 * np.pi * (doy - 20) / 365.25
    )
    weekend_drop = np.where(dow >= 5, -0.10, 0.02)
    load_plan = (
        38000.0 * (1.0 + diurnal_load + seasonal_load + weekend_drop + 0.04 * year_frac)
        + rng.normal(0.0, 900.0, size=n)
    )
    load_plan = np.clip(load_plan, 22000.0, 58000.0)

    # Day-ahead Market Clearing Price (PTF, TL/MWh) with mild inflation drift
    base_ptf = 2100.0 + 650.0 * year_frac
    ptf = (
        base_ptf
        + 420.0 * np.sin(2 * np.pi * (hour - 9) / 24.0)
        + 0.03 * (load_plan - 38000.0)
        + rng.normal(0.0, 140.0, size=n)
    )
    ptf = np.clip(ptf, 200.0, 4800.0)

    # Autoregressive residual for smooth CCPP dispatch inertia
    ar = np.zeros(n, dtype=float)
    eps = rng.normal(0.0, 48.0, size=n)
    for t in range(1, n):
        ar[t] = 0.88 * ar[t - 1] + eps[t]

    # Base CCPP dispatch (~700-1150 MW in normal operation)
    dispatch = (
        780.0
        + 210.0 * np.sin(2 * np.pi * (hour - 8) / 24.0)
        + 130.0 * np.cos(2 * np.pi * (doy - 210) / 365.25)
        - np.where(dow >= 5, 110.0, 0.0)
        + 0.015 * (load_plan - 38000.0)
        + ar
    )

    # Inject realistic zero-output outage/curtailment blocks (train + test)
    outage_mask = np.zeros(n, dtype=bool)
    outage_windows = [
        (24 * 95, 24 * 105),    # ~10-day spring maintenance 2023
        (24 * 320, 24 * 326),   # ~6-day autumn outage 2023
        (24 * 490, 24 * 502),   # ~12-day spring maintenance 2024
        (24 * 780, 24 * 785),   # ~5-day outage 2025 train
        (24 * 960, 24 * 966),   # ~6-day outage in test period
    ]
    for s, e in outage_windows:
        outage_mask[s:e] = True

    generation = np.where(outage_mask, 0.0, dispatch)
    generation = np.clip(generation, 0.0, CAPACITY_MW)

    # Simulate ~0.3% imputed hours
    is_imputed = rng.random(n) < 0.003

    df = pd.DataFrame(
        {
            "datetime": dt.strftime("%Y-%m-%dT%H:%M:%S%z").str.replace(
                r"(\+03)00$", r"\1:00", regex=True
            ),
            "generation_mwh": np.round(generation, 2),
            "is_imputed": is_imputed,
            "ptf": np.round(ptf, 2),
            "load_plan": np.round(load_plan, 2),
        }
    )
    return df


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic()
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote synthetic dataset: {OUT_PATH} ({len(df)} rows)")


if __name__ == "__main__":
    main()
