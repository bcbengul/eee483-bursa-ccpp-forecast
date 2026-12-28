# Day-Ahead Generation Forecasting for Bursa Natural-Gas Combined-Cycle Power Plant

**Leakage-Free Benchmarking of Ridge Regression, MLP ANN, and Causal Mirror-Padded Wavelet-ARIMA on Real EPİAŞ Hourly Data**

[![Plant](https://img.shields.io/badge/Plant-Bursa_NGCCPP_1432_MW-1B365D?style=flat-square)](data/processed/bursa_ccpp_hourly.csv)
[![Dataset](https://img.shields.io/badge/Dataset-EPIAS_26%2C304_Hours-334155?style=flat-square)](data/processed/bursa_ccpp_hourly.csv)
[![Split](https://img.shields.io/badge/Split-70_Train_%7C_10_Val_%7C_20_Test-1E293B?style=flat-square)](#2-leakage-free-forecasting-protocol-and-feature-engineering)
[![Best RMSE](https://img.shields.io/badge/Best_RMSE-Ridge_141.95_MWh_(R2_0.879)-0F766E?style=flat-square)](results/comparison_table.csv)
[![Best MAE](https://img.shields.io/badge/Best_MAE-Wavelet_ARIMA_96.45_MWh-1B365D?style=flat-square)](results/comparison_table.csv)
[![License](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)

| Field | Details |
| :--- | :--- |
| **Institution** | Adana Alparslan Türkeş Science and Technology University (ATÜ) |
| **Faculty and Department** | Faculty of Engineering — Department of Electrical and Electronic Engineering |
| **Course** | EEE483 — Introduction to Energy Analytics (2026–2027) |
| **Author** | Bengi Can Bengül (Student ID: `220103034`) |
| **Instructor** | Assoc. Prof. Dr. Kasım ZOR |
| **Target Plant** | EÜAŞ Bursa NGCCPP (`BURSA DGKÇ`, EPİAŞ `id=687`, EIC `40W000000000201X`, `1,432 MW`) |
| **Data Source** | EPİAŞ Transparency Platform (2023-01-01 to 2025-12-31, `26,304 h`, zero missing/imputed) |

**Project Deliverables:** [Presentation (PDF)](presentation/EEE483_220103034_Bengi_Can_Bengul_Bursa_CCPP.pdf) | [LaTeX Source](presentation/main.tex) | [Speaker Notes](presentation/speaker_notes.md) | [Processed Dataset](data/processed/bursa_ccpp_hourly.csv) | [Results Table](results/comparison_table.csv) | [Figures](figures/) | [Python Source](src/)

---

## Abstract

Accurate day-ahead generation forecasting for natural-gas combined-cycle power plants (NGCCPPs) reduces day-ahead market imbalance penalties and supports grid reserve scheduling under growing renewable penetration. However, real plant output exhibits sharp economic shutdowns, multi-step turbine dispatch blocks, and strong daily and seasonal cycles that challenge both linear and deep models.

This repository provides a reproducible, leakage-free day-ahead forecasting pipeline built on three full calendar years (`2023-01-01` to `2025-12-31`, `1,096 days` including the 2024 leap day, `26,304` hourly records, zero missing or imputed values) of real EPİAŞ Transparency Platform data for the **EÜAŞ Bursa NGCCPP** (`1,432 MW` nominal capacity, `33.43%` zero-output hours). Under a strict chronological **`70% Train / 10% Validation / 20% Test`** day-boundary split with final ML refit on `Train+Val (80%)`, three assigned model families — **Ridge Regression**, **MLP ANN**, and **Causal Mirror-Padded Wavelet-ARIMA** — are benchmarked against **Seasonal Naive (`24 h`, `168 h`)** baselines and a **Plain ARIMA** ablation over `5,280` untouched test hours (`2025-05-26` to `2025-12-31`).

**Ridge Regression** achieves the lowest **RMSE (`141.95 MWh`)**, lowest **nRMSE (`9.91%`)**, highest **`R²` (`0.879`)**, and fastest fit time (`0.012 s`), while **Wavelet-ARIMA** achieves the lowest **MAE (`96.45 MWh`)** and excels during off/low-load regimes (`17.84 MWh`) and hour `00:00` (`51.31 MWh`). A boundary ablation confirms that causal symmetric reflection padding is essential for rolling stationary wavelet transforms, raising test `R²` from **`-0.443`** (unpadded periodic boundary) to **`+0.851`**.

---

## Table of Contents

1. [Motivation and Target Plant Overview](#1-motivation-and-target-plant-overview)
2. [Leakage-Free Forecasting Protocol and Feature Engineering](#2-leakage-free-forecasting-protocol-and-feature-engineering)
3. [Forecasting Models](#3-forecasting-models)
4. [Experimental Results](#4-experimental-results)
5. [Discussion, SWT Boundary Ablation, and Limitations](#5-discussion-swt-boundary-ablation-and-limitations)
6. [Repository Structure](#6-repository-structure)
7. [Reproducibility and Quick Start](#7-reproducibility-and-quick-start)
8. [Acknowledgements](#8-acknowledgements)
9. [References and Citation](#9-references-and-citation)

---

## 1. Motivation and Target Plant Overview

In the Turkish power grid, natural-gas combined-cycle power plants provide fast dispatchable capacity to balance solar and wind variability and submit hourly day-ahead bids on day `D-1` based on expected Market Clearing Price (**PTF**) and national load plans (**load_plan**). Reliable 24-hour generation forecasts reduce imbalance settlement costs and improve reserve planning.

| Parameter | Value |
| :--- | :--- |
| **Plant Name / Operator** | EÜAŞ Bursa Natural-Gas Combined-Cycle Power Plant (`BURSA DGKÇ`) |
| **EPİAŞ Plant ID / EIC** | `id=687` / `40W000000000201X` |
| **Nominal Capacity** | `1,432 MW` (peak observed winter hour: `1,450 MWh`) |
| **Coverage Period** | `2023-01-01 00:00` to `2025-12-31 23:00` (`UTC+03:00`, `1,096` days) |
| **Total Hourly Records** | `26,304` (`0` missing, `0` imputed, `0` negative values) |
| **Zero-Output Hours** | `8,793 h` (`33.43%` economic shutdowns) |
| **Mean Hourly Output** | `511.20 MWh` overall / `767.9 MWh` active (`> 0 MWh`) |
| **Exogenous Columns** | Day-ahead MCP (`ptf`, TL/MWh) and national load plan (`load_plan`, MWh) |

The hourly output clusters into clear dispatch steps (`~270 MWh`, `~650 MWh`, and `~1,200+ MWh`) driven by turbine block configurations, with pronounced economic shutdowns during spring (April–June) when hydro/renewable output lowers market prices below gas generation cost, and sustained high-load operation in summer (July–August) and December.

![Three-year hourly generation time series with chronological 70/10/20 split](figures/eda_timeseries_overview.png)

![Hourly generation distribution and monthly mean output vs shutdown rate](figures/eda_distribution.png)

---

## 2. Leakage-Free Forecasting Protocol and Feature Engineering

To mirror real day-ahead market operation (`GÖP`), every model forecasts the 24 hours of day `D` using strictly information available up to **`D-1 23:00`** (plus day-ahead-known calendar attributes, `ptf`, and `load_plan` for ML models). No random shuffling is performed at any stage.

### Chronological `70% Train / 10% Validation / 20% Test` Split

| Split | Dates (`UTC+03:00`) | Days | Raw Hours | ML Rows | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Train (70%)** | `2023-01-01` – `2025-02-05` | `767` | `18,408` | `18,072` | Over 2 full years; captures all four seasons at least twice |
| **Validation (10%)** | `2025-02-06` – `2025-05-25` | `109` | `2,616` | `2,616` | Spans active winter and spring shutdowns; hyperparameter selection only |
| **Test (20%)** | `2025-05-26` – `2025-12-31` | `220` | `5,280` | `5,280` | Untouched final evaluation covering summer peak, autumn, and winter peak |

- After hyperparameters are fixed on the `10%` Validation set, **Ridge Regression** and **MLP ANN** are refitted on **`Train+Val` (`80%`, `876` days / `20,688` ML rows)** with the exact locked settings before predicting on the untouched `20%` Test set, avoiding a 3.5-month stale gap immediately preceding evaluation.
- For rolling **Wavelet-ARIMA** and **Plain ARIMA**, ADF+AIC orders are selected strictly on `7` windows inside `70%` Train and then rolled causally forward using only the trailing `672 h` (`28 days`) ending at `D-1 23:00`.

### 25 Day-Ahead Input Features (ML Models Only)

- **Past Generation (10):** lags at `24`, `48`, `72`, `168` (`D-7`), and `336 h` (`D-14`); previous-day (`D-1`) mean, min, max, and `23:00` generation; and 7-day rolling mean of the same hour.
- **Calendar (13):** cyclic hour (`sin`, `cos`), cyclic month (`sin`, `cos`), day-of-week one-hot encoding (7), weekend indicator, and Turkish public holiday flag (`holidays` package, `TR`).
- **Day-Ahead Market (2):** `ptf` (day-ahead market clearing price, TL/MWh) and `load_plan` (national load estimation plan, MWh).

Wavelet-ARIMA, Plain ARIMA, and Seasonal Naive operate strictly on univariate past generation.

### Evaluation Metrics

Five standard metrics are reported on the untouched `5,280`-hour test set: **MAE** (MWh), **RMSE** (MWh), **nRMSE** (`RMSE / 1,432 × 100%`), **`R²`**, and epsilon-protected **sMAPE** (%). Plain **MAPE** is intentionally excluded because `33.43%` of hours are exact `0 MWh`, causing division by zero.

---

## 3. Forecasting Models

1. **Ridge Regression (Assigned — Linear + L2 Regularization):**
   Minimizes `||y - Xw||_2^2 + alpha * ||w||_2^2` with `StandardScaler` fit strictly on training data. Thirteen `alpha` candidates spanning `10^-3` to `10^3` were evaluated on `10%` Validation, selecting `alpha* = 1000` (Val RMSE `164.36 MWh`, fit time `0.012 s`). Standardized coefficients highlight `D-1 23:00` (`+123.9`), `Lag 24 h` (`+97.2`), `D-1 Mean` (`+77.4`), `load_plan` (`+23.0`), `ptf` (`+16.8`), and `is_weekend` (`-15.8`).

2. **MLP Artificial Neural Network (Assigned — Feedforward Neural Network):**
   `scikit-learn` `MLPRegressor` with ReLU activations, Adam optimizer (`lr=1e-3`, `max_iter=500`), train-only `X, y` standardization, and **`early_stopping=False`** (because built-in random 10% splitting leaks future hours). Nine configurations (`{(64,), (128,64), (64,32)} x {1e-4, 1e-3, 1e-2}`) were tuned on `10%` Validation, selecting `(128, 64), alpha=1e-4` (Val RMSE `193.19 MWh`). Final metrics report mean +/- std across **5 random seeds (`42–46`)**; plots display seed `42`.

3. **Causal Mirror-Padded Wavelet-ARIMA (Assigned — Signal Decomposition + Time Series):**
   For each forecast day `D`, the trailing window `W = 672 h` (`28 days = 84 × 2^3`) ending at `D-1 23:00` is causally extended by appending its own time-reversed copy (`W_ext = [W, rev(W)]`, zero future data). A level-3 Stationary Wavelet Transform MRA (`pywt.mra`, `db4`, `transform='swt'`) decomposes the extended signal into one slow approximation (`A3`) and three detail bands (`D3`, `D2`, `D1`), then truncates back to the original `672 h` (reconstruction error `9.09e-13 MWh`). Separate ARIMA models — orders chosen once via ADF + AIC on `7` train windows: `A3(3,1,2)`, `D3(3,0,2)`, `D2(3,0,2)`, `D1(2,0,2)` — forecast 24 steps ahead, sum back together, and clip to `[0, 1,432] MWh`.

4. **Plain ARIMA (Ablation) and Seasonal Naive (Context Baselines):**
   - **Plain ARIMA `(2,1,2)`** runs on the same trailing `672 h` window without wavelet decomposition to measure the exact contribution and compute cost of SWT.
   - **Seasonal Naive (`24 h` and `168 h`)** copies `y(t-24)` and `y(t-168)` respectively as zero-training reference baselines.

![Top 10 standardized coefficients of Ridge Regression](figures/ridge_coefficients.png)

![Causal mirror-padded SWT-MRA db4 Level 3 decomposition](figures/wavelet_decomposition.png)

---

## 4. Experimental Results

All metrics below are computed on the identical untouched **`5,280`-hour test set** (`2025-05-26` to `2025-12-31`), matching [`results/comparison_table.csv`](results/comparison_table.csv).

| Model | MAE (MWh) | RMSE (MWh) | nRMSE (%) | `R²` | sMAPE (%) | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naive (`24 h`) | `99.60` | `177.12` | `12.37` | `0.811` | **`15.93`** | `0.0001` |
| Seasonal Naive (`168 h`) | `204.00` | `282.45` | `19.72` | `0.519` | `35.90` | `0.0002` |
| **Ridge Regression** | `104.82` | **`141.95`** | **`9.91`** | **`0.879`** | `27.48` | **`0.012`** |
| MLP ANN (5 seeds, 42–46) | `145.10 ± 5.43` | `202.70 ± 6.73` | `14.16 ± 0.47` | `0.752 ± 0.016` | `32.69 ± 2.60` | `21.37` |
| Plain ARIMA `(2,1,2)` | `96.57` | `151.60` | `10.59` | `0.861` | `17.71` | `3.49` |
| **Wavelet-ARIMA (`db4` L3)** | **`96.45`** | `156.98` | `10.96` | `0.851` | `19.34` | `13.94` |

*Notes:*
- `Fit Time` reflects training or AIC order-selection duration only. Total end-to-end rolling runtime across all `220` test days: **Plain ARIMA `9.86 s`**, **Wavelet-ARIMA `77.98 s`** (`7.9x` faster for Plain ARIMA), with **`0` solver fallbacks**.
- MLP single-seed plotted trace (`seed 42`): `MAE = 143.49 MWh`, `RMSE = 199.67 MWh`, `R² = 0.760`.

![Comparison of MAE, RMSE, sMAPE, and R2 across all models on the 5,280-hour test set](figures/comparison_metrics.png)

![Forecast vs actual generation during sample active winter week (25–31 Dec 2025)](figures/comparison_forecast_week.png)

![Hourly MAE profile and load-regime error breakdown](figures/comparison_error_by_hour.png)

### Load-Regime and Hour `00:00` Breakdown

| Regime / Hour | Wavelet-ARIMA | Plain ARIMA | Ridge | MLP (seed 42) | Naive `24 h` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Off / Low** (`<10%` Cap, `<143 MW`) | **`17.84`** | `18.48` | `60.30` | `52.20` | `23.23` |
| **Mid Load** (`10%–60%` Cap) | `97.36` | `101.55` | `102.98` | `160.02` | **`94.30`** |
| **High / Base** (`>60%` Cap, `>859 MW`) | `116.69` | **`109.05`** | `120.71` | `138.02` | `130.87` |
| **Hour `00:00`** (1 h after `D-1 23:00`) | **`51.31`** | `54.46` | `103.79` | `121.72` | `91.81` |

---

## 5. Discussion, SWT Boundary Ablation, and Limitations

- **The sMAPE Paradox:** Because `33.43%` of hours are exact `0 MWh`, predicting even a small positive value (`15 MWh`) on an off hour incurs a `200%` sMAPE penalty. `Seasonal Naive (24 h)` ranks first in sMAPE (`15.93%`) largely by copying exact zeros from the prior day, whereas RMSE and MAE provide a more balanced assessment of physical megawatt errors.
- **Ridge vs. MLP Stability:** On `20,688` noisy dispatch rows with sharp on/off jumps, strongly regularized Ridge (`25` weights, `alpha=1000`) generalizes much more reliably than MLP (`~11,500` weights), which exhibits overfitting and seed sensitivity (`±6.73 MWh` RMSE). Note that `alpha* = 1000` sits at the upper bound of the searched log-space grid `[10^-3, 10^3]`.
- **Wavelet-ARIMA vs. Plain ARIMA:** Wavelet-ARIMA edges out Plain ARIMA on MAE (`96.45` vs. `96.57 MWh`) and leads in the off/low regime (`17.84` vs. `18.48 MWh`), while Plain ARIMA achieves slightly lower RMSE (`151.60` vs. `156.98 MWh`) at **`7.9x` faster** end-to-end runtime.
- **SWT Boundary Ablation (Critical Engineering Finding):**

| Boundary Handling (`db4`, L3 SWT, `W=672 h`) | Test MAE (MWh) | Test RMSE (MWh) | Test `R²` | Test sMAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| Unpadded Periodic (`periodization`) | `381.41` | `489.26` | `-0.443` | `75.38` |
| **Causal Mirror Padding (`[W, rev(W)]`)** | **`96.45`** | **`156.98`** | **`+0.851`** | **`19.34`** |

  Without reflection padding, default SWT wraps the start of the `28`-day window onto `D-1 23:00`, introducing an artificial discontinuity right at the forecast origin.
- **Limitations and Future Work:** Unexpected forced outages/grid curtailments cannot be observed day-ahead; live operational bidding requires forecasted rather than realized `ptf`; and ambient temperature (affecting gas turbine air density) plus natural-gas fuel price (spark spread) are planned for the next phase alongside a two-step hurdle model (on/off classification followed by MW regression), probabilistic prediction intervals, and Diebold-Mariano significance tests.

---

## 6. Repository Structure

```text
eee483-bursa-ccpp-forecast/
├── data/
│   └── processed/
│       └── bursa_ccpp_hourly.csv                 # Clean 2023-2025 EPİAŞ dataset (26,304 h)
├── figures/                                      # 11 publication-grade 300 DPI PNG figures
├── presentation/
│   ├── EEE483_220103034_Bengi_Can_Bengul_Bursa_CCPP.pdf  # Final 15-slide LaTeX Beamer deck
│   ├── main.tex                                  # Beamer source (Madrid + serif + TikZ)
│   └── speaker_notes.md                          # English presentation script
├── results/
│   ├── comparison_table.csv                      # Unified test-set benchmark table
│   ├── comparison_table.tex                      # LaTeX table included in main.tex
│   ├── {model}_metrics.json                      # Validation/test metrics and timings
│   └── {model}_predictions.csv                   # Untouched 5,280-hour test predictions
├── src/
│   ├── common.py                                 # Paths, split logic, 25 features, metrics
│   ├── make_comparison.py                        # Tables and comparison plots
│   ├── data/
│   │   ├── fetch_epias.py                        # EPİAŞ Transparency Platform API client
│   │   ├── clean.py                              # Gap audit, validation, CSV export
│   │   ├── eda.py                                # Exploratory plots (300 DPI)
│   │   └── make_synthetic.py                     # Pipeline-only synthetic schema generator
│   └── models/
│       ├── baselines.py                          # Seasonal Naive (24 h, 168 h)
│       ├── ridge_mlp.py                          # Ridge Regression and 5-seed MLP ANN
│       └── wavelet_arima.py                      # Causal mirror-padded SWT-ARIMA and ARIMA
├── .env.example                                  # EPİAŞ API credential template (empty)
├── .gitignore
├── LICENSE                                       # MIT License
├── requirements.txt                              # Python dependencies
└── README.md
```

---

## 7. Reproducibility and Quick Start

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Optional: Tectonic or TeX Live to recompile `presentation/main.tex`

### Installation
```bash
git clone https://github.com/bcbengul/eee483-bursa-ccpp-forecast.git
cd eee483-bursa-ccpp-forecast
python -m venv .venv
.venv\Scripts\activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### Reproduce All Figures, Models, and Tables
The cleaned real dataset (`data/processed/bursa_ccpp_hourly.csv`) is included, so the full modeling pipeline runs directly without API credentials:

```bash
python -m src.data.eda
python -m src.models.baselines
python -m src.models.ridge_mlp
python -m src.models.wavelet_arima
python -m src.make_comparison
```

### Optional: Refresh Raw Data from EPİAŞ Transparency Platform
Copy `.env.example` to `.env`, add your own `EPIAS_USERNAME` and `EPIAS_PASSWORD` (never commit `.env`), then run:

```bash
python -m src.data.fetch_epias
python -m src.data.clean
```

### Recompile the Beamer Presentation
```bash
tectonic presentation/main.tex
```

---

## 8. Acknowledgements

- **Course Instructor:** Sincere thanks to **Assoc. Prof. Dr. Kasım ZOR** for his teaching, technical guidance, and constructive feedback throughout EEE483 Introduction to Energy Analytics.
- **Special Thanks:** Grateful thanks to **Res. Asst. Ömer Can Tolun** for his valuable support and contributions throughout this project.
- **Evaluation Committee:** Thanks to the jury and evaluation committee members for their time, review, and insightful questions.
- **Institution and Data:** Adana Alparslan Türkeş Science and Technology University (ATÜ), Department of Electrical and Electronic Engineering, and the **EPİAŞ Transparency Platform** for open hourly generation, PTF, and load-plan data.
- **AI Assistance:** Google Antigravity (AI assistant) for support with code verification, repository organization, and LaTeX Beamer typesetting.
- **Open-Source Ecosystem:** Python (`numpy`, `pandas`, `scikit-learn`, `statsmodels`, `PyWavelets`, `matplotlib`, `holidays`, `joblib`), LaTeX Beamer, and Tectonic.

---

## 9. References and Citation

1. EPİAŞ Transparency Platform, *Real-Time Generation and Day-Ahead Market Data (`BURSA DGKÇ`)*, 2023–2025.
2. S. Mallat, *A Wavelet Tour of Signal Processing*, 3rd ed., Academic Press, 2009.
3. G. E. P. Box, G. M. Jenkins, G. C. Reinsel, and G. M. Ljung, *Time Series Analysis: Forecasting and Control*, 5th ed., Wiley, 2015.
4. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
5. R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., OTexts, 2021.

### BibTeX
```bibtex
@misc{bengul2026bursaccpp,
  author       = {Bengi Can Beng{\"u}l},
  title        = {Day-Ahead Generation Forecasting for Bursa Natural-Gas Combined-Cycle Power Plant},
  howpublished = {EEE483 Introduction to Energy Analytics Final Project, Adana Alparslan T{\"u}rke{\c{s}} Science and Technology University},
  note         = {Instructor: Assoc. Prof. Dr. Kas{\i}m ZOR},
  year         = {2026},
  url          = {https://github.com/bcbengul/eee483-bursa-ccpp-forecast}
}
```
