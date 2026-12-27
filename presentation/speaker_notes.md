# Speaker Notes (A2–B1 English) — Day-Ahead Generation Forecasting of Bursa NGCCPP

**Presenter:** Bengi Can Bengül  
**Course:** EEE483 Introduction to Energy Analytics (Instructor: Assoc. Prof. Dr. Kasım ZOR)  
**Target Duration:** ~7 minutes (leaves ~3 min for Q&A in the 14:50–15:00 slot)

---

## Slide 1 — Title (15 s)
Good afternoon, Assoc. Prof. Dr. Kasım ZOR, jury members, and classmates. My name is Bengi Can Bengül. Today I will present my EEE483 final project: day-ahead power forecasting for the Bursa Natural-Gas Combined-Cycle Power Plant.

## Slide 2 — Contents (10 s)
My talk has five short parts: Introduction, Material and Methods, Results and Discussion, Conclusions, and Acknowledgements.

## Slide 3 — Role of Natural Gas CCPPs in the Turkish Power Grid (35 s)
Why are natural-gas combined-cycle plants so important for the Turkish grid? First, they give fast grid support. Solar and wind power change quickly with clouds and wind, so gas plants start and change output fast to keep the grid balanced. Second, in the Day-Ahead Market, called GÖP, plants send their hourly power offers one day early, on day D-minus-1. They decide using the expected market price (PTF) and the country's expected load. Third, good 24-hour forecasts cut imbalance costs—the penalty paid when real power does not match the offer—and help operators plan backup power. On the right box, you see the four main operating factors: plants turn on and off based on the PTF price; they follow daily and weekly demand cycles; they run in step-by-step power blocks rather than smooth lines; and they react to both hourly and seasonal changes.

## Slide 4 — Target Plant: EÜAŞ Bursa CCPP (NGCCPP) & Objective (30 s)
Our target plant is EÜAŞ Bursa CCPP, listed on EPİAŞ as BURSA DGKÇ with ID 687 and nominal capacity 1,432 megawatts. We collected three full years of real hourly data from 2023 to 2025: 26,304 hours, or 1,096 days including the 2024 leap day. Our goal is to predict all 24 hours of day D using only data up to 23:00 on day D-minus-1. We compare three assigned models—Ridge Regression, MLP ANN, and Wavelet-ARIMA—plus Seasonal Naive and Plain ARIMA.

## Slide 5 — Dataset & Data Analysis (35 s)
Our real EPİAŞ data is completely clean: zero missing hours and zero filled values. On the bottom-left chart, the tall blue bar shows that the plant is off—at zero megawatt-hours—for 33.43 percent of all hours, or 8,793 hours. The average output is 511.20 megawatt-hours overall, and 767.9 when running. On the bottom-right chart, the orange line shows many off hours in spring when hydro and solar are high, and peak output in summer and December.

## Slide 6 — Day-Ahead Setup, Validation & Error Metrics (40 s)
To avoid any data leak, we never shuffle the data. We use a clean chronological 70-10-20 split by day: 70 percent Train is 767 days, or 18,408 hours from January 2023 to February 5, 2025—more than two full years, so the model sees all four seasons at least twice. 10 percent Validation is 109 days, or 2,616 hours from February 6 to May 25, 2025—covering both active winter running and spring shutdowns, used only to choose model settings. The final 20 percent Test is 220 untouched days—5,280 hours from May 26 to December 31, 2025. After choosing settings, ML models refit on Train plus Validation before the final test. On the right, our 25 features use only past 24-hour-plus power, yesterday's stats, calendar and Turkish holidays, plus PTF and load plan. Plain MAPE is not used because 33.43 percent of hours are zero.

## Slide 7 — Machine Learning Models: Ridge Regression & MLP ANN (35 s)
For Ridge Regression, the 10 percent validation set tested 13 alpha values and picked alpha 1,000, with a validation RMSE of 164.36 and a very fast fit time of 12 milliseconds. On the left chart, yesterday's 23:00 power and the 24-hour lag are the strongest positive inputs. For the MLP neural network, we scaled both inputs and target on train data only, and turned off early stopping because its random 10 percent split would leak future hours. After testing nine configs on the 10 percent validation set, we picked two hidden layers of 128 and 64 neurons with alpha 0.0001 (validation RMSE 193.19), and tested across five random seeds.

## Slide 8 — Wavelet-ARIMA Model Architecture (40 s)
For Wavelet-ARIMA, we only use the past 672 hours—28 days—ending at D-minus-1 23:00. We never split the full series at once. Because default SWT wraps the start of the window onto the end, we first add mirror padding: we attach the reversed window to the end. Then db4 level-3 SWT splits the signal into one slow trend A3 and three fast wave parts D3, D2, and D1. We cut back to 672 hours, forecast each part 24 hours ahead using ARIMA orders picked by ADF and AIC on seven training windows inside the 70 percent train set (validation RMSE 178.66), sum them, and clip to 0 to 1,432 megawatts.

## Slide 9 — Test-Set Results Comparison (35 s)
Here are the results on all 5,280 test hours. Ridge Regression gets the best RMSE at 141.95 megawatt-hours, best nRMSE at 9.91 percent, and best R-squared at 0.879. Wavelet-ARIMA gets the best MAE at 96.45 megawatt-hours. Plain ARIMA is very close at 96.57 MAE and 151.60 RMSE, and it is nearly eight times faster. The 5-seed MLP is weaker at 202.70 RMSE with clear seed spread. Seasonal Naive 24-hour gets the lowest sMAPE at 15.93 percent.

## Slide 10 — Forecast vs. Actual Power: Sample Test Week (25 s)
This chart shows an active test week from December 25 to December 31, 2025. Ridge and Wavelet-ARIMA follow the high-load level between 1,200 and 1,432 megawatt-hours smoothly. However, the sudden drops on December 27 and December 30–31 happen inside the day, so no day-ahead model can fully see them 24 hours early.

## Slide 11 — Error by Hour of Day & Load Level (35 s)
Here we check errors by hour of day and by load level. On the left chart, at midnight (00:00)—just one hour after day D-minus-1 23:00—Wavelet-ARIMA (51.31) and Plain ARIMA (54.46) start with the lowest errors, then rise toward noon. On the right chart, when the plant is Off or Low below 10 percent capacity, Wavelet-ARIMA (17.84) and ARIMA (18.48) clearly lead. Ridge gets 60.30 MAE there because linear models predict small positive numbers instead of exact zero. In High/Base load, ARIMA (109.05) and Wavelet-ARIMA (116.69) lead, while Ridge (120.71) still achieves the best overall RMSE at 141.95.

## Slide 12 — Discussion & Limitations (40 s)
Three key points stand out. First, during long off periods, 24-hour naive predicts exact zero, so it wins sMAPE, while Ridge and MLP predict small positive values and get big percentage penalties. Second, simple Ridge with L2 penalty beats MLP on this tabular data because MLP overfits and varies across seeds. Third, our edge test shows why mirror padding matters: without it, default SWT wraps around and R-squared drops to minus 0.443 with 381.41 MAE. With mirror padding, R-squared jumps back to plus 0.851. Main limits are sudden stops, using PTF as a day-ahead proxy, and missing temperature and gas price data.

## Slide 13 — Conclusions (25 s)
In short, under a fair no-leakage 70-10-20 test on 26,304 real hours, Ridge Regression wins RMSE at 141.95, R-squared at 0.879, and speed. Wavelet-ARIMA wins MAE at 96.45, while Plain ARIMA is a strong nearly eight-times-faster option. Mirror padding is essential for rolling SWT-ARIMA. In future work, we plan a two-step model: first predict on or off, then predict megawatts, plus confidence intervals.

## Slide 14 — Acknowledgements (15 s)
I thank Assoc. Prof. Dr. Kasım ZOR for his guidance, the jury members for their time and questions, ATÜ EEE, EPİAŞ for open data, Google Antigravity for AI support with code checks and LaTeX slides, and the Python open-source community.

## Slide 15 — References & Questions (10 s)
Here are our main references. Thank you very much for listening. I am happy to answer your questions.
