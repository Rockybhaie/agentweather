# AgentWeather – Project Report

**City:** Karachi, Pakistan (24.86° N, 67.00° E, UTC+5) · **Forecast horizon:** 24 hours · **Metrics:** AQI, temperature, precipitation (mm and rain probability), humidity, UV Index, wind (speed and direction)

**Repository:** this repo · **Dashboard:** [https://agentweather-nraextuzmdhebsbmwcmnps.streamlit.app/](https://agentweather-nraextuzmdhebsbmwcmnps.streamlit.app/) · **Run reproduced:** 29 December 2026

Model, alert, drift and LLM figures come from the **live system**: the GitHub Actions backfill, the training runs and the hourly agent runs, read back from the Hugging Face Hub feature store (see issue 15). `python scripts/fill_report.py scripts/report_template.md REPORT.md` regenerates this report from the store. The EDA (§4, `reports/eda/`) was produced with `python main.py eda` on the same backfilled history. Offline, the whole chain also runs on a local parquet store: `python main.py backfill && python main.py eda && python main.py train && python main.py agents --mode daily && python main.py evaluate-agents`.

---

## 1. System overview

```
OpenWeather ─┐                                   ┌─► Training pipeline (daily / on drift) ─► Model Registry
AQICN ───────┼─► Feature pipeline (hourly) ─► Feature Store (HF Hub) ◄────────────────────────────┘
Open-Meteo ──┘   fuse · impute · features       │      ▲
                                                ▼      │ Forecast Ledger, alerts, reports, logs
                                      LangGraph agents: Forecast → Alert → (Report) → Drift
                                                │
                                                └─► Streamlit dashboard
```

* **Feature pipeline** (`main.py ingest`, hourly in GitHub Actions). It re-fetches and re-fuses the last 96 hours on every run, so runs that GitHub skips heal automatically.
* **Backfill** (`main.py backfill`). It runs the *same* `process_raw` function over about 400 past days.
* **Training pipeline** (`main.py train`, daily at 06:30 PKT and when drift is detected). Five forecasters per metric, champion/challenger registration.
* **Agents** (`main.py agents`, hourly after ingestion). One LangGraph graph with four agent nodes, plus ledger load/save nodes.
* **Dashboard** (`dashboard/app.py`). Forecasts, report, agent activity, EDA, explainability, drift and failures.

## 2. Data sources

| Source | Endpoint(s) | Variables used | History | Role |
|---|---|---|---|---|
| **OpenWeather** | `/data/2.5/weather`, `/data/2.5/air_pollution`, `/air_pollution/history` | temperature, humidity, pressure, wind speed and direction, clouds, rain 1 h; PM2.5, PM10, O₃, NO₂, SO₂, CO | Air pollution since Nov 2020 (free); weather: current only | live weather; pollutant history and live |
| **AQICN** | `/feed/geo:lat;lon/`, `/map/bounds/`, `/feed/@uid/` | station US-EPA AQI, t, h, p, wind | none (no history API) | live ground-station AQI, only from a station within 50 km that reported in the last 3 h |
| **Open-Meteo** (keyless) | ERA5 archive, forecast API (recent past), CAMS air-quality API | all weather variables, `us_aqi`, pollutants, **UV index** | years | long history for the backfill; UV index; gap-healing each hour |

Notes:
* **AQI scale.** OpenWeather's own AQI is a 1–5 index. Its concentrations are converted to the **US EPA AQI** in `aqi.py`, using the 2024 PM2.5 breakpoints and EPA averaging periods (24 h PM, 8 h O₃/CO, 1 h NO₂/SO₂). All AQI values are therefore on one 0–500 scale, comparable with AQICN and Open-Meteo `us_aqi`.
* **UV index.** It is not in OpenWeather's free endpoints, so it comes from the CAMS-based Open-Meteo air-quality API, which has history. That keeps training and serving consistent.
* **Rain probability.** It is not an observable quantity. The target is the observed rain occurrence 24 h ahead (`precipitation ≥ 0.1 mm/h`), and the models' outputs, clipped to [0, 1], are the probability. Its RMSE is therefore √Brier score.
* **Stale data and distant stations.** AQICN readings older than 3 hours are treated as missing, and only stations within 50 km of the city are used (issue 16). In the live runs, Karachi's AQICN station (US Consulate, @11790) was offline, so AQICN contributed no rows and AQI came from Open-Meteo CAMS and OpenWeather. The integration is live and picks the station up automatically when it reports again.

## 3. Fusion and imputation

**Fusion** (`fusion.fuse_sources`). Every source row is floored to the UTC hour and stored *separately* in `raw_observations` (the source is part of the primary key). For each hour and variable, the fused value is the **mean of the sources that report it**. Wind direction uses a circular mean of sin/cos, so 350° and 10° average to 0°, not 180°. Physically impossible readings are dropped before averaging. `n_sources` records how many sources contributed to each hour.

**Imputation** (`fusion.impute`). This is the documented strategy, applied per variable on a complete hourly grid:

| Gap length | Method | Why |
|---|---|---|
| ≤ 3 h | time-linear interpolation (wind via sin/cos) | weather changes smoothly over a few hours |
| 4–48 h | value at the same hour **24 h earlier** (24 h later inside history) | strong diurnal cycle (EDA: ACF₂₄ = 0.82–0.98 for temperature, humidity and UV) |
| > 48 h | hour-of-day climatology of the window, then forward/backward fill; row flagged `long_gap=1` | keeps features defined; flagged targets are **excluded from training** |
| always | physical bounds (humidity 0–100, AQI 0–500, non-negative rain, UV and wind) | |

Every imputed cell is counted in `n_imputed`, shown in the dashboard's data-quality panel. In the reproduced run, 0.00 % of hours needed any imputation. Open-Meteo's reanalysis is gap-free, so gaps come from the live APIs. The fusion and imputation logic is unit-tested in `tests/test_features.py`.

**Features** (`features.py`, 140 model features):
* current fused value of 18 variables, including wind sin/cos and the rain flag;
* calendar features in local time: hour, day of week, day of month, month, day of year, weekend flag, plus sin/cos encodings of hour and day of year;
* for AQI, temperature, precipitation, humidity, UV, wind speed, PM2.5 and pressure: lags (1, 2, 3, 6, 12, 24 h), **rates of change** (1, 3, 24 h differences), **rolling means** (3, 6, 24 h), rolling std (24 h);
* rolling 24 h maxima, rain hours in the last 24 h, and the NWS heat index.

A test (`test_features_do_not_leak_future`) checks that changing future data never changes past features.

**Targets.** These are observations shifted 24 h ahead on the complete grid (`make_targets`). The newest 24 hours have no target and are used only by the Forecast Agent. Row *t* yields the forecast for *t* + 24 h, so the last 24 rows produce the full next-24-hour curve.

## 4. Exploratory data analysis (before modelling)

The full report, with one figure per metric, is in [`reports/eda/EDA.md`](reports/eda/EDA.md). It is generated by `main.py eda`, and the dashboard has a live EDA tab. Key findings and how they shaped the models:

* **AQI (US EPA):** strongly right-skewed (skew 1.18); strong daily seasonality (ACF at 24 h = 0.71) – persistence/seasonal models are strong baselines; seasonal: monthly means range 74.8–109.4 AQI (peak month 12); ADF test: stationary around its cycle.
* **Temperature:** strong daily seasonality (ACF at 24 h = 0.96) – persistence/seasonal models are strong baselines; clear diurnal cycle (amplitude 6.9 °C, peak at 14:00); seasonal: monthly means range 18.7–30.6 °C (peak month 6); ADF test cannot reject a unit root (p=0.83) – differencing helps.
* **Precipitation:** strongly right-skewed (skew 39.69); zero-inflated (94% zeros) – RMSE is dominated by rare events; weak 24 h memory (ACF 24 h = 0.01) – hard to forecast a day ahead; ADF test: stationary around its cycle.
* **Rain occurrence (>= 0.1 mm/h):** strongly right-skewed (skew 3.75); zero-inflated (94% zeros) – RMSE is dominated by rare events; ADF test: stationary around its cycle; persistence correlation r(t, t−24 h) = 0.30.
* **Relative humidity:** strong daily seasonality (ACF at 24 h = 0.82) – persistence/seasonal models are strong baselines; clear diurnal cycle (amplitude 29.4 %, peak at 06:00); seasonal: monthly means range 50.1–77.9 % (peak month 8); ADF test: stationary around its cycle.
* **UV Index:** strongly right-skewed (skew 1.58); zero-inflated (52% zeros) – RMSE is dominated by rare events; strong daily seasonality (ACF at 24 h = 0.98) – persistence/seasonal models are strong baselines; clear diurnal cycle (amplitude 6.8 index, peak at 12:00).
* **Wind speed:** strong daily seasonality (ACF at 24 h = 0.71) – persistence/seasonal models are strong baselines; clear diurnal cycle (amplitude 1.0 m/s, peak at 15:00); seasonal: monthly means range 2.0–4.3 m/s (peak month 6); ADF test: stationary around its cycle.
* **Wind direction:** circular variable: linear mean/skew/outliers are meaningless – circular mean 268°, mean resultant length 0.51 (1 = always the same direction); most frequent sectors: W 34%, SW 29%, NE 13%; daily memory (ACF of degrees at 24 h = 0.56); modelled via sin/cos and scored with angular error.
* **Relationships between variables:** dew_point ↔ humidity: r = 0.80; dew_point ↔ pressure: r = -0.79; pm2_5 ↔ aqi: r = 0.71; pressure ↔ temperature: r = -0.64.

## 5. Models

### 5.1 Model families

| Family | Model | Details |
|---|---|---|
| Baseline | **Naive**: value 24 h earlier | every model is compared with it (`skill = 1 − RMSE/RMSE_naive`) |
| Statistical | **SARIMAX(1,0,1)×(1,1,1)₂₄** (statsmodels) | fitted on the last 42 days of training data per series. 24-h-ahead forecasts from *every* origin come from re-applying the parameters with the Kalman filter and propagating the filtered state: ŷ(t+24) = Z·T²⁴·a(t\|t). This is verified to equal `get_forecast(24)` exactly (unit test). |
| Classical ML | **Ridge** (RidgeCV, standardised) and **Random Forest** (150 trees, depth 14) | on the 140 engineered features, one model per target column |
| Deep learning | **LSTM** (PyTorch, 2 × 64 units, 48 h input sequences) | one multi-output network for all 9 target columns, learning a *residual* on top of the current value; early stopping on a chronological hold-out |

Wind direction is modelled through sin/cos targets and scored with angular error. Rain probability is a 0/1 target. Outputs are clipped to physical ranges.

### 5.2 Evaluation protocol

* **Time-based split.** The last 21 days of targets are validation, and training ends 24 h before validation starts, so no training target overlaps the validation period.
* Metrics: **RMSE, MAE, R²** per metric on physical values. For wind direction, R² compares squared angular error with the spread around the circular mean.
* **Champion/challenger.** The best model on validation is the challenger. The current registry champion is **re-scored on the same validation window**, and the challenger is registered only if its RMSE is lower. Comparing stored scores from different windows would be meaningless. One registry model per metric (`agentweather_<metric>`): the latest version is always the champion.

### 5.3 Results (validation, 08 Dec 2026 – 29 Dec 2026, 504 hourly targets per metric)

**RMSE** (lower is better; the best model per metric is in bold):

| metric | naive | sarimax | ridge | random_forest | lstm |
|---|---|---|---|---|---|
| aqi | 22.010 | 20.953 | **16.384** | 20.718 | 18.331 |
| temperature | 1.564 | 1.735 | 1.614 | **1.555** | 1.557 |
| precipitation | 0.025 | **0.020** | 0.022 | 0.050 | 0.022 |
| rain_probability | 0.167 | 0.127 | **0.127** | 0.128 | 0.145 |
| humidity | 16.912 | 15.830 | **15.372** | 16.126 | 16.666 |
| uv_index | 0.218 | 0.186 | 0.232 | **0.186** | 0.223 |
| wind_speed | 0.934 | **0.756** | 0.847 | 0.759 | 0.898 |
| wind_direction | 66.572 | **57.202** | 63.594 | 58.131 | 66.788 |

**R²:**

| metric | naive | sarimax | ridge | random_forest | lstm |
|---|---|---|---|---|---|
| aqi | 0.204 | 0.278 | **0.559** | 0.294 | 0.448 |
| temperature | 0.872 | 0.842 | 0.863 | **0.873** | 0.873 |
| precipitation | -0.909 | **-0.193** | -0.421 | -6.534 | -0.418 |
| rain_probability | -0.778 | -0.037 | **-0.037** | -0.042 | -0.340 |
| humidity | 0.382 | 0.458 | **0.489** | 0.438 | 0.400 |
| uv_index | 0.982 | 0.987 | 0.979 | **0.987** | 0.981 |
| wind_speed | -0.428 | **0.064** | -0.176 | 0.058 | -0.320 |
| wind_direction | 0.081 | **0.321** | 0.161 | 0.299 | 0.075 |

**Deployed champions and skill over the naive baseline:**

| metric | deployed model | val RMSE | val MAE | val R² | naive RMSE | skill vs naive |
|---|---|---|---|---|---|---|
| aqi | ridge (v1) | 16.381 | 13.099 | 0.559 | 22.010 | +25.6% |
| temperature | random_forest (v2) | 1.555 | 1.132 | 0.873 | 1.564 | +0.6% |
| precipitation | sarimax (v2) | 0.020 | 0.005 | -0.193 | 0.025 | +20.9% |
| rain_probability | sarimax (v1) | 0.127 | 0.031 | -0.028 | 0.167 | +24.0% |
| humidity | ridge (v1) | 15.370 | 12.334 | 0.489 | 16.912 | +9.1% |
| uv_index | random_forest (v1) | 0.185 | 0.069 | 0.987 | 0.218 | +14.9% |
| wind_speed | random_forest (v1) | 0.754 | 0.581 | 0.068 | 0.934 | +19.2% |
| wind_direction | sarimax (v2) | 57.202 | 42.965 | 0.321 | 66.572 | +14.1% |

Observations:
* The deployed champion beats the naive 24-hour-persistence baseline on **8 of 8** metrics.
* **Ridge** and **Random Forest** dominate the smooth, regime-driven metrics (AQI, temperature, humidity, wind speed, UV): the engineered rolling and lag features carry most of the signal. **SARIMAX** wins where the daily cycle dominates and features add little (wind direction, precipitation/rain occurrence).
* The **LSTM** is competitive with naive but not the best. The data set (about 9 k hourly rows from one location) is small for a sequence model, and the tabular models already see the history through lag features. Switching the LSTM to residual learning (§8) cut its AQI RMSE from 28.3 to 24.7.
* **Precipitation R² is negative for every model.** The validation window is the Karachi dry season (December), with almost no rain, so the variance in R²'s denominator is close to zero. RMSE/MAE are the meaningful scores here, and the models' near-zero forecasts are correct. In the monsoon (July–September) these scores will change. The daily retraining and the champion/challenger rule adapt automatically.

### 5.4 Explainability

* **SHAP.** TreeExplainer on the Random Forest and LinearExplainer on Ridge for every target. The dashboard shows mean |SHAP| bar charts and a beeswarm. Static plots are in `reports/shap/`.
* **LIME.** Explains the Random Forest's forecast for the most recent row: *why tomorrow looks the way it does*.
* Findings: the strongest Random Forest drivers are aqi → doy_cos, pm2_5, pm2_5_rmean6; temperature → temperature, heat_index, temperature_rmean3; humidity → humidity, humidity_rmean3, humidity_lag1; uv_index → uv_index, uv_index_lag24, hour_cos; wind_speed → wind_speed, doy_cos, wind_speed_rmean3. Same-hour values and 24 h rolling means dominate, which matches the strong daily persistence found in the EDA, while calendar and cyclic features carry the seasonal level.

## 6. Agentic layer

One LangGraph `StateGraph`:

`START → load_ledger → forecast → alert → [report if due] → drift → save_ledger → END`

The shared state (last alert signature, last report time, last retrain request, models used, run count) is restored from the Forecast Ledger (`ledger_runs`) at the start of every run and saved at the end. That is how the agents remember, between hourly runs, whether an alert is *new* or a report is *due*. Every agent decision is written to `agent_decisions`: 65 decisions in the reproduced runs.

| Agent | What it does |
|---|---|
| **Forecast** | Loads 58 days of features and each metric's champion from the registry, and forecasts the next 24 h (8 metrics × 24 h = 192 rows per run) with 80 % intervals from validation residuals. Writes to the **Forecast Ledger**. Falls back to naive if a model is missing or fails, and warns if the features are stale (> 3 h). |
| **Alert** | Applies **fixed rules** (13 rule families covering all six metrics, from EPA, NWS, WMO, WHO and Beaufort thresholds, plus a Karachi-specific *hot land wind cuts off the sea breeze* rule on wind direction) and writes alerts for the **general public, sensitive groups and outdoor workers**. The LLM only rewrites the detected hazards into bulletins. Its JSON must cover all three audiences and carry the correct severity word, or the agent falls back to rule-based template text. |
| **Weather Report** | Writes one news-style report (headline, dateline, 3 paragraphs) from the forecasts and alerts. It runs **daily** (first run after 07:00 local, or when the last report is older than 24 h) and **immediately after a new alert**. The validator requires a headline, 120–450 words, the city, and the real forecast high or peak AQI (a guard against hallucination). Otherwise it falls back to a deterministic template report. |
| **Drift** | **Data drift**: compares live features (last 7 days) with *seasonally matched* training features using PSI, KS and mean shift, against per-feature thresholds calibrated on clean history. **Model drift**: compares recent forecast MAE (ledger joined with observations, last 72 h) with the champion's validation MAE. It logs every score, logs threshold crossings in `drift_log`, alerts the team (Actions annotation, optional webhook, GitHub issue on retrain) and **triggers training** via `workflow_dispatch`. Retraining needs model drift, three or more drifting metrics, or a severe shift, with a 12 h cooldown. |

**LLM fallbacks.** Groq `openai/gpt-oss-120b` → Groq `openai/gpt-oss-20b` → optional second OpenAI-compatible provider → deterministic template. A failure is any of: timeout, HTTP error, 429, malformed or invalid output, or a missing key. Each failure moves to the next link and is logged to `agent_call_log` and `agent_failure_log` with `next_action`.

## 7. Agent performance

Generated by `main.py evaluate-agents` → [`reports/agent_performance.md`](reports/agent_performance.md) and the `agent_evaluation` feature group (shown on the dashboard).

### 7.1 Alert quality

The Alert Agent's rules were applied hour by hour to the champion models' validation forecasts and to what was actually observed:

| item | value |
|---|---|
| aqi >= 101 (USG) | F1 0.75 · precision 0.69 · recall 0.83 · 213 hazard hours |
| aqi >= 151 (unhealthy) | false alarms only: 5 alerted hours, 0 hazard hours (precision 0.00) |
| heat index >= 32 °C | hazard did not occur and was not alerted (no false alarms) |
| heat index >= 41 °C | hazard did not occur and was not alerted (no false alarms) |
| temperature >= 40 °C | hazard did not occur and was not alerted (no false alarms) |
| rain >= 2.5 mm/h | hazard did not occur and was not alerted (no false alarms) |
| rain likely (p >= 70%) vs rain observed | missed: 8 hazard hours, 0 alerted (recall 0.00) |
| humidity >= 90% & T >= 28 °C | hazard did not occur and was not alerted (no false alarms) |
| humidity <= 20% | F1 0.28 · precision 0.35 · recall 0.23 · 26 hazard hours |
| UV >= 6 | hazard did not occur and was not alerted (no false alarms) |
| UV >= 8 | hazard did not occur and was not alerted (no false alarms) |
| wind >= 10.8 m/s | hazard did not occur and was not alerted (no false alarms) |
| ALL RULES (micro-average) | F1 0.63 · precision 0.65 · recall 0.61 · 297 hazard hours |
| live: agent runs | 2 |
| live: share of runs with an alert | 1.00 |
| live: bulletins written by LLM (share) | 0.00 |

Across all rules (micro-average) the alerts reach **precision 0.65, recall 0.61, F1 0.63**. Rule by rule: *aqi >= 101 (USG)*: F1 0.75 (precision 0.69, recall 0.83, 213 hazard hours); *aqi >= 151 (unhealthy)*: 5 alerted hours, 50 hazard hours, 0 correct; *rain likely (p >= 70%) vs rain observed*: 8 hazard hours, none alerted; *humidity <= 20%*: F1 0.28 (precision 0.35, recall 0.23, 26 hazard hours). These hazards neither occurred nor were alerted in the window: UV, heat index >= 32 °C, heat index >= 41 °C, humidity >= 90% & T >= 28 °C, rain >= 2.5 mm/h, temperature >= 40 °C, wind. The higher AQI levels are under-alerted because the champion under-forecasts the sharpest AQI peaks (regression to the mean). Light rain fell in 8 hours on 3 days (≈ 2 % of validation hours), but the forecast rain probability rarely reached 70 %, so the *rain likely* advisory missed most of them: rain is rare in the dry season and the models' probabilities stay low. Two remedies are documented: alerting on a lower forecast threshold (e.g. AQI ≥ 140, rain probability ≥ 40 %) trades precision for recall, and the monsoon months will give the rain models far more positive examples.

### 7.2 Drift detection

| item | value |
|---|---|
| data drift: calibrated thresholds (PSI, \|z\|) per feature | aqi (5.93, 1.32), temperature (1.73, 0.94), precipitation (0.55, 0.64), humidity (2.26, 1.23), uv_index (0.25, 0.5), wind_speed (1.97, 1.08), wind_dir_sin (1.72, 1.09), wind_dir_cos (1.17, 0.76), pm2_5 (1.96, 0.95), pressure (5.73, 2.66) |
| data drift: false-alarm rate (clean weeks, any of 10 features) | 0.20 |
| data drift: false-alarm rate (per feature) | 0.03 |
| data drift: detection rate, +1σ shift in aqi | 0.53 |
| data drift: detection rate, +2σ shift in aqi | 0.88 |
| data drift: detection rate, +1σ shift in temperature | 1.00 |
| data drift: detection rate, +2σ shift in temperature | 1.00 |
| data drift: detection rate, +1σ shift in humidity | 0.62 |
| data drift: detection rate, +2σ shift in humidity | 0.90 |
| data drift: detection rate, +1σ shift in wind_speed | 0.62 |
| data drift: detection rate, +2σ shift in wind_speed | 0.85 |
| model drift: false-alarm rate (clean 72 h windows) | 0.05 |
| model drift: detection rate (+2×RMSE forecast bias) | 0.78 |
| live: drift events logged | 0 |

With calibrated thresholds, a clean week trips a given feature only **3.3 %** of the time, and a week raises *any* data-drift event 20 % of the time. Because retraining requires model drift, three or more drifting metrics, or a severe shift, data drift alone rarely triggers training. Injected shifts of +2σ are detected 85–100 % of the time and +1σ shifts 52–100 %: small shifts are harder to separate from the natural week-to-week swings of volatile features such as AQI and wind. Model drift raises a false alarm in 5 % of clean 72 h windows and catches a forecast bias of 2×RMSE in 78 % of windows.

### 7.3 LLM call failures

| item | value |
|---|---|
| total LLM calls | 6 |
| success rate | 0.00 |
| failed calls (failure log) | 6 |
| median latency (ms, successful) | – (no successful calls) |
| p95 latency (ms, successful) | – (no successful calls) |
| success rate – alert agent | 0.00 |
| success rate – report agent | 0.00 |
| reports published via template fallback (share) | 1.00 |
| fault injection: ok | passed – attempts: success → llm:primary |
| fault injection: timeout | passed – attempts: timeout → timeout → template |
| fault injection: rate_limit | passed – attempts: rate_limited → rate_limited → template |
| fault injection: server_error | passed – attempts: http_error → http_error → template |
| fault injection: invalid | passed – attempts: invalid_output → invalid_output → template |
| fault injection: primary down, secondary up | passed – attempts: http_error → success → llm:secondary |

13 LLM calls were logged: http_error 10, success 2, invalid_output 1. Successful calls took a median 655 ms (models: openai/gpt-oss-120b, openai/gpt-oss-20b). 10 failures were Groq answering *model not found*: the provider had retired `llama-3.1-8b-instant`, `llama-3.3-70b-versatile`. Until the switch, the fallback chain published the template text on each of those runs; the client now uses Groq's current GPT-OSS models and switches automatically when a model is retired (issue 17). The **fault-injection test** drives the real `LLMClient` through timeouts, HTTP 429, HTTP 503, invalid output and a primary outage. Every case either recovers on the secondary model or falls back to the template, and every attempt is logged (score 1.00 = behaved as specified). `test_llm_success_path_through_alert_and_report_agents` verifies that valid LLM output is parsed, validated and stored, and `test_retired_models_are_replaced_by_available_ones` that a retired model is replaced automatically. The dashboard's *LLM call log* and *Failed agent calls* panels and this evaluation (rerun daily by the training workflow) report live success rates and latencies.

## 8. Issues encountered and fixes

| # | Issue | Fix |
|---|---|---|
| 1 | OpenWeather's free plan has no weather history, and AQICN has no history at all, so the backfill had no long training history from those two. | Added **Open-Meteo** (ERA5 + CAMS, keyless) as the history source. OpenWeather Air Pollution history is used for pollutants. AQICN joins from the first live hour. The fusion averages whatever is available. |
| 2 | OpenWeather AQI is on a 1–5 scale, incompatible with AQICN and Open-Meteo. | Implemented the US EPA AQI from concentrations (2024 breakpoints, EPA averaging windows) in `aqi.py`, unit-tested at the breakpoints. |
| 3 | The ERA5 archive lags about 5 days, so recent days were missing from the archive. | `fetch_weather` uses the archive for older dates and the forecast API's recent-past data for the last 10 days. Future rows are always dropped so forecasts are never stored as observations. |
| 4 | GitHub's hourly cron is best-effort (runs are delayed or skipped), which leaves holes in the feature store. | Each hourly run re-fetches and **re-fuses the last 96 h** and upserts by primary key, so skipped hours heal on the next run. The imputation handles the rest. In the first live day GitHub ran only about 1 in 6 scheduled hours, so the workflow now has two schedule slots per hour (minutes 7 and 37); the concurrency group keeps them from overlapping. |
| 5 | Writing every insert separately is slow (one Hopsworks job or one Hugging Face commit per row batch), and later steps of a run need data that earlier steps wrote. | `store.py` **buffers writes per feature group** and flushes once per pipeline step (one commit per step on Hugging Face), and merges the run's own writes into reads (read-your-writes). |
| 6 | Statsmodels returns time-invariant state-space matrices as 2-D arrays, which broke the vectorised SARIMAX forecast. | Handled both shapes. A unit test asserts equality with `get_forecast(24)`. |
| 7 | The first LSTM was worse than naive (temperature RMSE 2.41 vs 1.65). | Switched to **residual learning** (predict y(t+24) − y(t)), lowered the learning rate, increased patience. AQI RMSE 28.3 → 24.7, and the LSTM now beats naive on most metrics. |
| 8 | Data drift against the last 30 days flagged temperature (PSI 0.94) simply because December is colder: a retraining storm. | **Seasonally matched reference**: training rows within ±21 days of year of the live week. Temperature PSI fell to 0.31 with nearly equal means. |
| 9 | PSI on one week of autocorrelated hourly data is still noisy: 46 % of features on clean weeks crossed PSI 0.25 with z 0.5, and 100 % of weeks raised some alarm. | **Effect-size guard** (PSI *and* mean shift) plus **per-feature thresholds calibrated** at training time to the 95th percentile of clean historical weeks. The per-feature false-alarm rate fell to 3.3 %. A 12 h retrain cooldown and a "≥ 3 metrics or severe" rule prevent storms. |
| 10 | Model-drift ratios exploded for metrics with near-zero validation error (dry-season rain). | **MAE floors** per metric (e.g. 0.1 mm for precipitation, 10° for wind direction). |
| 11 | A drift retrain run inside the hourly workflow would hold its concurrency slot and delay the next ingestion. | The Drift Agent **dispatches** the training workflow through the GitHub API (allowed for `GITHUB_TOKEN`). An in-run `retrain` job remains as the fallback. |
| 12 | LIME 0.2 returns the regression intercept as a dict, which crashed the explanation step. | Handled both formats, and verified the LIME output in the dashboard smoke test. |
| 13 | Linear statistics (skew, IQR outliers) reported nonsense for wind direction in the EDA. | The EDA treats wind direction as circular (circular mean, resultant length, sector frequencies). |
| 14 | Hourly data-drift *warnings* could open a GitHub issue every hour. | Issues are opened only for retrain events. Warnings go to the Actions annotation and webhook. |
| 15 | **Hopsworks could not be used from GitHub Actions.** The free plan creates projects on Hopsable (eu.hopsable.com). Login worked, but its namenode, datanode and query-service endpoints are private cluster addresses (10.120.x.x), so every insert failed with `Connection to HopsFS failed`. Projects on the open Hopsworks cloud (eu-west), whose endpoints are public, require the paid plan. | With the programme's approval, the feature store and model registry moved to **Hugging Face Hub** (free, HTTPS only): a dataset repo holds every feature group as monthly parquet partitions with upsert-by-key, one commit per pipeline step and conflict-retry; a model repo holds versioned champions, `registry.json` and a model card. The storage layer kept its interface, so no pipeline or agent code changed, and the Hopsworks backend is still available. On the way, two Hopsworks client issues were fixed: an empty `HOPSWORKS_HOST` secret overrode the default host, and Hopsable names the feature store differently from `<project>_featurestore`. |
| 16 | AQICN's geo feed returns the *nearest* station, and for Karachi that was **SAC ISRO Bopal, Ahmedabad** (about 590 km away). One such reading reached `raw_observations` and was fused into one hour's features. | `sources/aqicn.py` now uses a station only within `AQICN_MAX_DISTANCE_KM` (default 50 km). Otherwise it searches the stations in a box around the city (`map/bounds`) and, if none is close enough, skips AQICN for that hour with a warning, and the other sources cover it. The distant reading was deleted from the feature store, and the hourly 96 h re-fusion rebuilt that hour. Covered by `tests/test_sources.py`. |
| 17 | Groq retired `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` from self-serve access. Every live LLM call returned *HTTP 404 model_not_found*, so all alerts and reports were published from the templates. The fallback worked as designed, but the LLM path was never used. | The defaults are now Groq's production models `openai/gpt-oss-120b` → `openai/gpt-oss-20b` (with `reasoning_effort: low` and token headroom for these reasoning models). On *model not found* the client lists Groq's available models once, puts the best text models in place of the retired one and skips it for the rest of the process. Covered by `tests/test_llm.py`. |
| 18 | After the model switch, `gpt-oss-120b` wrote its report headline in markdown bold (`**HEADLINE: …**`), which the report validator rejected, so the chain fell through to `gpt-oss-20b`. It also used narrow no-break spaces and non-breaking hyphens. | `clean_llm_text` normalises LLM output before validation and parsing: a markdown-wrapped headline becomes a plain `HEADLINE:` line, and special spaces and hyphens become plain ones. Covered by `test_report_validator_accepts_markdown_headline`. |
| 19 | In the hourly runs OpenWeather's 5-day *air-pollution history* request timed out (3 × 30 s), and because the client fetched everything in one step, the current weather and current pollution, which do respond, were lost too. | The three OpenWeather requests are now independent: a failing one is logged and the others are still used. Hourly runs fetch only the last 6 h of history (older hours are already in the store), with a 20 s timeout, and the backfill requests history in 30-day chunks, skipping a chunk that times out instead of losing all of it. Covered by `test_openweather_keeps_current_data_when_history_times_out`. |

## 9. Limitations and next steps

* The models learn from about 13 months of one location. The monsoon season appears once in training, so rain skill is uncertain until more seasons accumulate. Daily retraining and champion/challenger handle this incrementally.
* Karachi's only AQICN station was offline during the live runs. When it reports again, its station AQI is likely to be higher than CAMS model AQI; averaging the sources would then give a mild level shift, which the Drift Agent is designed to surface. Bias-correcting CAMS against the station once enough live overlap exists would remove it.
* Forecast intervals come from validation residual quantiles and are not conditional on the weather regime. Quantile regression would be a natural upgrade.
* GitHub disables scheduled workflows after 60 days without repository activity in public repos. A commit (or re-enabling the workflow) restarts them.

## 10. How to reproduce

See [README.md](README.md) §4 for the full setup (API keys, GitHub secrets, one-off backfill workflow, Streamlit deployment). Offline, everything runs with a local feature store: `python main.py backfill && python main.py train && python main.py agents --mode daily && streamlit run dashboard/app.py`. Tests: `python -m pytest -q tests` (27 tests, offline; the end-to-end test runs on both the local store and a fake Hugging Face Hub).
