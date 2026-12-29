# AgentWeather – Project Report

**City:** Karachi, Pakistan (24.86° N, 67.00° E, UTC+5) · **Forecast horizon:** 24 hours · **Metrics:** AQI, temperature, precipitation (mm and rain probability), humidity, UV Index, wind (speed and direction)

**Repository:** this repo · **Dashboard:** [https://agentweather-nraextuzmdhebsbmwcmnps.streamlit.app/](https://agentweather-nraextuzmdhebsbmwcmnps.streamlit.app/) · **Run reproduced:** 23 December 2026

All figures in this report come from an end-to-end run of the code in this repository: backfill → EDA → training → agent runs → agent evaluation. They can be regenerated with `python main.py backfill && python main.py eda && python main.py train && python main.py agents --mode daily && python main.py evaluate-agents`. The local run used the offline parquet backend. In production the same code writes to the Hugging Face Hub feature store and model registry (see issue 15). The LLM key was not configured for the local run, so the numbers below exercise the fallback path. §7.3 explains how the LLM path was verified.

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
| **AQICN** | `/feed/geo:lat;lon/` | station US-EPA AQI, t, h, p, wind | none (no history API) | live ground-station AQI |
| **Open-Meteo** (keyless) | ERA5 archive, forecast API (recent past), CAMS air-quality API | all weather variables, `us_aqi`, pollutants, **UV index** | years | long history for the backfill; UV index; gap-healing each hour |

Notes:
* **AQI scale.** OpenWeather's own AQI is a 1–5 index. Its concentrations are converted to the **US EPA AQI** in `aqi.py`, using the 2024 PM2.5 breakpoints and EPA averaging periods (24 h PM, 8 h O₃/CO, 1 h NO₂/SO₂). All AQI values are therefore on one 0–500 scale, comparable with AQICN and Open-Meteo `us_aqi`.
* **UV index.** It is not in OpenWeather's free endpoints, so it comes from the CAMS-based Open-Meteo air-quality API, which has history. That keeps training and serving consistent.
* **Rain probability.** It is not an observable quantity. The target is the observed rain occurrence 24 h ahead (`precipitation ≥ 0.1 mm/h`), and the models' outputs, clipped to [0, 1], are the probability. Its RMSE is therefore √Brier score.
* **Stale data.** AQICN readings older than 3 hours are treated as missing, which handles sensor or station outages.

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

### 5.3 Results (validation, 02 Dec 2026 – 23 Dec 2026, 504 hourly targets per metric)

**RMSE** (lower is better; the best model per metric is in bold):

| metric | naive | sarimax | ridge | random_forest | lstm |
|---|---|---|---|---|---|
| aqi | 29.358 | 25.713 | **19.870** | 22.480 | 24.687 |
| temperature | 1.652 | 1.580 | **1.560** | 1.621 | 1.670 |
| precipitation | 0.027 | **0.021** | 0.023 | 0.048 | 0.024 |
| rain_probability | 0.189 | **0.141** | 0.142 | 0.143 | 0.175 |
| humidity | 18.030 | 16.356 | 15.949 | **15.787** | 16.605 |
| uv_index | 0.230 | 0.208 | 0.244 | **0.200** | 0.232 |
| wind_speed | 0.918 | 0.717 | 0.789 | **0.698** | 0.867 |
| wind_direction | 71.390 | **55.575** | 63.661 | 58.227 | 70.874 |

**R²:**

| metric | naive | sarimax | ridge | random_forest | lstm |
|---|---|---|---|---|---|
| aqi | 0.023 | 0.251 | **0.553** | 0.427 | 0.309 |
| temperature | 0.775 | 0.794 | **0.799** | 0.783 | 0.770 |
| precipitation | -0.929 | **-0.172** | -0.488 | -5.319 | -0.542 |
| rain_probability | -0.836 | **-0.020** | -0.038 | -0.048 | -0.580 |
| humidity | 0.228 | 0.364 | 0.396 | **0.408** | 0.345 |
| uv_index | 0.979 | 0.983 | 0.977 | **0.984** | 0.979 |
| wind_speed | -0.590 | 0.029 | -0.173 | **0.080** | -0.420 |
| wind_direction | 0.146 | **0.482** | 0.321 | 0.432 | 0.158 |

**Deployed champions and skill over the naive baseline:**

| metric | deployed model | val RMSE | val MAE | val R² | naive RMSE | skill vs naive |
|---|---|---|---|---|---|---|
| aqi | ridge (v1) | 19.870 | 15.676 | 0.553 | 29.358 | +32.3% |
| temperature | ridge (v1) | 1.560 | 1.171 | 0.799 | 1.652 | +5.6% |
| precipitation | sarimax (v1) | 0.021 | 0.005 | -0.172 | 0.027 | +22.1% |
| rain_probability | sarimax (v1) | 0.141 | 0.032 | -0.020 | 0.189 | +25.5% |
| humidity | random_forest (v1) | 15.787 | 12.686 | 0.408 | 18.030 | +12.4% |
| uv_index | random_forest (v1) | 0.200 | 0.080 | 0.984 | 0.230 | +13.0% |
| wind_speed | random_forest (v1) | 0.698 | 0.554 | 0.080 | 0.918 | +23.9% |
| wind_direction | sarimax (v1) | 55.575 | 42.944 | 0.482 | 71.390 | +22.2% |

Observations:
* The deployed champion beats the naive 24-hour-persistence baseline on **8 of 8** metrics.
* **Ridge** and **Random Forest** dominate the smooth, regime-driven metrics (AQI, temperature, humidity, wind speed, UV): the engineered rolling and lag features carry most of the signal. **SARIMAX** wins where the daily cycle dominates and features add little (wind direction, precipitation/rain occurrence).
* The **LSTM** is competitive with naive but not the best. The data set (about 9 k hourly rows from one location) is small for a sequence model, and the tabular models already see the history through lag features. Switching the LSTM to residual learning (§8) cut its AQI RMSE from 28.3 to 24.7.
* **Precipitation R² is negative for every model.** The validation window is the Karachi dry season (December), with almost no rain, so the variance in R²'s denominator is close to zero. RMSE/MAE are the meaningful scores here, and the models' near-zero forecasts are correct. In the monsoon (July–September) these scores will change. The daily retraining and the champion/challenger rule adapt automatically.

### 5.4 Explainability

* **SHAP.** TreeExplainer on the Random Forest and LinearExplainer on Ridge for every target. The dashboard shows mean |SHAP| bar charts and a beeswarm. Static plots are in `reports/shap/`.
* **LIME.** Explains the Random Forest's forecast for the most recent row: *why tomorrow looks the way it does*.
* Findings: the strongest Random Forest drivers are aqi → pm2_5_rmean6, doy_cos, pm2_5; temperature → heat_index, temperature, temperature_lag24; humidity → humidity, humidity_rmean3, humidity_lag1; uv_index → uv_index, uv_index_lag24, hour_cos; wind_speed → wind_speed, doy_cos, wind_speed_rmean3. Same-hour values and 24 h rolling means dominate, which matches the strong daily persistence found in the EDA, while calendar and cyclic features carry the seasonal level.

## 6. Agentic layer

One LangGraph `StateGraph`:

`START → load_ledger → forecast → alert → [report if due] → drift → save_ledger → END`

The shared state (last alert signature, last report time, last retrain request, models used, run count) is restored from the Forecast Ledger (`ledger_runs`) at the start of every run and saved at the end. That is how the agents remember, between hourly runs, whether an alert is *new* or a report is *due*. Every agent decision is written to `agent_decisions`: 46 decisions in the reproduced runs.

| Agent | What it does |
|---|---|
| **Forecast** | Loads 58 days of features and each metric's champion from the registry, and forecasts the next 24 h (8 metrics × 24 h = 192 rows per run) with 80 % intervals from validation residuals. Writes to the **Forecast Ledger**. Falls back to naive if a model is missing or fails, and warns if the features are stale (> 3 h). |
| **Alert** | Applies **fixed rules** (13 rule families covering all six metrics, from EPA, NWS, WMO, WHO and Beaufort thresholds, plus a Karachi-specific *hot land wind cuts off the sea breeze* rule on wind direction) and writes alerts for the **general public, sensitive groups and outdoor workers**. The LLM only rewrites the detected hazards into bulletins. Its JSON must cover all three audiences and carry the correct severity word, or the agent falls back to rule-based template text. |
| **Weather Report** | Writes one news-style report (headline, dateline, 3 paragraphs) from the forecasts and alerts. It runs **daily** (first run after 07:00 local, or when the last report is older than 24 h) and **immediately after a new alert**. The validator requires a headline, 120–450 words, the city, and the real forecast high or peak AQI (a guard against hallucination). Otherwise it falls back to a deterministic template report. |
| **Drift** | **Data drift**: compares live features (last 7 days) with *seasonally matched* training features using PSI, KS and mean shift, against per-feature thresholds calibrated on clean history. **Model drift**: compares recent forecast MAE (ledger joined with observations, last 72 h) with the champion's validation MAE. It logs every score, logs threshold crossings in `drift_log`, alerts the team (Actions annotation, optional webhook, GitHub issue on retrain) and **triggers training** via `workflow_dispatch`. Retraining needs model drift, three or more drifting metrics, or a severe shift, with a 12 h cooldown. |

**LLM fallbacks.** Groq `llama-3.3-70b-versatile` → Groq `llama-3.1-8b-instant` → optional second OpenAI-compatible provider → deterministic template. A failure is any of: timeout, HTTP error, 429, malformed or invalid output, or a missing key. Each failure moves to the next link and is logged to `agent_call_log` and `agent_failure_log` with `next_action`.

## 7. Agent performance

Generated by `main.py evaluate-agents` → [`reports/agent_performance.md`](reports/agent_performance.md) and the `agent_evaluation` feature group (shown on the dashboard).

### 7.1 Alert quality

The Alert Agent's rules were applied hour by hour to the champion models' validation forecasts and to what was actually observed:

| item | value |
|---|---|
| aqi >= 101 (USG) | F1 0.79 · precision 0.73 · recall 0.86 · 268 hazard hours |
| aqi >= 151 (unhealthy) | F1 0.41 · precision 0.74 · recall 0.29 · 97 hazard hours |
| heat index >= 32 °C | hazard did not occur and was not alerted (no false alarms) |
| heat index >= 41 °C | hazard did not occur and was not alerted (no false alarms) |
| temperature >= 40 °C | hazard did not occur and was not alerted (no false alarms) |
| rain >= 2.5 mm/h | hazard did not occur and was not alerted (no false alarms) |
| rain likely (p >= 70%) vs rain observed | missed: 10 hazard hours, 0 alerted (recall 0.00) |
| humidity >= 90% & T >= 28 °C | hazard did not occur and was not alerted (no false alarms) |
| humidity <= 20% | hazard did not occur and was not alerted (no false alarms) |
| UV >= 6 | hazard did not occur and was not alerted (no false alarms) |
| UV >= 8 | hazard did not occur and was not alerted (no false alarms) |
| wind >= 10.8 m/s | hazard did not occur and was not alerted (no false alarms) |
| ALL RULES (micro-average) | F1 0.71 · precision 0.73 · recall 0.69 · 375 hazard hours |
| live: agent runs | 3 |
| live: share of runs with an alert | 1.00 |
| live: bulletins written by LLM (share) | 0.00 |

Across all rules (micro-average) the alerts reach **precision 0.73, recall 0.69, F1 0.71**. In the December validation window the dominant hazard was winter smog: the *unhealthy for sensitive groups* AQI alert is reliable (F1 ≈ 0.8), while the *unhealthy* (AQI ≥ 151) level has good precision but low recall, because the champion under-forecasts the sharpest AQI peaks (regression to the mean). Heat, UV ≥ 6, heavy-rain, humidity and wind hazards neither occurred nor were falsely alerted. Light rain fell in 10 hours on 5 days, but no hour reached a forecast rain probability of 70 %, so the *rain likely* advisory missed them: rain is rare (≈ 6 % of hours) and the models' probabilities stay low in the dry season. Two remedies are documented: alerting on a lower forecast threshold (e.g. AQI ≥ 140, rain probability ≥ 40 %) trades precision for recall, and the monsoon months will give the rain models far more positive examples.

### 7.2 Drift detection

| item | value |
|---|---|
| data drift: calibrated thresholds (PSI, \|z\|) per feature | aqi (6.41, 1.58), temperature (1.75, 0.99), precipitation (0.49, 0.63), humidity (2.34, 1.19), uv_index (0.25, 0.5), wind_speed (2.47, 1.25), wind_dir_sin (2.28, 1.23), wind_dir_cos (1.57, 1.22), pm2_5 (2.86, 1.12), pressure (5.95, 2.49) |
| data drift: false-alarm rate (clean weeks, any of 10 features) | 0.20 |
| data drift: false-alarm rate (per feature) | 0.02 |
| data drift: detection rate, +1σ shift in aqi | 0.60 |
| data drift: detection rate, +2σ shift in aqi | 0.90 |
| data drift: detection rate, +1σ shift in temperature | 1.00 |
| data drift: detection rate, +2σ shift in temperature | 1.00 |
| data drift: detection rate, +1σ shift in humidity | 0.62 |
| data drift: detection rate, +2σ shift in humidity | 0.90 |
| data drift: detection rate, +1σ shift in wind_speed | 0.40 |
| data drift: detection rate, +2σ shift in wind_speed | 0.97 |
| model drift: false-alarm rate (clean 72 h windows) | 0.11 |
| model drift: detection rate (+2×RMSE forecast bias) | 0.82 |
| live: drift events logged | 0 |

With calibrated thresholds, a clean week trips a given feature only **2.2 %** of the time, and a week raises *any* data-drift event 20 % of the time. Because retraining requires model drift, three or more drifting metrics, or a severe shift, data drift alone rarely triggers training. Injected shifts of +2σ are detected 90–100 % of the time; +1σ shifts are harder for volatile features like AQI and wind, whose natural week-to-week swings are themselves about 1.5σ. Model drift raises a false alarm in 11 % of clean 72 h windows and catches a forecast bias of 2×RMSE in 82 % of windows.

### 7.3 LLM call failures

| item | value |
|---|---|
| total LLM calls | 4 |
| success rate | 0.00 |
| failed calls (failure log) | 4 |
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

In the reproduced runs no LLM key was configured, so all 4 calls were logged as failures (`missing_api_key`) and every bulletin and report was published from the deterministic templates. The system never went without output, which is exactly the fallback behaviour required. The **fault-injection test** drives the real `LLMClient` through timeouts, HTTP 429, HTTP 503, invalid output and a primary outage. Every case either recovers on the secondary model or falls back to the template, and every attempt is logged (score 1.00 = behaved as specified). `test_llm_success_path_through_alert_and_report_agents` verifies that valid LLM output is parsed, validated and stored. Once `GROQ_API_KEY` is set, the dashboard's *LLM call log* and *Failed agent calls* panels and this evaluation (rerun daily by the training workflow) report live success rates and latencies.

## 8. Issues encountered and fixes

| # | Issue | Fix |
|---|---|---|
| 1 | OpenWeather's free plan has no weather history, and AQICN has no history at all, so the backfill had no long training history from those two. | Added **Open-Meteo** (ERA5 + CAMS, keyless) as the history source. OpenWeather Air Pollution history is used for pollutants. AQICN joins from the first live hour. The fusion averages whatever is available. |
| 2 | OpenWeather AQI is on a 1–5 scale, incompatible with AQICN and Open-Meteo. | Implemented the US EPA AQI from concentrations (2024 breakpoints, EPA averaging windows) in `aqi.py`, unit-tested at the breakpoints. |
| 3 | The ERA5 archive lags about 5 days, so recent days were missing from the archive. | `fetch_weather` uses the archive for older dates and the forecast API's recent-past data for the last 10 days. Future rows are always dropped so forecasts are never stored as observations. |
| 4 | GitHub's hourly cron is best-effort (runs are delayed or skipped), which leaves holes in the feature store. | Each hourly run re-fetches and **re-fuses the last 96 h** and upserts by primary key, so skipped hours heal on the next run. The imputation handles the rest. |
| 5 | Writing every insert separately is slow (one Hopsworks job or one Hugging Face commit per row batch), and later steps of a run need data that earlier steps wrote. | `store.py` **buffers writes per feature group** and flushes once per pipeline step (one commit per step on Hugging Face), and merges the run's own writes into reads (read-your-writes). |
| 6 | Statsmodels returns time-invariant state-space matrices as 2-D arrays, which broke the vectorised SARIMAX forecast. | Handled both shapes. A unit test asserts equality with `get_forecast(24)`. |
| 7 | The first LSTM was worse than naive (temperature RMSE 2.41 vs 1.65). | Switched to **residual learning** (predict y(t+24) − y(t)), lowered the learning rate, increased patience. AQI RMSE 28.3 → 24.7, and the LSTM now beats naive on most metrics. |
| 8 | Data drift against the last 30 days flagged temperature (PSI 0.94) simply because December is colder: a retraining storm. | **Seasonally matched reference**: training rows within ±21 days of year of the live week. Temperature PSI fell to 0.31 with nearly equal means. |
| 9 | PSI on one week of autocorrelated hourly data is still noisy: 46 % of features on clean weeks crossed PSI 0.25 with z 0.5, and 100 % of weeks raised some alarm. | **Effect-size guard** (PSI *and* mean shift) plus **per-feature thresholds calibrated** at training time to the 95th percentile of clean historical weeks. The per-feature false-alarm rate fell to 2.2 %. A 12 h retrain cooldown and a "≥ 3 metrics or severe" rule prevent storms. |
| 10 | Model-drift ratios exploded for metrics with near-zero validation error (dry-season rain). | **MAE floors** per metric (e.g. 0.1 mm for precipitation, 10° for wind direction). |
| 11 | A drift retrain run inside the hourly workflow would hold its concurrency slot and delay the next ingestion. | The Drift Agent **dispatches** the training workflow through the GitHub API (allowed for `GITHUB_TOKEN`). An in-run `retrain` job remains as the fallback. |
| 12 | LIME 0.2 returns the regression intercept as a dict, which crashed the explanation step. | Handled both formats, and verified the LIME output in the dashboard smoke test. |
| 13 | Linear statistics (skew, IQR outliers) reported nonsense for wind direction in the EDA. | The EDA treats wind direction as circular (circular mean, resultant length, sector frequencies). |
| 14 | Hourly data-drift *warnings* could open a GitHub issue every hour. | Issues are opened only for retrain events. Warnings go to the Actions annotation and webhook. |
| 15 | **Hopsworks could not be used from GitHub Actions.** The free plan creates projects on Hopsable (eu.hopsable.com). Login worked, but its namenode, datanode and query-service endpoints are private cluster addresses (10.120.x.x), so every insert failed with `Connection to HopsFS failed`. Projects on the open Hopsworks cloud (eu-west), whose endpoints are public, require the paid plan. | With the programme's approval, the feature store and model registry moved to **Hugging Face Hub** (free, HTTPS only): a dataset repo holds every feature group as monthly parquet partitions with upsert-by-key, one commit per pipeline step and conflict-retry; a model repo holds versioned champions, `registry.json` and a model card. The storage layer kept its interface, so no pipeline or agent code changed, and the Hopsworks backend is still available. On the way, two Hopsworks client issues were fixed: an empty `HOPSWORKS_HOST` secret overrode the default host, and Hopsable names the feature store differently from `<project>_featurestore`. |

## 9. Limitations and next steps

* The models learn from about 13 months of one location. The monsoon season appears once in training, so rain skill is uncertain until more seasons accumulate. Daily retraining and champion/challenger handle this incrementally.
* AQICN's station AQI is often higher than CAMS model AQI in Karachi. Averaging the sources gives a mild level shift once AQICN joins live, which the Drift Agent is designed to surface. Bias-correcting CAMS against the station once enough live overlap exists would remove it.
* Forecast intervals come from validation residual quantiles and are not conditional on the weather regime. Quantile regression would be a natural upgrade.
* GitHub disables scheduled workflows after 60 days without repository activity in public repos. A commit (or re-enabling the workflow) restarts them.

## 10. How to reproduce

See [README.md](README.md) §4 for the full setup (API keys, GitHub secrets, one-off backfill workflow, Streamlit deployment). Offline, everything runs with a local feature store: `python main.py backfill && python main.py train && python main.py agents --mode daily && streamlit run dashboard/app.py`. Tests: `python -m pytest -q tests` (18 tests, offline; the end-to-end test runs on both the local store and a fake Hugging Face Hub).
