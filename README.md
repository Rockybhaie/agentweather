# 🌦️ AgentWeather

**24-hour forecasts of six weather and air-quality metrics for Karachi, with an agentic layer that writes alerts and news-style reports and watches for drift. It runs on a fully managed, serverless stack.**

| | |
|---|---|
| **Metrics forecast** | AQI · temperature (°C) · precipitation (mm and rain probability) · humidity (%) · UV Index · wind (speed and direction) |
| **Stack** | Python · scikit-learn · PyTorch · statsmodels SARIMAX · Hopsworks Feature Store and Model Registry · LangGraph · Groq LLM API · GitHub Actions · Streamlit · OpenWeather + AQICN (+ Open-Meteo) · SHAP + LIME |
| **Dashboard** | `<add your Streamlit Community Cloud URL here after deploying – see §5>` |
| **Report** | [REPORT.md](REPORT.md) covers data sources, imputation, model choices, issues and fixes, and agent performance |

---

## 1. Architecture

```mermaid
flowchart LR
  subgraph Sources
    OW[OpenWeather<br/>weather + air pollution]
    AQ[AQICN<br/>station AQI]
    OM[Open-Meteo<br/>ERA5 + CAMS history, UV]
  end
  subgraph GHA_H[GitHub Actions – hourly]
    FP[Feature pipeline<br/>fuse · impute · engineer]
    AG[LangGraph agents]
  end
  subgraph GHA_D[GitHub Actions – daily / on drift]
    TP[Training pipeline<br/>naive · SARIMAX · Ridge · RF · LSTM]
  end
  subgraph HW[Hopsworks]
    FS[(Feature Store<br/>features · targets · raw<br/>Forecast Ledger · logs)]
    MR[(Model Registry<br/>one champion per metric)]
  end
  OW & AQ & OM --> FP --> FS
  FS --> TP --> MR
  FS & MR --> AG --> FS
  AG -- drift --> TP
  FS --> DB[Streamlit dashboard]
```

**The agent graph** (one LangGraph `StateGraph`, state persisted in the Forecast Ledger between runs):

```
START → load_ledger → Forecast Agent → Alert Agent ─(report due or new alert?)→ Weather Report Agent → Drift Agent → save_ledger → END
                                                   └──────────────(no)───────────────────────────────┘
```

## 2. Requirement traceability

| Requirement | Where it is implemented |
|---|---|
| Fetch weather and pollutants from OpenWeather and AQICN | [`sources/openweather.py`](agentweather/sources/openweather.py), [`sources/aqicn.py`](agentweather/sources/aqicn.py), plus [`sources/openmeteo.py`](agentweather/sources/openmeteo.py) for keyless history and UV |
| Fuse and time-align into one record per timestamp | [`fusion.py`](agentweather/fusion.py) `fuse_sources`: hourly flooring, averaging of the available sources (circular mean for wind), per-source raw rows kept in `raw_observations` |
| Impute API or sensor gaps with a documented strategy | [`fusion.py`](agentweather/fusion.py) `impute` and REPORT §3: interpolation ≤ 3 h → same hour yesterday ≤ 48 h → hour-of-day climatology; flags `n_imputed` and `long_gap` |
| Time features (hour, day, month) and derived features (rate of change, rolling averages) | [`features.py`](agentweather/features.py): calendar and cyclic features, lags, 1/3/24 h differences, rolling mean/std/max, heat index |
| Store features and raw observations in Hopsworks | [`store.py`](agentweather/store.py) → `weather_features`, `raw_observations`, `weather_targets` |
| Run the pipeline every hour | [`.github/workflows/hourly_pipeline.yml`](.github/workflows/hourly_pipeline.yml) (`main.py ingest`) |
| Backfill with the same pipeline; 24 h-shifted targets; newest 24 h for forecasting only | [`pipelines/backfill.py`](agentweather/pipelines/backfill.py) → `features.process_raw` (same code as hourly), `make_targets`, test `test_targets_are_observations_24h_ahead` |
| Fetch features and targets from the Feature Store | [`training_pipeline.load_training_frame`](agentweather/pipelines/training_pipeline.py) |
| ≥ 3 model families: SARIMAX, Ridge/RF, LSTM | [`models/`](agentweather/models): `SarimaxForecaster`, `RidgeForecaster`, `RandomForestForecaster`, `LSTMForecaster` (PyTorch) |
| Time-based train/validation split | `time_split`: last 21 days are validation, with a 24 h gap |
| Compare against the naive baseline (value 24 h ago) | `NaiveForecaster`; `skill_vs_naive` and `beats_naive` in `model_evaluations` |
| RMSE, MAE, R² per metric | [`evaluation.score`](agentweather/evaluation.py) (angular errors for wind direction) |
| Model Registry; replace only when better on validation | [`registry.py`](agentweather/registry.py) and the champion/challenger block in `training_pipeline.run`: the incumbent is re-scored on the same validation window |
| Train daily and when the Drift Agent asks | [`training_pipeline.yml`](.github/workflows/training_pipeline.yml) (cron, `workflow_dispatch`, `workflow_call`); `drift_agent.trigger_training` |
| Four agents as nodes of one LangGraph graph sharing state via the Forecast Ledger | [`agents/graph.py`](agentweather/agents/graph.py) (`load_ledger` / `save_ledger` ↔ `ledger_runs`) |
| Forecast Agent | [`agents/forecast_agent.py`](agentweather/agents/forecast_agent.py): latest features + champion models → 24 h forecast → `forecast_ledger` |
| Alert Agent (fixed rules, three audiences) | [`agents/rules.py`](agentweather/agents/rules.py) and [`agents/alert_agent.py`](agentweather/agents/alert_agent.py) |
| Weather Report Agent (daily and after a new alert) | [`agents/report_agent.py`](agentweather/agents/report_agent.py) `report_due` |
| Drift Agent: data and model drift, team alert, retrain trigger | [`agents/drift_agent.py`](agentweather/agents/drift_agent.py) |
| LLM with proper fallbacks | [`agents/llm.py`](agentweather/agents/llm.py): Groq 70B → Groq 8B → optional second provider → deterministic template; output validators |
| Forecast Ledger, agent call log, failure log, drift log, all in the Feature Store | `forecast_ledger`, `agent_call_log`, `agent_failure_log`, `drift_log` (+ `agent_decisions`, `drift_metrics`, `alerts`, `weather_reports`, `ledger_runs`) |
| Log every agent decision | `agents/state.decide` → `agent_decisions` |
| GitHub Actions: hourly features, daily and drift training | `hourly_pipeline.yml`, `training_pipeline.yml`, `backfill.yml`, `ci.yml` |
| Dashboard: forecasts, report, agent activity and alerts, EDA, SHAP/LIME, drift, failed calls | [`dashboard/app.py`](dashboard/app.py) (5 tabs) |
| Thorough EDA before modelling | [`agentweather/eda.py`](agentweather/eda.py) → [`reports/eda/EDA.md`](reports/eda/EDA.md); live EDA tab |
| SHAP or LIME | [`explain.py`](agentweather/explain.py): SHAP (Tree + Linear) and LIME |
| Hazard alerts across all metrics | 13 rule families covering AQI, heat and cold, rain intensity, accumulation and probability, humidity, UV, wind speed and direction |

## 3. Repository layout

```
agentweather/
  config.py            settings, metrics, feature-group catalogue (env-overridable)
  sources/             OpenWeather, AQICN, Open-Meteo clients
  aqi.py               US-EPA AQI from concentrations
  fusion.py            source fusion + imputation
  features.py          feature engineering + 24 h targets (shared by backfill and hourly)
  store.py             Hopsworks Feature Store (or local parquet fallback)
  registry.py          Hopsworks Model Registry (or local fallback)
  models/              naive, SARIMAX, Ridge, Random Forest, LSTM
  evaluation.py        RMSE / MAE / R², frame assembly
  explain.py           SHAP + LIME
  drift.py             PSI, KS, seasonal reference, threshold calibration
  pipelines/           feature_pipeline (hourly), backfill, training_pipeline
  agents/              graph, forecast/alert/report/drift agents, rules, LLM client, state
  eda.py               pre-modelling EDA report
  agent_evaluation.py  alert quality, drift detection, LLM failure evaluation
dashboard/app.py       Streamlit dashboard (+ its own light requirements.txt)
main.py                CLI: backfill | ingest | train | agents | hourly | eda | evaluate-agents
reports/               EDA report and figures, agent performance report
tests/                 unit + end-to-end tests (no network, no keys)
.github/workflows/     hourly, training, backfill, CI
```

## 4. Setup

### 4.1 Free accounts and keys

| Service | What to do | Secret name |
|---|---|---|
| [OpenWeather](https://openweathermap.org/api) | Sign up → *API keys*. The free plan covers current weather and Air Pollution (incl. history). New keys can take up to 2 h to activate. | `OPENWEATHER_API_KEY` |
| [AQICN](https://aqicn.org/data-platform/token/) | Request a token by email. | `AQICN_TOKEN` |
| [Hopsworks](https://www.hopsworks.ai/) | Create a free project → *Account settings → API keys* → new key with all scopes. | `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` (project name), optional `HOPSWORKS_HOST` |
| [Groq](https://console.groq.com/keys) | Create an API key (free tier). | `GROQ_API_KEY` |
| Slack/Discord webhook (optional) | Incoming-webhook URL for drift alerts. | `TEAM_WEBHOOK_URL` |

Open-Meteo needs no key.

### 4.2 GitHub

1. Push this repository to GitHub. A public repository gets unlimited Actions minutes, which the hourly schedule needs.
2. *Settings → Secrets and variables → Actions → New repository secret*: add every secret above.
3. Optional *Variables* to change the city: `CITY_NAME`, `CITY_LAT`, `CITY_LON`, `CITY_TZ` (defaults: Karachi).
4. *Settings → Actions → General → Workflow permissions*: select **Read and write permissions**. The Drift Agent uses this to dispatch training and open drift issues.
5. *Actions → "Historical backfill (run once)" → Run workflow*. It backfills about 400 days, trains the first champions and runs the agents once.
6. From then on, the **hourly** and **daily training** schedules run on their own. You can also run them manually from the Actions tab.

### 4.3 Local development

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env                                      # fill in keys (or leave Hopsworks empty → local store)

python main.py backfill --days 400   # historical features + targets
python main.py eda                   # EDA report → reports/eda/
python main.py train                 # train, evaluate, register champions, SHAP/LIME
python main.py agents --mode daily   # forecast → alerts → report → drift
python main.py hourly                # what the hourly workflow does (ingest + agents)
python main.py evaluate-agents       # alert quality / drift detection / LLM failures
streamlit run dashboard/app.py       # dashboard
python -m pytest -q tests            # tests (offline)
```

Without `HOPSWORKS_API_KEY`, the same code uses a local parquet feature store (`data/store`) and registry (`artifacts/registry`). Everything still runs offline.

## 5. Deploy the dashboard (Streamlit Community Cloud)

1. Go to <https://share.streamlit.io> → **Create app** → pick this repository and branch `main`.
2. **Main file path:** `dashboard/app.py`. *Advanced settings* → Python **3.11**.
3. **Secrets** (TOML):
   ```toml
   HOPSWORKS_API_KEY = "..."
   HOPSWORKS_PROJECT = "..."
   # HOPSWORKS_HOST = "..."   # only if you use a non-default Hopsworks host
   ```
4. Deploy, then paste the public URL into the table at the top of this README and into REPORT.md.

## 6. Feature groups (Hopsworks)

| Group | Content |
|---|---|
| `raw_observations` | raw hourly readings per source |
| `weather_features` | fused, imputed, engineered features (140 model features + wind direction and data-quality flags) |
| `weather_targets` | observations shifted 24 h ahead |
| `forecast_ledger` | **Forecast Ledger**: every forecast (run, time, metric, value, interval, model) |
| `ledger_runs` | one row per agent run plus the shared LangGraph state |
| `alerts`, `weather_reports` | Alert Agent and Weather Report Agent output |
| `agent_call_log`, `agent_failure_log` | every LLM call (prompt, response, latency, status) and every failure |
| `agent_decisions` | every agent decision |
| `drift_log`, `drift_metrics`, `drift_reference` | drift events, every drift score, training reference and calibrated thresholds |
| `model_evaluations`, `training_runs`, `validation_predictions` | model comparison, champion/challenger decisions, champion validation forecasts |
| `shap_importance`, `shap_samples`, `lime_explanations` | explainability |
| `agent_evaluation` | agent performance evaluation |
