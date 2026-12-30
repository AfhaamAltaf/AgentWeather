# AgentWeather

Forecasts air quality, temperature, precipitation, humidity, UV index and wind for the next 24 hours,
with an automated ML pipeline and a four-agent LangGraph layer.

**Live dashboard:** [ADD YOUR STREAMLIT URL]  |  **Report:** [docs/REPORT.md](docs/REPORT.md)

```
Open-Meteo ─┐                                                   ┌─> Hopsworks logs and forecasts ─> Streamlit
OpenWeather ┼─> fuse ─> impute ─> features ─> Hopsworks ─> Forecast ─> Alert ─> Report ─> Drift
AQICN ──────┘                                    │                  (LangGraph, hourly)        │
                                                 └─> daily training ─> Model Registry <─ extra training on drift
```

| Part | Where |
|---|---|
| Data sources | `agentweather/sources.py` |
| Fusion, imputation, features, targets | `agentweather/features.py` |
| AQI calculation | `agentweather/aqi.py` |
| Naive, Ridge, Random Forest, SARIMAX, LSTM | `agentweather/models.py` |
| Training, comparison, promotion, SHAP | `agentweather/train.py` |
| Agents | `agentweather/agents/graph.py`, `rules.py`, `llm.py` |
| Drift maths | `agentweather/drift.py` |
| Feature Store and Model Registry | `agentweather/store.py` |
| Dashboard | `dashboard.py` |
| Automation | `.github/workflows/` |

## Try it without any keys (simulated data)

```
pip install -r requirements-pipeline.txt
```
Set `SIMULATE=1` (PowerShell: `$env:SIMULATE="1"`, Mac/Linux: `export SIMULATE=1`), then:
```
python scripts/backfill.py
python scripts/train.py
python scripts/hourly.py
streamlit run dashboard.py
```
Tests: `python -m pytest -q`

For the real system, follow [docs/GUIDE.md](docs/GUIDE.md).

Weather data by Open-Meteo.com and CAMS, OpenWeather, and the World Air Quality Index project.
