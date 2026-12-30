# AgentWeather: project report

Author: [FILL]  |  City: Karachi  |  Dashboard: [FILL]  |  Live since: [FILL]

*Replace every [FILL]. The method text describes the code as supplied: change it if you change the code, and put it in your own words.*

## 1. Summary
[FILL: 4 or 5 sentences. What it does, best result, weakest result, one lesson.]

## 2. Data sources
| Source | Used for | History |
|---|---|---|
| Open-Meteo | Weather, UV, backup pollutants (main weather source) | Historical-forecast archive |
| OpenWeather | Pollutants (main), current weather (backup) | Pollution only, on the free plan |
| AQICN | Live station AQI, stored for comparison, not a model input | None through the API |

Sources are joined on the UTC hour by source priority. The main source for each variable is one with history, so training
and live data match. AQI is computed with US EPA breakpoints from averaged pollutant concentrations. The pollutant values
are modelled estimates for the area, not a street-level sensor. [FILL: how our AQI compared with the AQICN station.]

Period: [FILL]. Hourly records: [FILL].

## 3. Missing data
1. Carry the last value forward for up to 3 hours.
2. Otherwise use the same hour one or two days earlier.
3. Otherwise leave it missing; models use the training average.

Only past values are used, so imputation cannot leak the future. Imputed values are inputs only, never targets.
Share missing by metric: [FILL from docs/eda/summary.md].

## 4. Exploratory analysis
[FILL: one chart and 2 or 3 sentences per metric from docs/eda/.]

## 5. Models
- Baseline: the value 24 hours ago.
- Statistical: SARIMAX. Classical ML: Ridge and Random Forest. Deep learning: LSTM on the last 48 hours.
- Validation: the newest 28 days, with a 24-hour gap after training. Every model is scored on the same hours, 24 hours ahead.
- A new model replaces the live one only if its RMSE is lower on the same validation window.
- Limitation: the best of several models is chosen on the validation window, so its score is slightly optimistic. Section 6
  gives the live error.

| Metric | Best model | RMSE | MAE | R² | Naive RMSE |
|---|---|---|---|---|---|
| [FILL from the dashboard's Models tab] | | | | | |

[FILL: why these models won, where a model lost to the baseline, and what SHAP showed.]

## 6. Live accuracy
[FILL: table from docs/live_metrics.md, and how it compares with validation.]

## 7. Agent performance
- **Alert quality:** [FILL: precision, recall, one good alert, one poor one]
- **Reports:** [FILL: how many written by the LLM and by the template]
- **Drift detection:** [FILL: real events, scores and actions. Describe test results separately]
- **LLM failures:** [FILL: calls, failure rate, error types, latency, and what the fallback did]

Safeguards: fixed rules decide alerts; the LLM only writes the text. Replies containing a number that is not in the forecast are
rejected. Every call is logged.

## 8. Issues and fixes
| Issue | Cause | Fix |
|---|---|---|
| [FILL: keep a note every time something breaks] | | |

## 9. Limitations and next steps
- The forecast for the next hour is made from data 24 hours old, because one 24-hour-ahead model covers all hours.
- [FILL]

## Acknowledgements
Data: Open-Meteo.com and CAMS, OpenWeather, World Air Quality Index project. [FILL: tools and AI assistance used, as your programme requires.]
