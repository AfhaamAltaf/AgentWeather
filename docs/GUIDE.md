# What to do, and when

Deadline: **Monday 11 January 2027, 11:59 PM**. Plan to submit on Sunday the 10th.

The one thing that cannot be rushed is **live running time**. Forecast accuracy, alert quality and model
drift can only be measured after the system has run for days. Get it live by 1 January. Polish later.

| Day | Do | Done when |
|---|---|---|
| Tue 29 Dec | Step 1: accounts. Step 2: demo on your laptop | Demo dashboard opens |
| Wed 30 Dec | Step 3: GitHub. Step 4: setup check. Step 5: backfill | About 17,000 hours in Hopsworks |
| Thu 31 Dec | Step 6: first training. Step 7: go live | Hourly run is green |
| Fri 1 Jan | Step 8: deploy the dashboard | Public link opens on your phone |
| 2 to 4 Jan | Step 9: EDA, and read the code | You can explain every file |
| 5 to 7 Jan | Step 10: failure tests and your own improvements | Failure log and drift log have entries |
| 8 to 9 Jan | Step 11: write the report | No [FILL] left in REPORT.md |
| Sun 10 Jan | Step 12: final check, submit | Submitted |
| Mon 11 Jan | Spare day | |

Every day from 1 January, take one minute to check that the hourly runs on GitHub are still green.

---

## Step 1. Accounts and keys (29 Dec)

Keep the keys in a private note. Never put them in code, screenshots or chat.

| Service | Where | What you need |
|---|---|---|
| Hopsworks | hopsworks.ai, free plan | Create a project, then an API key with all scopes ticked. Note the project name |
| OpenWeather | openweathermap.org | API key. **A new key can take up to a few hours to start working**, so do this first |
| AQICN | aqicn.org/data-platform/token | Token |
| Groq | console.groq.com | API key |
| GitHub | github.com | Account |
| Streamlit | share.streamlit.io | Sign in with GitHub |

Your city is set to Karachi. To change it, look up the new latitude, longitude and time zone name.

## Step 2. Run the demo (29 Dec)

Install Python 3.12. Unzip the project, open a terminal in the folder and run (Windows PowerShell):

```
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements-pipeline.txt
$env:SIMULATE="1"
python scripts/backfill.py
python scripts/train.py
python scripts/hourly.py
streamlit run dashboard.py
```

This uses made-up weather and needs no keys. It shows you the finished system before you touch real services.

> **Windows and Hopsworks:** Hopsworks' direct writer has no Windows version. Use your laptop for the demo and for
> editing code. Run everything that writes real data from the **Actions** tab on GitHub, as below.

## Step 3. Put it on GitHub (30 Dec)

1. Create a **public** repository called `agentweather`. Public matters: GitHub Actions minutes are free for public
   repositories, and hourly runs could use up a private repository's monthly allowance.
2. In the repository: **Settings > Secrets and variables > Actions**. Under **Secrets** add:
   `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY`.
   Optional: `TEAM_WEBHOOK_URL`, a Slack or Discord webhook for drift alerts.
3. Only for another city: under **Variables** add `CITY`, `LAT`, `LON`, `TZ_NAME`.
4. Upload the code:

```
git init
git add .
git commit -m "AgentWeather: initial version"
git branch -M main
git remote add origin https://github.com/YOUR-NAME/agentweather.git
git push -u origin main
```

Before pushing, run `git status` and check that `.env` is not listed.

## Step 4. Setup check (30 Dec)

**Actions > 1 Setup check > Run workflow.** Open the run and read the last step.

| Message | Fix |
|---|---|
| OpenWeather HTTP 401 | The key is new or mistyped. Wait a few hours |
| Hopsworks error with "delta", "datanode" or "load balancer" | Add a **variable** `HOPSWORKS_FORMAT` = `HUDI`. Delete the `setup_check` feature group in Hopsworks and run again |
| Hopsworks login or project error | Check the project name and the key's scopes. If your Hopsworks web address is not the default one, add its host as a variable `HOPSWORKS_HOST` |
| Hopsworks wrote a row but could not read it yet | A background job is still saving. Run again in 5 minutes |
| LLM HTTP 404 or "decommissioned" | Pick a current model at console.groq.com/docs/models and change `LLM_MODELS` in `config.py` |

Do not go on until every line says OK.

## Step 5. Backfill (30 Dec)

**Actions > 2 Backfill history > Run workflow**, 730 days. At the end it prints how much of each metric is real data.
Expect most values above 0.9. If one is far lower, look for "missing" warnings higher up in the log.
In Hopsworks, check that `raw_observations` and `weather_features` have rows.

## Step 6. First training (31 Dec)

**Actions > Train models > Run workflow.** The log ends with a table of the best model per metric. In Hopsworks, the
Model Registry should now have 8 models: the six metrics, with rain split into amount and probability, and wind into
speed and direction.

Do not worry if:
- rain has an empty R² or loses to the baseline. Karachi winters are nearly dry, and "no rain, same as yesterday" is
  hard to beat. Say so in the report.
- the LSTM loses to Ridge or Random Forest. That is common with this much data.

## Step 7. Go live (31 Dec)

1. **Actions > Hourly forecast > Run workflow**. Check that it is green.
2. Under **Settings > Secrets and variables > Actions > Variables**, add `LIVE` = `true`. The hourly and daily schedules now run by
   themselves.

GitHub sometimes starts scheduled runs late or skips one. That is fine: each run re-fetches the last 5 days, so the data
repairs itself. The forecast for a skipped hour is simply made on the next run.

## Step 8. Deploy the dashboard (1 Jan)

1. At share.streamlit.io: **Create app**, choose your repository, branch `main`, main file `dashboard.py`.
2. In advanced settings choose Python 3.12 and paste into **Secrets**:

```
HOPSWORKS_API_KEY = "your key"
HOPSWORKS_PROJECT = "your project"
STORE = "hopsworks"
```
   If you set `HOPSWORKS_HOST`, `CITY`, `LAT`, `LON` or `TZ_NAME` on GitHub, add the same values here.
3. Open the link in a private browser window to check that it is public. Put it in `README.md`.

Free apps go to sleep when nobody visits. Open yours on submission day so it is awake.

## Step 9. EDA and understanding (2 to 4 Jan)

Run **Actions > Analysis for the report**, download the `analysis` file, and put its contents in `docs/`.
Look at each metric and write 2 or 3 sentences of your own: daily pattern, seasons, outliers, missing data.

Then read the code in this order: `config`, `sources`, `features`, `models`, `train`, `agents/rules`, `agents/graph`.
Use "What you should be able to explain" below to test yourself.

## Step 10. Failure tests and improvements (5 to 7 Jan)

Your report must cover alert quality, drift detection and LLM failures, so create evidence safely:

- **LLM failure:** change the `GROQ_API_KEY` secret to a wrong value, delete nothing else, and run the hourly job. If an
  alert or the daily report is due, the failure log fills and the template text appears. Put the right key back.
- **Drift:** run `python -m pytest -q -k drift` and describe the result as a **test**. It shifts temperature by 25 °C and
  checks that drift is caught and training is requested once. Report real drift events separately, even if there were none.

Good improvements that are your own work: tune the alert limits in `rules.py` for your city, add a feature, change the
Random Forest or LSTM settings, try 60 validation days. If you change the columns in `features.py`, raise
`FEATURE_VERSION` in `config.py` and run backfill and training again.

## Step 11. The report (8 to 9 Jan)

Run **Analysis for the report** again. `live_metrics.md` now has about a week of real results. Fill in `docs/REPORT.md`.

## Step 12. Final check (10 Jan)

- [ ] Dashboard link opens in a private window and shows a forecast from the last 2 hours
- [ ] It shows all metrics, the news report, alerts, agent activity, EDA, SHAP, drift and failed calls
- [ ] Latest hourly, training and test runs are green
- [ ] README has the dashboard link; report has no [FILL] left
- [ ] No keys in the repository (search it for the first letters of each key)
- [ ] You submitted the GitHub URL only

---

# What you should be able to explain

**How does one model give all 24 hours?** The target at hour t is the value at t+24. The newest 24 rows have no target yet,
so they are the forecasting rows: the row from 24 hours before 3 PM tomorrow predicts 3 PM tomorrow. Trade-off: the
forecast for the next hour does not use the newest 23 hours, so it is no better than the one for hour 24.

**Why Open-Meteo as well?** OpenWeather's free plan has free pollution history but no weather history, and AQICN's API
gives only live values. You need history to train. Using the same main source for past and live data also stops the model
from seeing a different kind of data live than in training.

**Why not a random split?** Neighbouring hours are nearly identical. A random split would put 2 PM in training and 3 PM in
validation, which leaks the answer.

## The formulas

Here y is the real value, ŷ the forecast, ȳ the average real value and n the number of hours.

**RMSE** = √( Σ(y − ŷ)² / n )
- Formal: root mean squared error, in the unit of the metric. Squaring gives large errors more weight.
- Plain: the typical size of a miss, where big misses count extra. RMSE 1.5 °C means "usually off by about 1.5 °C".

**MAE** = Σ|y − ŷ| / n
- Formal: mean absolute error; every error counts in proportion to its size.
- Plain: the average miss. If RMSE is much bigger than MAE, a few forecasts were very wrong.

**R²** = 1 − Σ(y − ŷ)² / Σ(y − ȳ)²
- Formal: share of variance explained, relative to always predicting the mean.
- Plain: 1 is perfect, 0 is no better than always guessing the average, below 0 is worse than that. If the real values
  never change (no rain all month), you would divide by zero, so it is left empty.

**Skill** = 1 − RMSE(model) / RMSE(naive)
- Formal: relative reduction in RMSE against a persistence baseline.
- Plain: how much of "just repeat yesterday"'s error you removed. 0.3 means 30% less.

**PSI** = Σ over bins (p − q) · ln(p / q)
- Formal: population stability index, a symmetric divergence between the live shares p and the training shares q.
- Plain: sort values into buckets, then compare how full each bucket is now and in training. 0 means the same. We compare
  with the same season, and the limit is the score that only 1% of normal training weeks go above.

**Model drift ratio** = RMSE of the last 7 days / validation RMSE
- Formal: live error normalised by expected error.
- Plain: "are we missing by more than usual?" Above 1.5 means 50% worse than expected.

**SARIMAX(1,0,1)(1,0,0,24)**
- Formal: a regression on hour-of-day terms with seasonal ARMA errors: one autoregressive term, one moving-average term
  and one seasonal autoregressive term at lag 24.
- Plain: start with the normal daily curve, then correct it using how far off the last hour and the same hour yesterday were.
