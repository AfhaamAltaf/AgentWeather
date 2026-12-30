"""All settings live here. Secrets come from .env (local) or GitHub/Streamlit secrets (cloud)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent


def env(name, default=""):
    return (os.getenv(name) or default).strip()


# --- Your city -------------------------------------------------------------
CITY = env("CITY", "Karachi")
LAT = float(env("LAT", "24.8607"))
LON = float(env("LON", "67.0011"))
TZ = env("TZ_NAME", "Asia/Karachi")

# --- Secrets ---------------------------------------------------------------
OPENWEATHER_API_KEY = env("OPENWEATHER_API_KEY")
AQICN_TOKEN = env("AQICN_TOKEN")
HOPSWORKS_API_KEY = env("HOPSWORKS_API_KEY")
HOPSWORKS_HOST = env("HOPSWORKS_HOST")          # leave empty for the default serverless host
HOPSWORKS_PROJECT = env("HOPSWORKS_PROJECT")
HOPSWORKS_FORMAT = env("HOPSWORKS_FORMAT", "DELTA")   # use HUDI if check_setup.py says DELTA fails
LLM_API_KEY = env("GROQ_API_KEY") or env("LLM_API_KEY")
LLM_BASE_URL = env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODELS = env("LLM_MODELS", "openai/gpt-oss-20b,openai/gpt-oss-120b").split(",")
TEAM_WEBHOOK_URL = env("TEAM_WEBHOOK_URL")      # optional Slack/Discord webhook

# --- Modes -----------------------------------------------------------------
# SIMULATE=1 uses made-up weather and local files, so you can run everything with no keys.
SIMULATE = env("SIMULATE") == "1"
STORE = "local" if SIMULATE else env("STORE", "hopsworks" if HOPSWORKS_API_KEY else "local")
LOCAL_DIR = Path(env("LOCAL_DIR", str(ROOT / ("data_sim" if SIMULATE else "data"))))

# --- Forecasting -----------------------------------------------------------
HORIZON = 24            # hours ahead
VAL_DAYS = 28           # newest days held out for validation
CONTEXT_DAYS = 30       # history loaded by the hourly run
FETCH_DAYS = 5          # each hourly run re-fetches this much, which repairs missed runs
FEATURE_VERSION = 1     # raise this if you change the columns in features.py

# metric -> unit, label, model output columns, and the smallest "usual error" drift may use
METRICS = {
    "aqi":              dict(unit="",     label="Air quality (US AQI)", outputs=["aqi"], floor=8.0),
    "temperature":      dict(unit="°C",   label="Temperature",          outputs=["temperature"], floor=0.7),
    "precipitation":    dict(unit="mm",   label="Precipitation",        outputs=["precipitation"], floor=0.3),
    "rain_probability": dict(unit="%",    label="Rain probability",     outputs=["rain"], floor=0.15),
    "humidity":         dict(unit="%",    label="Humidity",             outputs=["humidity"], floor=4.0),
    "uv_index":         dict(unit="",     label="UV index",             outputs=["uv_index"], floor=0.4),
    "wind_speed":       dict(unit="km/h", label="Wind speed",           outputs=["wind_speed"], floor=2.0),
    "wind_direction":   dict(unit="°",    label="Wind direction",       outputs=["wind_sin", "wind_cos"], floor=20.0),
}
OUTPUTS = [o for m in METRICS.values() for o in m["outputs"]]
RAIN_MM = 0.1           # an hour counts as rainy from this amount

# --- Drift -----------------------------------------------------------------
DRIFT_FEATURES = ["temperature", "humidity", "pressure", "wind_speed", "pm2_5",
                  "aqi", "uv_index", "cloud_cover", "precipitation"]
PSI_MIN_THRESHOLD = 0.25
MODEL_DRIFT_RATIO = 1.5         # recent RMSE / validation RMSE
MODEL_DRIFT_MIN_PAIRS = 48
DRIFT_WINDOW_HOURS = 168
DRIFT_COOLDOWN_HOURS = 24       # at most one extra training run per day

REPORT_HOUR_LOCAL = 6           # daily report goes out on the first run after this hour
