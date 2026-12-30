"""Data sources. Each returns an hourly UTC-indexed frame with a source prefix on its columns.

om_*    Open-Meteo   weather, UV and backup pollutants. No key. Has history, so it is the
                     main weather source for BOTH backfill and live runs.
owm_*   OpenWeather  pollutants (free history since Nov 2020) and current weather.
aqicn_* AQICN        live station AQI. No free history through the API.
"""
import logging
import time

import numpy as np
import pandas as pd
import requests

from . import config as C

log = logging.getLogger("sources")
WEATHER = {"temperature_2m": "temperature", "relative_humidity_2m": "humidity",
           "surface_pressure": "pressure", "cloud_cover": "cloud_cover",
           "precipitation": "precipitation", "wind_speed_10m": "wind_speed",
           "wind_direction_10m": "wind_direction"}
AIR = {k: k for k in ["pm2_5", "pm10", "ozone", "nitrogen_dioxide", "sulphur_dioxide",
                      "carbon_monoxide", "uv_index"]}
OWM_AIR = {"pm2_5": "pm2_5", "pm10": "pm10", "o3": "ozone", "no2": "nitrogen_dioxide",
           "so2": "sulphur_dioxide", "co": "carbon_monoxide"}


def _get(url, params, tries=3):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code < 500 and r.status_code != 429:
                if not r.ok:   # never put the URL in the error: it holds the API key
                    raise RuntimeError(f"HTTP {r.status_code} from {url}: {r.text[:200]}")
                return r.json()
            reason = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            reason = type(e).__name__
        if i < tries - 1:
            time.sleep(3 * 2 ** i)
    raise RuntimeError(f"{url} failed after {tries} tries ({reason})")


def _open_meteo(url, names, start, end):
    j = _get(url, dict(latitude=C.LAT, longitude=C.LON, hourly=",".join(names), timezone="UTC",
                       start_date=f"{start:%Y-%m-%d}", end_date=f"{end:%Y-%m-%d}"))["hourly"]
    df = pd.DataFrame({names[k]: j[k] for k in names}, index=pd.to_datetime(j["time"], utc=True))
    return df.astype(float).add_prefix("om_")


def open_meteo_weather(start, end):
    # The forecast host covers recent days; the historical-forecast host stitches together the
    # same models' past runs, so training data looks like live data.
    recent = start > pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60)
    host = "api" if recent else "historical-forecast-api"
    return _open_meteo(f"https://{host}.open-meteo.com/v1/forecast", WEATHER, start, end)


def open_meteo_air(start, end):
    return _open_meteo("https://air-quality-api.open-meteo.com/v1/air-quality", AIR, start, end)


def openweather_air(start, end):
    if not C.OPENWEATHER_API_KEY:
        raise RuntimeError("OPENWEATHER_API_KEY is not set")
    j = _get("https://api.openweathermap.org/data/2.5/air_pollution/history",
             dict(lat=C.LAT, lon=C.LON, start=int(start.timestamp()), end=int(end.timestamp()),
                  appid=C.OPENWEATHER_API_KEY))
    rows = [{"t": x["dt"], **{n: x["components"].get(k) for k, n in OWM_AIR.items()}} for x in j["list"]]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("t").astype(float)
    df.index = pd.to_datetime(df.index, unit="s", utc=True).floor("h")
    df = df.where(df >= 0)           # the API uses negative values for "no data"
    return df[~df.index.duplicated(keep="last")].add_prefix("owm_")


def openweather_now():
    if not C.OPENWEATHER_API_KEY:
        raise RuntimeError("OPENWEATHER_API_KEY is not set")
    j = _get("https://api.openweathermap.org/data/2.5/weather",
             dict(lat=C.LAT, lon=C.LON, units="metric", appid=C.OPENWEATHER_API_KEY))
    row = {"temperature": j["main"]["temp"], "humidity": j["main"]["humidity"],
           "pressure": j["main"].get("grnd_level"), "cloud_cover": j["clouds"]["all"],
           "precipitation": j.get("rain", {}).get("1h", 0.0),
           "wind_speed": j["wind"]["speed"] * 3.6, "wind_direction": j["wind"].get("deg")}
    t = pd.to_datetime(j["dt"], unit="s", utc=True).round("h")
    return pd.DataFrame([row], index=[t]).astype(float).add_prefix("owm_")


def aqicn_now():
    if not C.AQICN_TOKEN:
        raise RuntimeError("AQICN_TOKEN is not set")
    j = _get(f"https://api.waqi.info/feed/geo:{C.LAT};{C.LON}/", dict(token=C.AQICN_TOKEN))
    if j.get("status") != "ok":
        raise RuntimeError(f"AQICN said: {j.get('data')}")
    d = j["data"]
    t = pd.to_datetime(d["time"]["iso"], utc=True).floor("h")
    row = {"aqi": pd.to_numeric(d.get("aqi"), errors="coerce"),
           "pm25_aqi": d.get("iaqi", {}).get("pm25", {}).get("v")}
    return pd.DataFrame([row], index=[t]).astype(float).add_prefix("aqicn_")


def simulated(start, end):
    """Made-up but repeatable weather for dry runs. Never mixed with real data."""
    idx = pd.date_range(start.floor("h"), end.floor("h"), freq="h", tz="UTC")
    epoch = (idx - pd.Timestamp("2020-01-01", tz="UTC")).total_seconds().to_numpy() / 3600

    def wave(seed, scale):   # smooth pseudo-random weather that depends only on the time
        r = np.random.default_rng(seed)
        return scale * sum(np.sin(2 * np.pi * epoch / p + r.uniform(0, 6.3))
                           for p in r.uniform(40, 400, 6)) / 2.4
    hour = (idx.hour.to_numpy() + 5) % 24
    season = np.cos(2 * np.pi * (idx.dayofyear.to_numpy() - 170) / 365)
    sun = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)
    cloud = np.clip(35 + 20 * season + wave(1, 35), 0, 100)
    rain = np.clip(wave(2, 3) + 1.5 * season - 2.8, 0, None)
    pm = np.clip(45 - 22 * season + wave(3, 16) + 7 * np.cos((hour - 8) / 12 * np.pi), 4, None)
    df = pd.DataFrame({
        "om_temperature": 26 + 6 * season + 4 * sun + wave(4, 2.2) - .02 * cloud,
        "om_humidity": np.clip(62 + 12 * season - 18 * sun + wave(5, 10), 5, 100),
        "om_pressure": 1008 - 6 * season + wave(6, 3), "om_cloud_cover": cloud,
        "om_precipitation": rain.round(2),
        "om_wind_speed": np.clip(14 + 5 * season + 5 * sun + wave(7, 5), 0, None),
        "om_wind_direction": (240 + 30 * season + wave(8, 40)) % 360,
        "om_uv_index": sun * (8 + 3 * season) * (1 - .005 * cloud),
        "owm_pm2_5": pm, "owm_pm10": pm * 1.8, "owm_ozone": 60 + 30 * sun,
        "owm_nitrogen_dioxide": 25 + pm / 4, "owm_sulphur_dioxide": np.full(len(idx), 10.0),
        "owm_carbon_monoxide": 400 + 6 * pm}, index=idx)
    gaps = (epoch.astype(int) * 7919) % 97 == 0      # about 1% sensor gaps
    df.loc[gaps, ["owm_pm2_5", "owm_pm10"]] = np.nan
    return df


def fetch(start, end, live=True):
    """Fetch every source and join on the hour. One source failing never stops the others."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    end = min(end, now)
    if C.SIMULATE:
        return simulated(start, end), []
    jobs = {"open_meteo_weather": lambda: open_meteo_weather(start, end),
            "open_meteo_air": lambda: open_meteo_air(start, end),
            "openweather_air": lambda: openweather_air(start, end)}
    if live:
        jobs |= {"openweather_now": openweather_now, "aqicn_now": aqicn_now}
    frames, errors = [], []
    for name, job in jobs.items():
        try:
            df = job()
            if len(df):
                frames.append(df)
        except Exception as e:  # noqa: BLE001
            log.warning("%s: %s", name, e)
            errors.append((name, str(e)))
    if not frames:
        raise RuntimeError(f"Every source failed: {errors}")
    index = pd.date_range(start.floor("h"), end.floor("h"), freq="h")
    out = pd.DataFrame(index=index)
    for f in frames:
        f = f.reindex(index)
        for c in f:      # history and "now" can both fill an owm_ column
            out[c] = out[c].combine_first(f[c]) if c in out else f[c]
    return out, errors
