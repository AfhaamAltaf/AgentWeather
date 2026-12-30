"""Raw observations -> fused hourly record -> features and 24-hour-ahead targets.

The same build() runs for backfill and live data. Every feature at hour t uses only data up to
hour t, so there is no peeking at the future (tests/test_core.py checks this).
"""
import numpy as np
import pandas as pd

from . import config as C
from .aqi import us_aqi

BASE = ["temperature", "humidity", "pressure", "cloud_cover", "precipitation", "wind_speed",
        "wind_direction", "uv_index", "pm2_5", "pm10", "ozone", "nitrogen_dioxide",
        "sulphur_dioxide", "carbon_monoxide"]
POLLUTANTS = BASE[8:]
# Fixed column list, so the feature table has the same schema even when a source is down.
RAW_COLS = ([f"om_{c}" for c in BASE] + [f"owm_{c}" for c in BASE if c != "uv_index"]
            + ["aqicn_aqi", "aqicn_pm25_aqi"])
TREND = ["aqi", "temperature", "humidity", "pressure", "wind_speed", "cloud_cover", "pm2_5", "uv_index"]


def fuse(raw):
    """Source priority. The first source with a value wins.

    Weather and UV: Open-Meteo, then OpenWeather. Pollutants: OpenWeather, then Open-Meteo.
    The main source is always one with free history, so training and live data match.
    """
    raw = raw.reindex(columns=RAW_COLS)
    out = pd.DataFrame(index=raw.index)
    for c in BASE:
        order = ("owm_", "om_") if c in POLLUTANTS else ("om_", "owm_")
        s = pd.Series(np.nan, index=raw.index)
        for p in order:
            if p + c in raw:
                s = s.combine_first(raw[p + c])
        out[c] = s
    return out


def impute(df):
    """1) carry the last value forward up to 3 h, 2) else use the same hour yesterday (up to
    2 days back), 3) else leave it missing. Uses past values only."""
    out = df.ffill(limit=3)
    for days in (1, 2):
        out = out.fillna(df.shift(24 * days))
    return out


def outputs_from(df):
    """The quantities we predict, from fused values."""
    rad = np.deg2rad(df["wind_direction"])
    return pd.DataFrame({
        "aqi": us_aqi(df), "temperature": df["temperature"], "precipitation": df["precipitation"],
        "rain": (df["precipitation"] >= C.RAIN_MM).astype(float).where(df["precipitation"].notna()),
        "humidity": df["humidity"], "uv_index": df["uv_index"], "wind_speed": df["wind_speed"],
        "wind_sin": np.sin(rad), "wind_cos": np.cos(rad)}, index=df.index)


def build(raw):
    """Return one row per hour: current values, derived features, obs_* (real, un-imputed values)."""
    raw = raw.sort_index()
    raw = raw.reindex(pd.date_range(raw.index[0], raw.index[-1], freq="h"))
    fused = fuse(raw)
    x = impute(fused)
    now = outputs_from(x)
    cols = {c: x[c] for c in BASE if c != "wind_direction"}
    cols |= {c: now[c] for c in ["aqi", "rain", "wind_sin", "wind_cos"]}
    base = pd.DataFrame(cols)

    local = base.index.tz_convert(C.TZ)
    hour, doy = local.hour.to_numpy(), local.dayofyear.to_numpy()
    cols |= {"hour": hour, "day": local.day, "month": local.month, "day_of_week": local.dayofweek,
             "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
             "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25)}
    for c in TREND:
        s = base[c]
        cols[f"{c}_chg1"] = s.diff(1)
        cols[f"{c}_chg24"] = s.diff(24)
        cols[f"{c}_avg6"] = s.rolling(6, min_periods=3).mean()
        cols[f"{c}_avg24"] = s.rolling(24, min_periods=12).mean()
        cols[f"{c}_std24"] = s.rolling(24, min_periods=12).std()
        cols[f"{c}_lag24"] = s.shift(24)
    cols["rain_sum24"] = base["precipitation"].rolling(24, min_periods=12).sum()
    cols["imputed_share"] = (fused.isna() & x.notna()).mean(axis=1)
    observed = outputs_from(fused).add_prefix("obs_")
    out = pd.DataFrame({k: pd.Series(np.asarray(v, dtype=float), index=base.index) for k, v in cols.items()})
    out = pd.concat([out, observed], axis=1)
    out.index.name = "timestamp"
    return out


def feature_names(df):
    return [c for c in df.columns if not c.startswith(("obs_", "target_")) and c != "row_id"]


def add_targets(df):
    """target_x at hour t = the real value of x at t+24. The newest 24 rows have no target."""
    t = df[[f"obs_{o}" for o in C.OUTPUTS]].shift(-C.HORIZON)
    t.columns = [f"target_{o}" for o in C.OUTPUTS]
    return pd.concat([df, t], axis=1)


def to_rows(df):
    out = df.copy()
    out.index.name = "timestamp"
    out = out.reset_index()
    out.insert(0, "row_id", out["timestamp"].dt.strftime("%Y%m%d%H"))
    return out


def from_rows(rows):
    """Table rows -> hourly frame with no missing hours."""
    if rows.empty:
        return pd.DataFrame()
    df = rows.drop(columns="row_id").set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.reindex(pd.date_range(df.index[0], df.index[-1], freq="h", name="timestamp"))
