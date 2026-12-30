"""EDA calculations shared by scripts/eda.py (PNG files) and the dashboard."""
import numpy as np
import pandas as pd

from . import config as C
from .models import to_metric


def observed(feats):
    """Real (never imputed) values in display units, in local time."""
    obs = feats[[f"obs_{o}" for o in C.OUTPUTS]].set_axis(C.OUTPUTS, axis=1)
    out = pd.DataFrame({m: to_metric(m, obs) for m in C.METRICS})
    out.index = out.index.tz_convert(C.TZ)
    return out


def summary(obs):
    rows = []
    for m in C.METRICS:
        s = obs[m]
        d = s.dropna()
        if d.empty:
            continue
        z = d.quantile([.25, .75])
        iqr = z[.75] - z[.25]
        circ = m == "wind_direction"
        rows.append(dict(
            metric=m, missing_pct=s.isna().mean() * 100, mean=np.nan if circ else d.mean(),
            std=np.nan if circ else d.std(), min=d.min(), median=np.nan if circ else d.median(), max=d.max(),
            outlier_pct=np.nan if circ else ((d < z[.25] - 1.5 * iqr) | (d > z[.75] + 1.5 * iqr)).mean() * 100,
            zero_pct=(d == 0).mean() * 100, same_hour_yesterday_corr=np.nan if circ else s.corr(s.shift(24)),
            last_week_corr=np.nan if circ else s.corr(s.shift(168))))
    return pd.DataFrame(rows)


def by_hour(s):
    g = s.groupby(s.index.hour)
    return pd.DataFrame(dict(median=g.median(), low=g.quantile(.25), high=g.quantile(.75))).rename_axis("hour")


def by_month(s):
    return s.groupby(s.index.month).mean().rename_axis("month")


def autocorr(s, hours=72):
    return pd.Series({k: s.corr(s.shift(k)) for k in range(1, hours + 1)}).rename_axis("lag_hours")


def correlations(feats):
    cols = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "pressure",
            "cloud_cover", "pm2_5", "ozone", "nitrogen_dioxide"]
    return feats[cols].corr()
