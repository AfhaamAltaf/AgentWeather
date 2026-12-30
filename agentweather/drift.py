"""Drift maths. PSI (Population Stability Index) compares two histograms.

PSI = sum over bins of (live% - train%) * ln(live% / train%).  0 = same shape; bigger = more different.

Weather changes with the season, so comparing December with the whole year would always look like
drift. Live data is compared with training data from the SAME time of year (month before, month,
month after). The threshold is learned too: the PSI that only 1% of normal training weeks exceed.
"""
import json

import numpy as np
import pandas as pd

from . import config as C


def shares(x, edges):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = np.histogram(x, bins=np.r_[-np.inf, edges, np.inf])[0]
    return (n + 0.5) / (n.sum() + 0.5 * len(n))      # +0.5 avoids dividing by an empty bin


def psi(live, reference):
    return float(((live - reference) * np.log(live / reference)).sum())


def make_reference(train):
    """One row per monitored feature: bins, seasonal histograms and a learned threshold."""
    months = train.index.tz_convert(C.TZ).month.to_numpy()
    rows = []
    for f in C.DRIFT_FEATURES:
        x = train[f].to_numpy(float)
        if np.isfinite(x).sum() < 500:
            continue
        edges = np.unique(np.nanquantile(x, np.linspace(0.1, 0.9, 9)))
        ref = {}
        for m in range(1, 13):
            near = np.isin(months, [(m - 2) % 12 + 1, m, m % 12 + 1])
            use = near if np.isfinite(x[near]).sum() >= 500 else np.isfinite(x)
            ref[m] = shares(x[use], edges)
        w = C.DRIFT_WINDOW_HOURS
        normal = [psi(shares(x[i - w:i], edges), ref[months[i - 1]])
                  for i in range(w, len(x), 48) if np.isfinite(x[i - w:i]).sum() > w / 2]
        threshold = max(C.PSI_MIN_THRESHOLD, float(np.quantile(normal, 0.99)) if normal else 0)
        rows.append(dict(row_id=f, feature=f, threshold=threshold, payload=json.dumps(
            dict(edges=edges.tolist(), ref={str(m): v.tolist() for m, v in ref.items()}))))
    return pd.DataFrame(rows)


def data_drift(live, reference):
    """[(feature, score, threshold)] for the last week of live features."""
    week = live.iloc[-C.DRIFT_WINDOW_HOURS:]
    month = str(week.index[-1].tz_convert(C.TZ).month)
    out = []
    for r in reference.itertuples():
        p = json.loads(r.payload)
        if week[r.feature].notna().sum() >= C.DRIFT_WINDOW_HOURS / 2:
            out.append((r.feature, psi(shares(week[r.feature], p["edges"]), np.array(p["ref"][month])),
                        r.threshold))
    return out
