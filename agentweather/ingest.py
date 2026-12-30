"""Fetch -> fuse -> impute -> features -> store. Used by both backfill and the hourly run."""
import logging

import pandas as pd

from . import config as C
from . import features, sources

log = logging.getLogger("ingest")


def _raw_rows(raw):
    return features.to_rows(raw.reindex(columns=features.RAW_COLS))


def hourly(store):
    """Refresh the last FETCH_DAYS days. If every source is down, carry on with stored data."""
    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(days=C.FETCH_DAYS)
    stored = features.from_rows(store.read("raw_observations", since=end - pd.Timedelta(days=C.CONTEXT_DAYS)))
    try:
        new, errors = sources.fetch(start, end)
    except RuntimeError as e:
        if stored.empty:
            raise
        log.error("%s", e)
        new, errors = pd.DataFrame(), [("all", str(e))]
    raw = new.combine_first(stored) if len(new) and len(stored) else (new if len(new) else stored)
    raw = raw.reindex(pd.date_range(raw.index[0], end, freq="h"))
    feats = features.build(raw)
    if len(new):
        store.write("raw_observations", _raw_rows(raw.loc[start:]))
        # first two fetched days may lack 48 h of run-up when there is no stored history
        store.write("weather_features", features.to_rows(feats.loc[start:]))
    return feats, errors


def backfill(store, days):
    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = (end - pd.Timedelta(days=days)).floor("D")
    parts, t = [], start
    while t <= end:                              # 90-day pieces keep each request small
        stop = min(t + pd.Timedelta(days=90) - pd.Timedelta(hours=1), end)
        part, errors = sources.fetch(t, stop, live=False)
        for name, e in errors:
            log.warning("missing %s for %s to %s: %s", name, t.date(), stop.date(), e)
        log.info("fetched %s to %s", t.date(), stop.date())
        parts.append(part)
        t = stop + pd.Timedelta(hours=1)
    raw = pd.concat(parts).sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    feats = features.build(raw).iloc[48:]        # drop the run-up needed by 24 h features
    store.write("raw_observations", _raw_rows(raw))
    store.write("weather_features", features.to_rows(feats))
    store.flush()
    return raw, feats
