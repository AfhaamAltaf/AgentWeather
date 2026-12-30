"""One small storage interface with two backends: Hopsworks (real) and local parquet (dev/tests).

write() only buffers. flush() sends one insert per table, which keeps the hourly run quick.
read() overlays the buffer, so a step always sees what earlier steps in the same run wrote.
"""
import json
import logging
import re
import shutil
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from . import config as C

log = logging.getLogger("store")
S, F, I, T, B = "string", "float", "int", "time", "bool"

# table -> (event-time column, column types). Every table also has the primary key `row_id`.
# None = "every column other than row_id and timestamp is a float".
TABLES = {
    "raw_observations": ("timestamp", None),
    "weather_features": ("timestamp", None),
    "forecast_ledger": ("target_time", dict(
        kind=S, target_time=T, created_at=T, metric=S, forecast=F, unit=S,
        model_name=S, model_version=I, payload=S)),
    "alerts": ("created_at", dict(
        created_at=T, metric=S, level=I, severity=S, start_time=T, end_time=T, peak_value=F,
        threshold=F, rule=S, general_public=S, sensitive_groups=S, outdoor_workers=S,
        written_by=S)),
    "reports": ("created_at", dict(
        created_at=T, trigger=S, headline=S, body=S, written_by=S)),
    "agent_decisions": ("created_at", dict(
        created_at=T, run_id=S, agent=S, decision=S, detail=S)),
    "agent_call_log": ("created_at", dict(
        created_at=T, run_id=S, agent=S, model=S, prompt=S, response=S, latency_ms=F, status=S)),
    "failure_log": ("created_at", dict(
        created_at=T, run_id=S, agent=S, model=S, error_type=S, error=S, fallback=S)),
    "drift_log": ("created_at", dict(
        created_at=T, run_id=S, metric=S, drift_type=S, score=F, threshold=F, drifted=B, action=S)),
    "drift_reference": ("created_at", dict(created_at=T, feature=S, threshold=F, payload=S)),
    "model_metrics": ("created_at", dict(
        created_at=T, run_id=S, metric=S, model_name=S, rmse=F, mae=F, r2=F, naive_rmse=F,
        skill=F, champion_rmse=F, selected=B, promoted=B, version=I, train_rows=I, val_rows=I,
        val_start=T, reason=S)),
    "shap_importance": ("created_at", dict(
        created_at=T, metric=S, feature=S, importance=F, latest_effect=F, model_name=S,
        is_champion=B)),
}


def now():
    return pd.Timestamp.now(tz="UTC").floor("s")


def normalise(table, df):
    """Force stable column types; Hopsworks rejects inserts whose types change between runs."""
    event, schema = TABLES[table]
    df = df.copy()
    if schema is None:
        schema = {c: F for c in df.columns if c not in ("row_id", event)} | {event: T}
    for col, kind in schema.items():
        s = df[col] if col in df else pd.Series([None] * len(df), index=df.index, dtype="object")
        if kind == S:
            df[col] = s.astype("object").where(s.notna(), "").astype(str)
        elif kind == F:
            df[col] = pd.to_numeric(s, errors="coerce").astype("float64")
        elif kind == I:
            df[col] = pd.to_numeric(s, errors="coerce").fillna(0).astype("int64")
        elif kind == B:
            df[col] = s.astype("object").where(s.notna(), False).astype(bool)
        else:
            df[col] = pd.to_datetime(s, utc=True).astype("datetime64[us, UTC]")
    df["row_id"] = df["row_id"].astype(str)
    return df[["row_id", *schema]].drop_duplicates("row_id", keep="last").reset_index(drop=True)


class BaseStore:
    def __init__(self):
        self._buffer = {}

    def write(self, table, df):
        if df is None or len(df) == 0:
            return
        df = normalise(table, df)
        if table in self._buffer:
            df = _merge(self._buffer[table], df)
        self._buffer[table] = df

    def read(self, table, since=None):
        event, schema = TABLES[table]
        df = self._read(table, since)
        if df is not None and len(df):
            df = normalise(table, df)
        pending = self._buffer.get(table)
        if pending is not None:
            if since is not None:
                pending = pending[pending[event] >= since]
            df = pending if df is None or df.empty else _merge(df, pending)
        if df is None:
            cols = ["row_id", event] if schema is None else ["row_id", *schema]
            return normalise(table, pd.DataFrame(columns=cols))
        return df.sort_values(event).reset_index(drop=True)

    def flush(self):
        """Save every table even if one fails, then raise so the job shows as failed."""
        errors = []
        for table in list(self._buffer):
            try:
                self._insert(table, self._buffer[table])
                del self._buffer[table]
            except Exception as e:  # noqa: BLE001
                log.exception("could not save %s", table)
                errors.append(f"{table}: {e}")
        if errors:
            raise RuntimeError("Some tables were not saved: " + " | ".join(errors))


def _merge(old, new):
    return pd.concat([old, new], ignore_index=True).drop_duplicates("row_id", keep="last")


class LocalStore(BaseStore):
    def __init__(self, root=None):
        super().__init__()
        self.root = Path(root or C.LOCAL_DIR)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, table):
        return self.root / f"{table}.parquet"

    def _read(self, table, since):
        if not self._path(table).exists():
            return None
        df = pd.read_parquet(self._path(table))
        return df if since is None else df[df[TABLES[table][0]] >= since]

    def _insert(self, table, df):
        old = self._read(table, None)
        (df if old is None else _merge(old, df)).to_parquet(self._path(table), index=False)

    # --- model registry ---
    def save_model(self, metric, model, metrics, description):
        folder = self.root / "models" / metric
        version = max([int(p.name) for p in folder.glob("*")] or [0]) + 1
        (folder / str(version)).mkdir(parents=True)
        joblib.dump(model, folder / str(version) / "model.joblib", compress=3)
        (folder / str(version) / "metrics.json").write_text(json.dumps(metrics))
        return version

    def load_model(self, metric):
        """Return (model, version, metrics) for the live model, or None if there is none yet."""
        versions = [int(p.name) for p in (self.root / "models" / metric).glob("*")]
        if not versions:
            return None
        d = self.root / "models" / metric / str(max(versions))
        return joblib.load(d / "model.joblib"), max(versions), json.loads((d / "metrics.json").read_text())


class HopsworksStore(BaseStore):
    KEEP_VERSIONS = 5

    def __init__(self):
        super().__init__()
        import hopsworks
        kw = {"api_key_value": C.HOPSWORKS_API_KEY}
        if C.HOPSWORKS_HOST:
            kw["host"] = C.HOPSWORKS_HOST
        if C.HOPSWORKS_PROJECT:
            kw["project"] = C.HOPSWORKS_PROJECT
        self.project = hopsworks.login(**kw)
        self.fs = self.project.get_feature_store()
        self._mr = None

    @property
    def mr(self):
        if self._mr is None:
            self._mr = self.project.get_model_registry()
        return self._mr

    def _read(self, table, since):
        fg = self.fs.get_feature_group(table, version=C.FEATURE_VERSION)
        if fg is None:
            return None
        if since is None:
            return fg.read()
        event = TABLES[table][0]
        return fg.filter(fg.get_feature(event) >= since.to_pydatetime()).read()

    def _insert(self, table, df):
        event = TABLES[table][0]
        fg = self.fs.get_or_create_feature_group(
            name=table, version=C.FEATURE_VERSION, primary_key=["row_id"], event_time=event,
            online_enabled=False, time_travel_format=C.HOPSWORKS_FORMAT,
            description=f"AgentWeather {table} for {C.CITY}")
        fg.insert(df, write_options={"wait_for_job": False})

    # --- model registry: the newest version is always the live model ---
    @staticmethod
    def _name(metric):
        return "agentweather_" + re.sub(r"\W", "_", metric)

    def save_model(self, metric, model, metrics, description):
        folder = tempfile.mkdtemp()
        try:
            joblib.dump(model, Path(folder) / "model.joblib", compress=3)
            clean = {k: float(v) for k, v in metrics.items() if v is not None and v == v}
            m = self.mr.python.create_model(self._name(metric), metrics=clean, description=description)
            m.save(folder)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        try:  # keep free-tier storage small
            old = sorted(self.mr.get_models(self._name(metric)), key=lambda x: x.version)
            for stale in old[:-self.KEEP_VERSIONS]:
                stale.delete()
        except Exception:  # noqa: BLE001
            log.warning("could not remove old versions of %s", metric)
        return m.version

    def load_model(self, metric):
        models = self.mr.get_models(self._name(metric)) or []
        if not models:
            return None
        m = max(models, key=lambda x: x.version)
        path = next(Path(m.download()).rglob("model.joblib"))
        return joblib.load(path), m.version, dict(m.training_metrics or {})


def get_store():
    if C.STORE == "hopsworks":
        return HopsworksStore()
    log.warning("Using LOCAL storage in %s (no Hopsworks key, or SIMULATE=1)", C.LOCAL_DIR)
    return LocalStore()
