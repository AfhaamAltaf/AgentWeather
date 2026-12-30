"""Daily training: fit three model families per metric, compare, promote only if better, explain."""
import logging
import os

import numpy as np
import pandas as pd

from . import config as C
from . import drift, features
from .models import LSTM, Naive, Sarimax, Tabular, score, to_metric
from .store import now

log = logging.getLogger("train")


def split(df):
    """Time-based split. Training targets must end before validation starts, so the last 24
    training hours are dropped."""
    labelled = df.index[df[[f"target_{o}" for o in C.OUTPUTS]].notna().any(axis=1)]
    val_start = labelled[-1] - pd.Timedelta(days=C.VAL_DAYS)
    train = df[df.index < val_start - pd.Timedelta(hours=C.HORIZON)]
    return train, val_start, labelled[-1]


def predict_val(model, df, val_start, val_end):
    """Give the model 14 days of run-up, then keep only validation rows."""
    ctx = df[(df.index >= val_start - pd.Timedelta(days=14)) & (df.index <= val_end)]
    return model.predict(ctx).loc[val_start:]


def shap_table(metric, model, train, latest, is_champion):
    """Mean |SHAP| per feature, plus the push each feature gives to the newest forecast."""
    import shap
    X = train[model.features]
    prep, est = model.model[:-1], model.model[-1]
    sample = prep.transform(X.sample(min(200, len(X)), random_state=0))
    rows = np.vstack([sample, prep.transform(latest[model.features])])
    if model.name == "ridge":
        background = shap.maskers.Independent(sample, max_samples=len(sample))
        v = shap.LinearExplainer(est, background).shap_values(rows)
    else:
        v = shap.TreeExplainer(est).shap_values(rows, check_additivity=False)
    v = np.asarray(v)
    v = v.reshape(len(rows), len(model.features), -1)
    imp, last = np.abs(v[:-1]).mean(axis=(0, 2)), v[-1, :, 0]
    k = 100 if metric == "rain_probability" else 1
    out = pd.DataFrame(dict(feature=model.features, importance=imp * k, latest_effect=last * k))
    out = out.nlargest(15, "importance")
    return out.assign(row_id=[f"{metric}|{i}" for i in range(len(out))], metric=metric,
                      model_name=model.name, is_champion=is_champion, created_at=now())


def run(store, reason="daily"):
    run_id = os.getenv("GITHUB_RUN_ID") or f"train-{now():%Y%m%d%H%M%S}"
    df = features.add_targets(features.from_rows(store.read("weather_features")))
    if len(df) < 24 * (C.VAL_DAYS + 90):
        raise SystemExit(f"Only {len(df)} hours of features. Run scripts/backfill.py first.")
    train, val_start, val_end = split(df)
    log.info("train %s rows to %s | validate %s to %s", len(train), train.index[-1], val_start, val_end)

    try:
        lstm = LSTM().fit(train, C.OUTPUTS)
    except Exception:  # noqa: BLE001
        log.exception("LSTM training failed; continuing with the other models")
        lstm = None

    summary = []
    for metric, spec in C.METRICS.items():
        outs = spec["outputs"]
        models = {"naive_24h": Naive(outs)}
        for m in (Tabular("ridge"), Tabular("random_forest"), Sarimax()):
            try:
                models[m.name] = m.fit(train, outs)
            except Exception:  # noqa: BLE001
                log.exception("%s failed for %s", m.name, metric)
        if lstm:
            models["lstm"] = lstm.for_metric(outs)

        champion = None
        try:
            champion = store.load_model(metric)
        except Exception:  # noqa: BLE001
            log.exception("could not load the live model for %s", metric)
        if champion:
            models["champion"] = champion[0]

        actual = to_metric(metric, df.loc[val_start:val_end, [f"target_{o}" for o in outs]]
                           .set_axis(outs, axis=1))
        preds = {}
        for name, m in models.items():
            try:
                preds[name] = to_metric(metric, predict_val(m, df, val_start, val_end))
            except Exception:  # noqa: BLE001
                log.exception("%s could not predict %s", name, metric)
        table = pd.DataFrame(preds).assign(actual=actual).dropna()   # same hours for every model
        if table.empty:
            log.warning("no usable validation rows for %s, skipped", metric)
            continue
        scores = {n: score(metric, table["actual"], table[n]) for n in preds}
        naive = scores["naive_24h"]["rmse"]
        candidates = {n: s for n, s in scores.items() if n not in ("naive_24h", "champion")}
        if not candidates:
            log.error("no model could be scored for %s", metric)
            continue
        best = min(candidates, key=lambda n: candidates[n]["rmse"])
        old = scores.get("champion", {}).get("rmse", np.nan)
        promote = not old == old or candidates[best]["rmse"] < old

        version = champion[1] if champion else 0
        if promote:
            version = store.save_model(metric, models[best], {
                **{k: v for k, v in scores[best].items() if v == v}, "naive_rmse": naive,
            }, f"{best} for {metric}; trained to {train.index[-1]:%Y-%m-%d %H}Z; {reason}")
        t = now()
        store.write("model_metrics", pd.DataFrame([dict(
            row_id=f"{run_id}|{metric}|{n}", created_at=t, run_id=run_id, metric=metric,
            model_name=n if n != "champion" else f"live v{champion[1]} ({champion[0].name})", **s,
            naive_rmse=naive, skill=1 - s["rmse"] / naive if naive > 1e-9 else np.nan,
            champion_rmse=old, selected=n == best, promoted=promote and n == best,
            version=version if n == best and promote else (champion[1] if n == "champion" else 0),
            train_rows=len(train), val_rows=len(table), val_start=val_start, reason=reason)
            for n, s in scores.items()]))

        live = models[best] if promote else models["champion"]
        tab = live if isinstance(live, Tabular) else models[
            min((n for n in candidates if n in ("ridge", "random_forest")), key=lambda n: candidates[n]["rmse"])]
        try:
            store.write("shap_importance", shap_table(metric, tab, train, df.iloc[[-1]], tab is live))
        except Exception:  # noqa: BLE001
            log.exception("SHAP failed for %s", metric)
        summary.append(dict(metric=metric, best=best, rmse=scores[best]["rmse"], naive=naive,
                            live_rmse=old, promoted=promote, version=version))

    store.write("drift_reference", drift.make_reference(train).assign(created_at=now()))
    store.flush()
    result = pd.DataFrame(summary)
    print(result.round(3).to_string(index=False))
    return result
