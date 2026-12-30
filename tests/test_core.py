import json

import numpy as np
import pandas as pd
import pytest

from agentweather import config as C
from agentweather import drift, features, sources
from agentweather.agents import graph, llm, rules
from agentweather.aqi import us_aqi
from agentweather.models import Naive, Sarimax, Tabular, errors, score
from agentweather.store import LocalStore, now

END = pd.Timestamp("2026-12-01", tz="UTC")


@pytest.fixture(scope="module")
def raw():
    return sources.simulated(END - pd.Timedelta(days=120), END)


@pytest.fixture(scope="module")
def feats(raw):
    return features.build(raw)


def test_aqi_breakpoints():
    idx = pd.date_range(END, periods=24, freq="h")
    for pm, want in [(9.0, 50), (35.4, 100), (55.4, 150), (125.4, 200)]:
        assert us_aqi(pd.DataFrame({"pm2_5": pm}, index=idx)).iloc[-1] == pytest.approx(want, abs=.2)


def test_features_never_use_the_future(raw, feats):
    cut = raw.index[-200]
    early = features.build(raw.loc[:cut])
    pd.testing.assert_series_equal(early.iloc[-1], feats.loc[cut], check_exact=False)


def test_target_is_24_hours_ahead_and_newest_day_has_none(feats):
    t = features.add_targets(feats)
    assert t["target_temperature"].iloc[100] == feats["obs_temperature"].iloc[124]
    assert t["target_temperature"].iloc[-24:].isna().all()
    assert t["target_temperature"].iloc[-25:-24].notna().all()


def test_imputed_values_are_never_targets(raw):
    r = raw.copy()
    r.iloc[-60:-50, r.columns.get_loc("om_temperature")] = np.nan
    f = features.build(r)
    assert f["temperature"].iloc[-60:-50].notna().all() and f["obs_temperature"].iloc[-60:-50].isna().all()


def test_priority_fusion_falls_back(raw):
    r = raw.reindex(columns=features.RAW_COLS).copy()
    r["owm_temperature"] = 99.0
    r.iloc[5, r.columns.get_loc("om_temperature")] = np.nan
    f = features.fuse(r)["temperature"]
    assert f.iloc[5] == 99 and f.iloc[6] != 99


def test_sarimax_24h_shortcut_matches_statsmodels(feats):
    df = features.add_targets(feats).iloc[-24 * 70:]
    m = Sarimax().fit(df, ["temperature"])
    y = ((df["obs_temperature"] - m.scale["temperature"][0]) / m.scale["temperature"][1]).to_numpy()
    r = m._model(y, df.index).filter(m.params["temperature"])
    official = r.forecast(24, exog=m._exog(df.index[-24:] + pd.Timedelta(hours=24)))[-1]
    got = (m.predict(df)["temperature"].iloc[-1] - m.scale["temperature"][0]) / m.scale["temperature"][1]
    assert got == pytest.approx(official, abs=1e-6)


def test_wind_direction_error_wraps():
    assert list(errors("wind_direction", [350, 10], [10, 350])) == [20, -20]


def test_r2_undefined_when_nothing_changes():
    assert np.isnan(score("precipitation", [0, 0, 0], [0, 0, .1])["r2"])


def test_store_upserts_and_sees_unsaved_rows(tmp_path):
    s = LocalStore(tmp_path)
    row = dict(row_id="a", created_at=now(), feature="x", threshold=1.0, payload="")
    s.write("drift_reference", pd.DataFrame([row]))
    assert len(s.read("drift_reference")) == 1
    s.flush()
    s.write("drift_reference", pd.DataFrame([{**row, "threshold": 2.0}]))
    s.flush()
    assert LocalStore(tmp_path).read("drift_reference")["threshold"].tolist() == [2.0]


def test_rules_pick_highest_level():
    idx = pd.date_range(END, periods=3, freq="h")
    hits = rules.check(pd.DataFrame({"aqi": [90, 160, 310], "temperature": [20, 20, 20]}, index=idx))
    assert [(h["metric"], h["level"], h["start_time"]) for h in hits] == [("aqi", 3, idx[2])]


def test_number_check():
    llm.check_numbers("High of 31, AQI 160 from PM2.5 over 24 hours", "31.4 160")
    with pytest.raises(llm.LLMError):
        llm.check_numbers("High of 35", "31.4")


def test_drift_quiet_on_normal_data_and_loud_on_shift(feats):
    ref = drift.make_reference(feats)
    quiet = {f for f, v, t in drift.data_drift(feats, ref) if v > t}
    shifted = feats.assign(temperature=feats["temperature"] + 25)
    loud = {f for f, v, t in drift.data_drift(shifted, ref) if v > t}
    assert "temperature" not in quiet and "temperature" in loud


def _ready_store(path, monkeypatch, days=20):
    t = now().floor("h")
    f = features.build(sources.simulated(t - pd.Timedelta(days=days), t))
    return LocalStore(path), f


def test_graph_falls_back_when_model_and_llm_are_missing(tmp_path, monkeypatch):
    s, f = _ready_store(tmp_path, monkeypatch)
    f["aqi"] = 200.0                          # forces an alert through the naive fallback
    state = graph.run(s, f)
    s.flush()
    assert len(state["forecast"]) == 24 and set(state["forecast"]) == set(C.METRICS)
    assert s.read("alerts")["written_by"].eq("template").all() and len(s.read("alerts"))
    assert len(s.read("reports")) == 1 and len(s.read("failure_log")) > 0
    assert set(s.read("agent_decisions")["agent"]) == {"forecast", "alert", "report", "drift"}
    s2 = LocalStore(tmp_path)                 # next run: same hazard, so no second alert
    monkeypatch.setattr(graph, "now", lambda: now() + pd.Timedelta(seconds=2))
    assert graph.run(s2, f)["new_alerts"] == []


def test_good_llm_reply_is_used_and_invented_number_is_rejected(tmp_path, monkeypatch):
    s, f = _ready_store(tmp_path, monkeypatch)
    f["aqi"] = 200.0
    replies = iter([json.dumps({k: "Air will be unhealthy, reaching 200. Stay indoors." for k in
                                ("general_public", "sensitive_groups", "outdoor_workers")})])
    monkeypatch.setattr(llm, "_post", lambda *a: next(replies, "Headline\n" + "The high is 9999 degrees. " * 20))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    graph.run(s, f)
    assert s.read("alerts")["written_by"].iloc[0] == C.LLM_MODELS[0]
    assert s.read("reports")["written_by"].iloc[0] == "template"
    assert "rejected" in set(s.read("agent_call_log")["status"])


def test_model_drift_requests_training_once(tmp_path, monkeypatch):
    s, f = _ready_store(tmp_path, monkeypatch)
    hist = features.add_targets(f)
    model = Tabular("ridge").fit(hist, ["temperature"])
    s.save_model("temperature", model, {"rmse": 0.5}, "")
    past = f.index[-100:]
    s.write("forecast_ledger", pd.DataFrame(dict(
        row_id=[f"old{i}" for i in range(100)], kind="forecast", target_time=past, metric="temperature",
        created_at=past - pd.Timedelta(hours=24), forecast=f["obs_temperature"].iloc[-100:].to_numpy() + 10,
        model_name="ridge", model_version=1)))
    posts = []
    monkeypatch.setattr(graph.Agents, "_github", lambda self, path, body: posts.append(path) or True)
    first = graph.run(s, f)
    monkeypatch.setattr(graph, "now", lambda: now() + pd.Timedelta(seconds=2))
    graph.run(s, f)
    assert ("temperature", "model") in [(e[0], e[1]) for e in first["drift_events"]]
    assert posts == ["actions/workflows/train.yml/dispatches", "issues"]
    assert s.read("drift_log")["drifted"].any()


def test_naive_repeats_today(feats):
    assert Naive(["aqi"]).predict(feats)["aqi"].equals(feats["aqi"])
