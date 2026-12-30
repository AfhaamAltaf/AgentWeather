"""The agent layer: four LangGraph nodes that share one state.

    forecast -> alert -> (report, if a new alert or the daily report is due) -> drift -> end

State that must survive between runs (last report day, last training request) is saved as a
kind='state' row in the Forecast Ledger.
"""
import json
import logging
import os
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, START, StateGraph

from .. import config as C
from .. import drift as drift_math
from ..aqi import category
from ..models import Naive, errors, to_metric
from ..store import now
from . import rules
from .llm import LLM, LLMError, check_numbers

log = logging.getLogger("agents")


class State(TypedDict, total=False):
    run_id: str
    features: Any            # hourly feature frame, newest row last
    source_errors: list
    memory: dict             # carried between runs
    forecast: Any            # index = target hour, one column per metric
    models: dict             # metric -> (name, version, validation rmse)
    new_alerts: list
    active_alerts: list
    drift_events: list


def local(t):
    return pd.Timestamp(t).tz_convert(C.TZ)


def clock(t):
    return f"{local(t):%a %H:%M}"


def show(metric, v):
    if metric == "wind_direction":
        return ["north", "north-east", "east", "south-east", "south", "south-west", "west",
                "north-west"][int((v + 22.5) // 45) % 8]
    digits = 1 if metric in ("temperature", "precipitation", "uv_index") else 0
    unit = C.METRICS[metric]["unit"]
    return f"{v:.{digits}f}" + (unit if unit in ("%", "") else f" {unit}")


class Agents:
    def __init__(self, store, run_id):
        self.store, self.run_id, self.n = store, run_id, 0
        self.llm = LLM(store, run_id)

    def decide(self, agent, decision, detail=""):
        """Every agent decision is logged."""
        self.n += 1
        log.info("[%s] %s %s", agent, decision, detail)
        self.store.write("agent_decisions", pd.DataFrame([dict(
            row_id=f"{self.run_id}|{self.n}", created_at=now(), run_id=self.run_id, agent=agent,
            decision=decision, detail=str(detail)[:1000])]))

    # ------------------------------------------------------------------ 1
    def forecast(self, s: State):
        df = s["features"]
        age = (now() - df[[f"obs_{o}" for o in ("temperature", "aqi")]].dropna(how="all").index[-1]) / pd.Timedelta(hours=1)
        if age > 3:
            self.decide("forecast", "stale_data", f"newest observation is {age:.0f} hours old")
        out, models = {}, {}
        for metric, spec in C.METRICS.items():
            name, version, val_rmse = "naive_24h", 0, np.nan
            pred = None
            try:
                live = self.store.load_model(metric)
                if live is None:
                    raise RuntimeError("no trained model yet")
                pred = to_metric(metric, live[0].predict(df)).iloc[-C.HORIZON:]
                if pred.isna().all():
                    raise RuntimeError("model returned no values")
                name, version, val_rmse = live[0].name, live[1], live[2].get("rmse", np.nan)
            except Exception as e:  # noqa: BLE001
                self.decide("forecast", "fallback_to_naive", f"{metric}: {type(e).__name__}: {e}")
                pred = to_metric(metric, Naive(spec["outputs"]).predict(df)).iloc[-C.HORIZON:]
            pred.index = pred.index + pd.Timedelta(hours=C.HORIZON)
            out[metric], models[metric] = pred, (name, version, val_rmse)
        fc = pd.DataFrame(out)

        rows = fc.rename_axis("target_time").reset_index().melt("target_time", var_name="metric",
                                                                value_name="forecast").dropna()
        rows["model_name"] = rows["metric"].map(lambda m: models[m][0])
        rows["model_version"] = rows["metric"].map(lambda m: models[m][1])
        rows["unit"] = rows["metric"].map(lambda m: C.METRICS[m]["unit"])
        rows["row_id"] = (rows["metric"] + "|" + rows["target_time"].dt.strftime("%Y%m%d%H") + "|"
                          + rows["model_name"] + "|v" + rows["model_version"].astype(str))
        known = self.store.read("forecast_ledger", since=fc.index[0])
        rows = rows[~rows["row_id"].isin(known["row_id"])]     # never rewrite an old forecast
        self.store.write("forecast_ledger", rows.assign(kind="forecast", created_at=now(), payload=""))
        self.decide("forecast", "forecast_saved", f"{len(rows)} new values for {fc.index[0]:%d %b %H}Z to "
                    f"{fc.index[-1]:%d %b %H}Z; " + ", ".join(f"{m}={n} v{v}" for m, (n, v, _) in models.items()))
        return {"forecast": fc, "models": models}

    # ------------------------------------------------------------------ 2
    def alert(self, s: State):
        future = s["forecast"][s["forecast"].index >= now().floor("h")]
        active = rules.check(future)
        recent = self.store.read("alerts", since=now() - pd.Timedelta(days=3))
        done = {}       # (metric, local day) -> highest level already sent
        for r in recent.itertuples():
            k = (r.metric, local(r.start_time).date())
            done[k] = max(done.get(k, 0), r.level)
        new = []
        for a in active:
            if done.get((a["metric"], local(a["start_time"]).date()), 0) >= a["level"]:
                continue          # already sent today at this level or higher
            texts, author = self._write_alert(a)
            day = f"{local(a['start_time']):%Y%m%d}"
            row = {**a, **texts, "written_by": author, "created_at": now(),
                   "row_id": f"{a['metric']}|{day}|{a['level']}"}
            self.store.write("alerts", pd.DataFrame([row]))
            new.append(row)
            self.decide("alert", "alert_sent", f"{a['severity']}: {a['rule']}, peak {show(a['metric'], a['peak_value'])}")
        if not new:
            self.decide("alert", "no_new_alert", f"{len(active)} active hazards, all already sent" if active
                        else "no metric crossed a hazard limit")
        return {"new_alerts": new, "active_alerts": active}

    def _write_alert(self, a):
        advice = rules.advice_for(a["metric"], a["direction"])
        facts = (f"{a['severity']}: {a['rule']} in {C.CITY}. {C.METRICS[a['metric']]['label']} is forecast to "
                 f"reach {show(a['metric'], a['peak_value'])}; the hazard runs from {clock(a['start_time'])} to {clock(a['end_time'])}.")
        keys = ("general_public", "sensitive_groups", "outdoor_workers")
        user = facts + "\nApproved advice:\n" + "\n".join(f"{k}: {v}" for k, v in zip(keys, advice))

        def parse(text):
            j = json.loads(text)
            if not all(isinstance(j.get(k), str) and 20 <= len(j[k]) <= 500 for k in keys):
                raise LLMError("reply is missing an audience or has the wrong length")
            check_numbers(" ".join(j[k] for k in keys), user)
            return {k: j[k].strip() for k in keys}
        return self.llm.ask(
            "alert", "You write short, calm public weather alerts. Use only the facts and advice given. Never add "
            "numbers, medical claims or new advice. Reply with JSON: general_public, sensitive_groups and "
            "outdoor_workers, each one or two plain sentences that state the hazard, its time and the advice.",
            user, parse, lambda: {k: f"{facts} {v}" for k, v in zip(keys, advice)}, json_mode=True)

    # ------------------------------------------------------------------ 3
    def report_due(self, s: State):
        t = local(now())
        daily = t.hour >= C.REPORT_HOUR_LOCAL and s["memory"].get("last_report_day") != str(t.date())
        return "report" if s["new_alerts"] or daily else "drift"

    def report(self, s: State):
        future = s["forecast"][s["forecast"].index >= now().floor("h")]
        f = future if len(future) else s["forecast"]
        hi, lo = f.max(), f.min()
        facts = [
            f"City: {C.CITY}. Period: {clock(f.index[0])} to {clock(f.index[-1])}.",
            f"Temperature: low {show('temperature', lo.temperature)}, high {show('temperature', hi.temperature)} "
            f"around {local(f.temperature.idxmax()):%H:%M}.",
            f"Air quality: AQI from {show('aqi', lo.aqi)} to {show('aqi', hi.aqi)}, at worst {category(hi.aqi)}.",
            f"Rain: total {show('precipitation', f.precipitation.sum())}, highest hourly chance "
            f"{show('rain_probability', hi.rain_probability)}.",
            f"Humidity: {show('humidity', lo.humidity)} to {show('humidity', hi.humidity)}.",
            f"UV index: peak {show('uv_index', hi.uv_index)}.",
            f"Wind: up to {show('wind_speed', hi.wind_speed)}, from the "
            f"{show('wind_direction', f.wind_direction[f.wind_speed.idxmax()])} at its strongest."]
        warn = [f"{a['severity']}: {a['rule']}, {clock(a['start_time'])} to {clock(a['end_time'])}" for a in s["active_alerts"]]
        facts.append("Alerts: " + ("; ".join(warn) if warn else "none") + ".")
        facts = "\n".join(facts)

        def parse(text):
            head, _, body = text.replace("**", "").replace("#", "").strip().partition("\n")
            if len(body.split()) < 60 or len(head) > 140:
                raise LLMError("report is too short or has no headline")
            check_numbers(text, facts)
            return dict(headline=head.strip(), body=body.strip())

        def template():
            first = s["active_alerts"][0]["rule"] if warn else f"Highs near {show('temperature', hi.temperature)}"
            lines = facts.split("\n")
            return dict(headline=f"{first} in {C.CITY} over the next 24 hours", body="\n\n".join(lines[1:]))
        text, author = self.llm.ask(
            "report", "You are a newspaper weather writer. Write a headline on the first line, then a report of 120 to "
            "180 words in short paragraphs. Lead with any alert. Cover temperature, air quality, rain, humidity, UV and "
            "wind. Use only the facts given, copy numbers exactly, and add no others. Plain text, no markdown.",
            facts, parse, template)
        trigger = "new_alert" if s["new_alerts"] else "daily"
        self.store.write("reports", pd.DataFrame([dict(row_id=self.run_id, created_at=now(), trigger=trigger,
                                                       written_by=author, **text)]))
        self.decide("report", "report_published", f"{trigger}, written by {author}")
        return {"memory": {**s["memory"], "last_report_day": str(local(now()).date())}}

    # ------------------------------------------------------------------ 4
    def drift(self, s: State):
        checks = []      # metric, type, score, threshold
        ref = self.store.read("drift_reference")
        for f, score, limit in drift_math.data_drift(s["features"], ref) if len(ref) else []:
            checks.append((f, "data", score, limit))
        checks += self._model_drift(s)
        crossed = [c for c in checks if c[2] > c[3]]
        memory, action, t = dict(s["memory"]), "none", now()
        if crossed:
            last = memory.get("last_training_request")
            if last and t - pd.Timestamp(last) < pd.Timedelta(hours=C.DRIFT_COOLDOWN_HOURS):
                action = "waiting: training already requested in the last day"
            else:
                what = "; ".join(f"{m} {k} drift {v:.2f} (limit {x:.2f})" for m, k, v, x in crossed)
                action = f"{self._request_training(what)}; {self._alert_team(what)}"
                if "training requested" in action:
                    memory["last_training_request"] = str(t)
            self.decide("drift", "drift_detected", ", ".join(f"{c[0]} ({c[1]})" for c in crossed) + " -> " + action)
        else:
            self.decide("drift", "no_drift" if checks else "not_enough_data", f"{len(checks)} checks")
        # Log crossings every time, and the full score table once a day for the dashboard.
        full = memory.get("last_drift_table") != str(t.date())
        if full and checks:
            memory["last_drift_table"] = str(t.date())
        rows = [dict(row_id=f"{self.run_id}|{m}|{k}", created_at=t, run_id=self.run_id, metric=m, drift_type=k,
                     score=v, threshold=x, drifted=v > x, action=action if v > x else "none")
                for m, k, v, x in checks if full or v > x]
        self.store.write("drift_log", pd.DataFrame(rows))
        return {"memory": memory, "drift_events": crossed}

    def _model_drift(self, s):
        """Recent RMSE of real past forecasts, divided by the model's validation RMSE."""
        since = now() - pd.Timedelta(hours=C.DRIFT_WINDOW_HOURS)
        led = self.store.read("forecast_ledger", since=since)
        led = led[(led["kind"] == "forecast") & (led["target_time"] <= now())]
        if led.empty:
            return []
        obs = s["features"][[f"obs_{o}" for o in C.OUTPUTS]].set_axis(C.OUTPUTS, axis=1)
        out = []
        for metric, (name, version, rmse) in s["models"].items():
            d = led[(led["metric"] == metric) & (led["model_name"] != "naive_24h")]
            d = d.sort_values("created_at").drop_duplicates("target_time")   # first forecast made for each hour
            actual = to_metric(metric, obs).reindex(pd.DatetimeIndex(d["target_time"]))
            e = errors(metric, actual.to_numpy(), d["forecast"].to_numpy())
            e = e[np.isfinite(e)]
            if len(e) >= C.MODEL_DRIFT_MIN_PAIRS and np.isfinite(rmse):
                scale = 100 if metric == "rain_probability" else 1
                usual = max(rmse, C.METRICS[metric]["floor"] * scale)
                out.append((metric, "model", float(np.sqrt((e ** 2).mean())) / usual, C.MODEL_DRIFT_RATIO))
        return out

    def _github(self, path, body):
        repo, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_TOKEN")
        if C.SIMULATE or not (repo and token):
            return False
        r = requests.post(f"https://api.github.com/repos/{repo}/{path}", json=body, timeout=30,
                          headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        r.raise_for_status()
        return True

    def _request_training(self, why):
        try:
            ok = self._github("actions/workflows/train.yml/dispatches",
                              {"ref": os.getenv("GITHUB_REF_NAME", "main"), "inputs": {"reason": f"drift: {why}"[:900]}})
            return "training requested" if ok else "training not requested (not running on GitHub)"
        except Exception as e:  # noqa: BLE001
            return f"training request failed ({type(e).__name__})"

    def _alert_team(self, why):
        sent = []
        try:
            if self._github("issues", {"title": f"Drift detected in {C.CITY} forecasts", "body": why}):
                sent.append("GitHub issue")
        except Exception as e:  # noqa: BLE001
            log.warning("issue: %s", type(e).__name__)
        if C.TEAM_WEBHOOK_URL and not C.SIMULATE:
            try:
                m = f"AgentWeather drift alert: {why}"
                requests.post(C.TEAM_WEBHOOK_URL, json={"text": m, "content": m[:1900]}, timeout=20).raise_for_status()
                sent.append("webhook")
            except Exception as e:  # noqa: BLE001
                log.warning("webhook: %s", type(e).__name__)
        return "team alerted by " + " and ".join(sent) if sent else "team not alerted (no channel available)"

    def build(self):
        g = StateGraph(State)
        for name in ("forecast", "alert", "report", "drift"):
            g.add_node(name + "_agent", getattr(self, name))
        g.add_edge(START, "forecast_agent")
        g.add_edge("forecast_agent", "alert_agent")
        g.add_conditional_edges("alert_agent", self.report_due, {"report": "report_agent", "drift": "drift_agent"})
        g.add_edge("report_agent", "drift_agent")
        g.add_edge("drift_agent", END)
        return g.compile()


def load_memory(store):
    led = store.read("forecast_ledger", since=now() - pd.Timedelta(days=7))
    rows = led[led["kind"] == "state"]
    return json.loads(rows.sort_values("created_at").iloc[-1]["payload"]) if len(rows) else {}


def run(store, feats, source_errors=()):
    t = now()
    run_id = f"{t:%Y%m%d%H%M%S}"
    agents = Agents(store, run_id)
    for name, e in source_errors:
        agents.decide("ingest", "source_failed", f"{name}: {e}")
    state = agents.build().invoke({"run_id": run_id, "features": feats, "source_errors": list(source_errors),
                                   "memory": load_memory(store)})
    store.write("forecast_ledger", pd.DataFrame([dict(
        row_id=f"state|{run_id}", kind="state", target_time=t, created_at=t, metric="", forecast=np.nan,
        model_name="", model_version=0, unit="", payload=json.dumps(state["memory"]))]))
    return state
