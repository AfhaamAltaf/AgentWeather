"""Numbers for your report: live accuracy, alert quality, drift and LLM reliability.
Writes docs/live_metrics.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agentweather import config as C, features  # noqa: E402
from agentweather.agents.rules import RULES  # noqa: E402
from agentweather.models import score, to_metric  # noqa: E402
from agentweather.store import get_store, now  # noqa: E402


def md(df):
    df = df.copy()
    for c in df.select_dtypes("number"):
        df[c] = df[c].map(lambda v: "n/a" if pd.isna(v) else f"{v:.2f}".rstrip("0").rstrip("."))
    rows = [df.columns, ["---"] * len(df.columns), *df.astype(str).values.tolist()]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def main():
    store = get_store()
    led = store.read("forecast_ledger")
    led = led[(led["kind"] == "forecast") & (led["target_time"] <= now())]
    led = led.sort_values("created_at").drop_duplicates(["metric", "target_time"])
    # Only count true forecasts: made before the hour they describe.
    led = led[led["created_at"] < led["target_time"]]
    if led.empty:
        raise SystemExit("No forecast has reached its target hour yet. Run this again tomorrow.")
    feats = features.from_rows(store.read("weather_features", since=led["target_time"].min() - pd.Timedelta(days=2)))
    obs = feats[[f"obs_{o}" for o in C.OUTPUTS]].set_axis(C.OUTPUTS, axis=1)
    acc, quality = [], []
    for metric in C.METRICS:
        d = led[led["metric"] == metric].set_index("target_time")["forecast"].sort_index()
        actual = to_metric(metric, obs)
        t = pd.DataFrame(dict(f=d, a=actual.reindex(d.index), n=actual.shift(24).reindex(d.index))).dropna()
        if t.empty:
            continue
        m, n = score(metric, t.a, t.f), score(metric, t.a, t.n)
        acc.append(dict(metric=metric, hours=len(t), RMSE=m["rmse"], MAE=m["mae"], R2=m["r2"], naive_RMSE=n["rmse"]))
        ups = [r[2] for r in RULES.get(metric, []) if r[1] == "above"]
        if ups and metric != "rain_probability":
            f, a = t.f >= min(ups), t.a >= min(ups)
            hit, false, miss = int((f & a).sum()), int((f & ~a).sum()), int((~f & a).sum())
            quality.append(dict(metric=metric, limit=min(ups), hits=hit, false_alarms=false, misses=miss,
                                precision=hit / (hit + false) if hit + false else np.nan,
                                recall=hit / (hit + miss) if hit + miss else np.nan))
    calls, fails, dr = store.read("agent_call_log"), store.read("failure_log"), store.read("drift_log")
    al, rep = store.read("alerts"), store.read("reports")
    ok = (calls["status"] == "ok").mean() * 100 if len(calls) else np.nan
    text = [f"# Live metrics for {C.CITY}", f"Generated {now():%Y-%m-%d %H:%M} UTC."
            + (" **SIMULATED DATA, not real results.**" if C.SIMULATE else ""),
            "## Live forecast accuracy", md(pd.DataFrame(acc)) if acc else "No matched hours yet.",
            "## Alert quality, hour by hour at the lowest upper limit", md(pd.DataFrame(quality)) if quality else "None yet.",
            "## Agents", f"- Alerts sent: {len(al)} ({(al['written_by'] == 'template').sum()} from the template)",
            f"- Reports: {len(rep)} ({(rep['written_by'] == 'template').sum()} from the template)",
            f"- LLM calls: {len(calls)}, {ok:.0f}% ok, median latency "
            f"{calls['latency_ms'].median() if len(calls) else np.nan:.0f} ms",
            f"- LLM failures: {fails['error_type'].value_counts().to_dict() if len(fails) else 'none'}",
            f"- Drift crossings logged: {int(dr['drifted'].sum()) if len(dr) else 0}"]
    out = C.ROOT / "docs" / "live_metrics.md"
    out.write_text("\n\n".join(text) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
