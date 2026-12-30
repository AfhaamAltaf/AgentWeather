"""AgentWeather dashboard:  streamlit run dashboard.py
It only reads the Feature Store, so it needs no model files and starts quickly."""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:     # Streamlit Cloud secrets -> environment, before config is imported
    for k, v in st.secrets.items():
        if isinstance(v, (str, int, float)):
            os.environ[k] = str(v)
except Exception:  # noqa: BLE001 - no secrets file when running locally
    pass

from agentweather import config as C, eda, features  # noqa: E402
from agentweather.aqi import category  # noqa: E402
from agentweather.store import get_store, now  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9aa0a6"
ICON = {1: "🟡", 2: "🟠", 3: "🔴"}
st.set_page_config(f"AgentWeather {C.CITY}", "🌤️", layout="wide")


@st.cache_resource(ttl=3000)
def store():
    return get_store()


@st.cache_data(ttl=600, show_spinner="Loading…")
def table(name, days=None):
    since = None if days is None else now() - pd.Timedelta(days=days)
    try:
        return store().read(name, since=since)
    except Exception:  # noqa: BLE001 - a cached login can expire; reconnect once
        store.clear()
        return store().read(name, since=since)


def chart(fig, title, unit="", height=330, legend=False):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
                      hovermode="x unified", showlegend=legend, yaxis_title=unit or None, bargap=0.2,
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right"))
    st.plotly_chart(fig, width="stretch")


def label(m):
    return C.METRICS[m]["label"]


def fmt(m, v):
    if m == "wind_direction":
        return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((v + 22.5) // 45) % 8]
    u = C.METRICS[m]["unit"]
    return f"{v:.0f}" + (u if u in ("%", "") else f" {u}") if m not in ("temperature", "precipitation", "uv_index") \
        else f"{v:.1f} {u}".strip()


def local_time(df):
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.tz_convert(C.TZ).dt.tz_localize(None)
    return df


ledger = table("forecast_ledger", 10)
ledger = ledger[ledger["kind"] == "forecast"]
st.title(f"{C.CITY}: the next 24 hours")
if C.SIMULATE:
    st.warning("Demo mode. All weather on this page is simulated.")
if ledger.empty:
    st.info("No forecasts yet. Run the hourly pipeline first.")
    st.stop()

latest = ledger.sort_values("created_at").drop_duplicates(["metric", "target_time"], keep="last")
fc = latest.pivot(index="target_time", columns="metric", values="forecast")
fc = fc[fc.index >= now().floor("h")].tz_convert(C.TZ)
st.caption(f"Forecast last updated {ledger['created_at'].max().tz_convert(C.TZ):%d %b %Y, %H:%M} local time")
if fc.empty:
    st.error("The forecast is out of date. Check the hourly workflow on GitHub.")
    st.stop()
recent = eda.observed(features.from_rows(table("weather_features", 9)))
alerts = table("alerts", 30).sort_values("created_at", ascending=False)

tabs = st.tabs(["Forecast", "Agent activity", "Models", "Data exploration", "Drift and failures"])

with tabs[0]:
    active = alerts[alerts["end_time"] > now()]
    for a in active.itertuples():
        st.warning(f"{ICON[a.level]} **{a.severity}: {a.rule}.** "
                   + a.general_public.removeprefix(f"{a.severity}: {a.rule} in {C.CITY}. "))
    hi, lo = fc.max(), fc.min()
    cards = [("Temperature", f"{lo.temperature:.0f} to {hi.temperature:.0f} °C", ""),
             ("Air quality (US AQI)", f"{hi.aqi:.0f} peak", category(hi.aqi)),
             ("Rain", f"{fc.precipitation.sum():.1f} mm", f"{hi.rain_probability:.0f}% highest hourly chance"),
             ("Humidity", f"{lo.humidity:.0f} to {hi.humidity:.0f}%", ""),
             ("UV index", f"{hi.uv_index:.0f} peak", ""),
             ("Wind", f"{hi.wind_speed:.0f} km/h", f"peak, from the {fmt('wind_direction', fc.wind_direction[fc.wind_speed.idxmax()])}")]
    for col, (name, big, small) in zip(st.columns(6), cards):
        with col.container(border=True, height=135):
            st.caption(name)
            st.markdown(f"#### {big}")
            st.caption(small)
    left, right = st.columns([3, 2], gap="large")
    with right:
        reports = table("reports", 30).sort_values("created_at", ascending=False)
        if len(reports):
            r = reports.iloc[0]
            with st.container(border=True):
                st.subheader(r.headline, anchor=False)
                st.caption(f"{r.created_at.tz_convert(C.TZ):%d %b, %H:%M} · "
                           + ("written from a template" if r.written_by == "template" else f"written by {r.written_by}"))
                st.write(r.body)
    with left:
        m = st.selectbox("Metric", list(C.METRICS), format_func=label)
        past = recent[m].iloc[-48:]
        mode = "markers" if m == "wind_direction" else "lines"
        f = go.Figure([go.Scatter(x=past.index, y=past, name="Observed", mode=mode, line=dict(color=BLUE, width=2)),
                       go.Scatter(x=fc.index, y=fc[m], name="Forecast", mode=mode,
                                  line=dict(color=ORANGE, width=2, dash="dash"))])
        chart(f, f"{label(m)}: last 48 hours and next 24", C.METRICS[m]["unit"], 400, legend=True)
        with st.expander("All forecast values"):
            st.dataframe(fc.tz_localize(None)[list(C.METRICS)].round(1).rename(columns=label))

with tabs[1]:
    st.subheader("Alerts", anchor=False)
    if alerts.empty:
        st.info("No alerts in the last 30 days.")
    for a in alerts.head(8).itertuples():
        s, e = a.start_time.tz_convert(C.TZ), a.end_time.tz_convert(C.TZ)
        with st.expander(f"{ICON[a.level]} {a.severity}: {a.rule} · {s:%d %b %H:%M} to {e:%d %b %H:%M}", expanded=a.Index == alerts.index[0]):
            for who, text in (("General public", a.general_public), ("Sensitive groups", a.sensitive_groups),
                              ("Outdoor workers", a.outdoor_workers)):
                st.markdown(f"**{who}.** {text}")
            st.caption(f"Rule limit {a.threshold:g}, forecast peak {a.peak_value:.1f}. Wording by {a.written_by}.")
    st.subheader("Decisions", anchor=False)
    d = table("agent_decisions", 7).sort_values(["created_at", "row_id"], ascending=False)
    pick = st.multiselect("Agents", sorted(d["agent"].unique()))
    st.dataframe(local_time(d[d["agent"].isin(pick)] if pick else d)[["created_at", "agent", "decision", "detail"]].head(300),
                 hide_index=True, width="stretch")

with tabs[2]:
    mm = table("model_metrics")
    if mm.empty:
        st.info("No training run yet.")
    else:
        m = st.selectbox("Metric", list(C.METRICS), format_func=label, key="mm")
        last = mm[mm["run_id"] == mm.sort_values("created_at")["run_id"].iloc[-1]]
        t = last[last["metric"] == m].sort_values("rmse", ascending=False)
        l, r = st.columns(2, gap="large")
        with l:
            f = go.Figure(go.Bar(x=t["rmse"], y=t["model_name"], orientation="h", text=t["rmse"].map("{:.2f}".format),
                                 marker_color=[GREY if n == "naive_24h" else BLUE for n in t["model_name"]]))
            chart(f, "Validation RMSE (lower is better, grey = baseline)")
            st.dataframe(t[["model_name", "rmse", "mae", "r2", "skill", "selected", "promoted"]].iloc[::-1].round(3),
                         hide_index=True, width="stretch")
            st.caption("Skill is the share of the baseline's error removed: 0 = no better than repeating yesterday, 1 = perfect. "
                       "R² is empty when the real values never changed.")
        with r:
            sh = table("shap_importance")
            sh = sh[sh["metric"] == m].sort_values("importance")
            if len(sh):
                chart(go.Figure(go.Bar(x=sh["importance"], y=sh["feature"], orientation="h", marker_color=BLUE)),
                      f"What drives the {sh['model_name'].iloc[0]} forecast (mean |SHAP|)", height=430)
                st.caption("Average push on the forecast, in the metric's own unit."
                           + ("" if sh["is_champion"].iloc[0] else " The live model for this metric is a sequence model, "
                              "so this explains the best tabular model instead."))

with tabs[3]:
    @st.cache_data(ttl=6 * 3600, show_spinner="Loading history…")
    def history():
        return features.from_rows(store().read("weather_features"))
    h = history()
    obs = eda.observed(h)
    st.caption(f"{len(obs):,} hourly records from {obs.index[0]:%d %b %Y} to {obs.index[-1]:%d %b %Y}")
    m = st.selectbox("Metric", [x for x in C.METRICS if x != "wind_direction"], format_func=label, key="eda")
    s, unit = obs[m], C.METRICS[m]["unit"]
    daily, hr, mo, ac = s.resample("D").mean(), eda.by_hour(s), eda.by_month(s), eda.autocorr(s)
    chart(go.Figure(go.Scatter(x=daily.index, y=daily, line=dict(color=BLUE, width=1.5))), "Daily average", unit)
    a, b, c = st.columns(3)
    with a:
        n, edges = np.histogram(s.dropna(), 30)
        chart(go.Figure(go.Bar(x=(edges[1:] + edges[:-1]) / 2, y=n, marker_color=BLUE)), "Distribution", "hours")
    with b:
        chart(go.Figure([go.Scatter(x=hr.index, y=hr.high, line=dict(width=0), name="75th percentile"),
                         go.Scatter(x=hr.index, y=hr.low, line=dict(width=0), fill="tonexty", fillcolor="#cce3fd", name="25th percentile"),
                         go.Scatter(x=hr.index, y=hr["median"], line=dict(color=BLUE, width=2), name="Median")]),
              "By hour of day: median and middle half", unit)
    with c:
        chart(go.Figure(go.Bar(x=mo.index, y=mo, marker_color=BLUE)), "Average by month", unit)
    a, b = st.columns(2)
    with a:
        chart(go.Figure(go.Scatter(x=ac.index, y=ac, line=dict(color=BLUE, width=2))), "Correlation with earlier hours (lag in hours)", height=420)
    with b:
        k = eda.correlations(h)
        chart(go.Figure(go.Heatmap(z=k, x=k.columns, y=k.index, zmin=-1, zmax=1, text=k.round(2), texttemplate="%{text:.1f}",
                                   colorscale=[[0, "#257de0"], [.5, "#efefef"], [1, "#dc3c3d"]])), "Correlation between variables", height=420)
    st.dataframe(eda.summary(obs).round(2), hide_index=True, width="stretch")

with tabs[4]:
    dr = table("drift_log", 30).sort_values("created_at", ascending=False)
    calls, fails = table("agent_call_log", 30), table("failure_log", 30)
    c = st.columns(4)
    c[0].metric("Drift crossings, 30 days", int(dr["drifted"].sum()) if len(dr) else 0)
    c[1].metric("LLM attempts, 30 days", len(calls))
    c[2].metric("LLM attempts that failed", len(fails))
    c[3].metric("Median LLM time", f"{calls['latency_ms'].median() / 1000:.1f} s" if len(calls) else "n/a")
    st.subheader("Drift scores compared with their limits", anchor=False)
    if dr.empty:
        st.info("No drift checks logged yet.")
    else:
        t = dr.drop_duplicates(["metric", "drift_type"]).assign(
            check=lambda d: d["metric"] + " (" + d["drift_type"] + ")", share=lambda d: d["score"] / d["threshold"] * 100).sort_values("share")
        f = go.Figure(go.Bar(x=t["share"], y=t["check"], orientation="h", marker_color=np.where(t["drifted"], "#dc3c3d", BLUE),
                             text=[f"{v:.0f}%" + (" ⚠ drift" if x else "") for v, x in zip(t["share"], t["drifted"])]))
        f.add_vline(x=100, line_color="#666666", line_dash="dot")
        chart(f, "Latest score as % of its limit (100% = drift)", height=max(330, 28 * len(t) + 90))
        st.markdown("**Drift events**")
        ev = dr[dr["drifted"]]
        if len(ev):
            st.dataframe(local_time(ev)[["created_at", "metric", "drift_type", "score", "threshold", "action"]], hide_index=True, width="stretch")
        else:
            st.write("No check has crossed its limit.")
    st.subheader("Failed agent calls", anchor=False)
    if len(fails):
        st.dataframe(local_time(fails.sort_values("created_at", ascending=False))[
            ["created_at", "agent", "model", "error_type", "error", "fallback"]], hide_index=True, width="stretch")
    else:
        st.write("No failed calls.")
