"""Run this first. Tests each key and service and says what to fix. Prints no secrets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from agentweather import config as C, sources  # noqa: E402
from agentweather.agents.llm import _post  # noqa: E402

end = pd.Timestamp.now(tz="UTC").floor("h")
start = end - pd.Timedelta(days=2)


def hopsworks_roundtrip():
    from agentweather.store import HopsworksStore, now
    s = HopsworksStore()
    fg = s.fs.get_or_create_feature_group(name="setup_check", version=1, primary_key=["row_id"],
                                          event_time="created_at", online_enabled=False,
                                          time_travel_format=C.HOPSWORKS_FORMAT)
    stamp = f"{now():%Y%m%d%H%M%S}"
    fg.insert(pd.DataFrame({"row_id": [stamp], "created_at": [now()], "value": [1.0]}),
              write_options={"wait_for_job": True})
    if stamp not in set(fg.read()["row_id"].astype(str)):
        raise RuntimeError("wrote a row but could not read it back yet")
    s.mr.get_models("setup_check")
    return "write, read and model registry all work"


def live_model():
    _post(C.LLM_MODELS[0].strip(), "Reply with one word.", "Say ready", False)
    return C.LLM_MODELS[0]


checks = {
    "Open-Meteo weather": lambda: f"{len(sources.open_meteo_weather(start, end))} hours",
    "Open-Meteo history": lambda: f"{len(sources.open_meteo_weather(end - pd.Timedelta(days=700), end - pd.Timedelta(days=698)))} hours",
    "Open-Meteo air/UV": lambda: f"{int(sources.open_meteo_air(start, end)['om_uv_index'].notna().sum())} hours of UV",
    "OpenWeather air history": lambda: f"{len(sources.openweather_air(start, end))} hours",
    "OpenWeather current": lambda: f"{sources.openweather_now().iloc[0]['owm_temperature']:.1f} °C now",
    "AQICN station": lambda: f"AQI {sources.aqicn_now().iloc[0]['aqicn_aqi']:.0f} now",
    "LLM": live_model,
    "Hopsworks": hopsworks_roundtrip,
}
bad = 0
print(f"City: {C.CITY} ({C.LAT}, {C.LON}), {C.TZ}\n")
for name, f in checks.items():
    try:
        print(f"OK    {name}: {f()}")
    except Exception as e:  # noqa: BLE001
        bad += 1
        print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:300]}")
        if name == "Hopsworks":
            print("      If the error mentions delta, datanode or a load balancer, set HOPSWORKS_FORMAT=HUDI.")
            print("      On Windows, run this through the 'Setup check' workflow on GitHub instead.")
sys.exit(1 if bad else 0)
