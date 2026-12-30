"""Fixed hazard rules. The Alert Agent uses these; the LLM never decides whether to alert.

Level: 1 advisory, 2 warning, 3 emergency.
AQI cut-offs are the US EPA category limits and UV cut-offs are the WHO categories. Wind follows
the Beaufort scale. Heat, cold, rain and humidity limits are our own choices: change them to suit
your city and explain the choice in the report.
"""
import pandas as pd

SEVERITY = {1: "Advisory", 2: "Warning", 3: "Emergency"}
# metric -> list of (level, 'above'/'below', limit, short name)
RULES = {
    "aqi": [(1, "above", 101, "Air unhealthy for sensitive groups"), (2, "above", 151, "Unhealthy air"),
            (3, "above", 301, "Hazardous air")],
    "temperature": [(1, "above", 38, "Hot conditions"), (2, "above", 42, "Extreme heat"),
                    (3, "above", 47, "Dangerous heat"), (1, "below", 6, "Cold conditions"),
                    (2, "below", 0, "Freezing conditions")],
    "precipitation": [(1, "above", 4, "Heavy rain"), (2, "above", 10, "Very heavy rain"),
                      (3, "above", 30, "Extreme rain and flood risk")],
    "rain_probability": [(1, "above", 70, "Rain likely")],
    "humidity": [(1, "above", 90, "Very humid air"), (1, "below", 15, "Very dry air")],
    "uv_index": [(1, "above", 6, "High UV"), (2, "above", 8, "Very high UV"), (3, "above", 11, "Extreme UV")],
    "wind_speed": [(1, "above", 39, "Strong wind"), (2, "above", 62, "Gale-force wind"),
                   (3, "above", 89, "Storm-force wind")],
}
ADVICE = {   # metric -> (general public, sensitive groups, outdoor workers)
    "aqi": ("Cut back on long or hard outdoor activity and keep windows closed.",
            "Children, older adults and people with heart or lung conditions should stay indoors where possible.",
            "Wear a well-fitted N95 or KN95 mask and take regular breaks indoors."),
    "hot": ("Drink water often and avoid the sun at the hottest time of day.",
            "Older adults, young children and pregnant women should stay somewhere cool; check on them often.",
            "Move heavy work to cooler hours, and take shaded rest and water breaks."),
    "cold": ("Dress in warm layers.", "Keep older adults and babies in a warm room.",
             "Wear warm, dry layers and take breaks somewhere warm."),
    "precipitation": ("Avoid flooded roads and allow extra travel time.",
                      "People who need help to move around should avoid travel and keep a phone charged.",
                      "Stop work near open drains, exposed wiring and unstable ground."),
    "rain_probability": ("Carry an umbrella and allow extra travel time.",
                         "Take care on slippery ground.", "Cover tools and electrical equipment."),
    "humid": ("Drink water and slow down if you feel overheated.",
              "People with asthma or heart conditions should stay in a ventilated or cooled room.",
              "Take extra water and rest breaks, because sweat cools you less in humid air."),
    "dry": ("Drink water regularly.", "People with asthma or dry eyes should limit time outdoors.",
            "Drink water often and protect your eyes from dust."),
    "uv_index": ("Use sunscreen, a hat and sunglasses, and find shade around midday.",
                 "Children and people with fair or sensitive skin should avoid the midday sun.",
                 "Cover your arms and neck, reapply sunscreen and work in shade around midday."),
    "wind_speed": ("Secure loose items and stay away from trees and billboards.",
                   "Stay indoors if you are unsteady on your feet.",
                   "Stop work at height and crane lifting."),
}


def advice_for(metric, direction):
    key = {("temperature", "above"): "hot", ("temperature", "below"): "cold",
           ("humidity", "above"): "humid", ("humidity", "below"): "dry"}.get((metric, direction), metric)
    return ADVICE[key]


def check(forecast):
    """forecast: columns = metrics, index = hour. Returns the most severe hazard per metric."""
    found = []
    for metric, rules in RULES.items():
        if metric not in forecast:
            continue
        s, best = forecast[metric].dropna(), None
        for level, way, limit, name in rules:
            hit = s[s >= limit] if way == "above" else s[s <= limit]
            if len(hit) and (best is None or level > best["level"]):
                best = dict(metric=metric, level=level, severity=SEVERITY[level], rule=name, direction=way,
                            threshold=float(limit), start_time=hit.index[0],
                            end_time=hit.index[-1] + pd.Timedelta(hours=1),
                            peak_value=float(hit.max() if way == "above" else hit.min()))
        if best:
            found.append(best)
    return found
