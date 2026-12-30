"""US EPA AQI from hourly concentrations in µg/m³ (2024 PM2.5 breakpoints)."""
import numpy as np
import pandas as pd

AQI = [0, 50, 100, 150, 200, 300, 500]
# pollutant -> (µg/m³ per reporting unit at 25 °C, averaging hours, upper breakpoints)
RULES = {
    "pm2_5":            (1.0,    24, [0, 9.0, 35.4, 55.4, 125.4, 225.4, 325.4]),
    "pm10":             (1.0,    24, [0, 54, 154, 254, 354, 424, 604]),
    "ozone":            (1962.0,  8, [0, .054, .070, .085, .105, .200, .404]),   # ppm
    "nitrogen_dioxide": (1.88,    1, [0, 53, 100, 360, 649, 1249, 2049]),        # ppb
    "sulphur_dioxide":  (2.62,    1, [0, 35, 75, 185, 304, 604, 1004]),          # ppb
    "carbon_monoxide":  (1145.0,  8, [0, 4.4, 9.4, 12.4, 15.4, 30.4, 50.4]),     # ppm
}


def us_aqi(df):
    """Highest sub-index per hour. Needs PM2.5; needs 75% of the hours in each average."""
    subs = {}
    for name, (factor, hours, bp) in RULES.items():
        if name not in df:
            continue
        avg = (df[name] / factor).rolling(hours, min_periods=max(1, int(hours * .75))).mean()
        subs[name] = pd.Series(np.interp(avg, bp, AQI), index=df.index).where(avg.notna())
    out = pd.DataFrame(subs)
    return out.max(axis=1).where(out["pm2_5"].notna()).round(1)


def category(aqi):
    for top, name in zip(AQI[1:], ["Good", "Moderate", "Unhealthy for sensitive groups",
                                   "Unhealthy", "Very unhealthy", "Hazardous"]):
        if aqi <= top:
            return name
    return "Hazardous"
