"""EDA on every metric:  python scripts/eda.py   -> docs/eda/*.png and docs/eda/summary.md"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from agentweather import config as C, eda, features  # noqa: E402
from agentweather.store import get_store  # noqa: E402
from evaluate import md  # noqa: E402

BLUE = "#257de0"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ececec", "axes.axisbelow": True, "font.size": 9})


def main():
    feats = features.from_rows(get_store().read("weather_features"))
    obs, out = eda.observed(feats), C.ROOT / "docs" / "eda"
    out.mkdir(parents=True, exist_ok=True)
    tag = "  (SIMULATED DATA)" if C.SIMULATE else ""
    for m, spec in C.METRICS.items():
        s, unit = obs[m], spec["unit"]
        if s.notna().sum() < 100:
            continue
        circ = m == "wind_direction"
        fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), constrained_layout=True)
        fig.suptitle(f"{spec['label']} in {C.CITY}{f' ({unit})' if unit else ''}{tag}", fontsize=13)
        a = ax[0, 0]
        if circ:
            a.plot(s.index[::6], s[::6], ".", color=BLUE, ms=2)
        else:
            a.plot(s.resample("D").mean(), color=BLUE, lw=1.2)
        a.set_title("Every sixth hour" if circ else "Daily average")
        a = ax[0, 1]
        a.hist(s.dropna(), bins=36 if circ else 40, color=BLUE, edgecolor="white", linewidth=.8)
        a.set_title("Distribution of hourly values")
        a.set_ylabel("hours")
        a = ax[1, 0]
        if circ:
            a.hist2d(*zip(*[(t.month, v) for t, v in s.dropna().items()]), bins=[12, 16], cmap="Blues")
            a.set_title("Direction by month")
        else:
            h = eda.by_hour(s)
            a.fill_between(h.index, h.low, h.high, color="#cce3fd", label="middle half of days")
            a.plot(h["median"], color=BLUE, lw=2, label="median")
            a.legend(frameon=False)
            a.set_title("By hour of day (local time)")
        a = ax[1, 1]
        if circ:
            a.axis("off")
        else:
            mo = eda.by_month(s)
            a.bar(mo.index, mo.values, color=BLUE, width=.7)
            a.set_xticks(range(1, 13))
            a.set_title("Average by month")
        fig.savefig(out / f"{m}.png", dpi=130)
        plt.close(fig)
    text = f"# EDA summary for {C.CITY}{tag}\n\n{len(obs)} hours, {obs.index[0]:%d %b %Y} to {obs.index[-1]:%d %b %Y}\n\n"
    (out / "summary.md").write_text(text + md(eda.summary(obs)) + "\n", encoding="utf-8")
    print(text + eda.summary(obs).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
