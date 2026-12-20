"""29_figure8_risk_categories.py - Figure 8 (reported risk categories, frozen model vs fishing-vessel alternatives),
with government and naval vessels excluded. Run from the project root:  python scripts\\29_figure8_risk_categories.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import pandas as pd

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 11})
from pathlib import Path
BASE = Path(__file__).resolve().parent.parent
B = str(BASE / "outputs" / "tables") + "/"
STATE = {"7dee9e029-9c41-8ce5-d2d1-7da588b1fbe2"}          # KNS SHUPAVU, not eligible
ORDER = ["Very High", "High", "Medium", "Low", "Insufficient data"]
COL = {"Very High": "#0d366b", "High": "#1c5cab", "Medium": "#3987e5", "Low": "#86b6ef", "Insufficient data": "#c9c7c1"}
TXT = {"Very High": "white", "High": "white", "Medium": "white", "Low": "#111111", "Insufficient data": "#111111"}

k = pd.read_csv(B + "12_kenya_2025_comparison.csv", dtype={"vessel_id": str})
k = k[~k["vessel_id"].isin(STATE)]
k6 = pd.read_csv(B + "12_kenya_2026_comparison.csv", dtype={"vessel_id": str})
k6 = k6[~k6["vessel_id"].isin(STATE)]
cnt = lambda d, c: [int((d[c] == b).sum()) for b in ORDER]
top = [("Frozen mixed-fleet model", cnt(k, "band_reported")),
       ("Fishing-vessel benchmark", cnt(k, "bench_band")),
       ("… without port visits", cnt(k, "bench_np_band")),
       ("… without port visits, with location", cnt(k, "loc_band")),
       ("… with port visits and location", cnt(k, "loc_p_band"))]
bot = [("Frozen mixed-fleet model", cnt(k6, "band_reported")),
       ("Benchmark without port visits, with location", cnt(k6, "loc_band"))]
for lab, v in top + bot:
    print(f"{lab:<48} {v}  total {sum(v)}")

fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.9, 3.75), dpi=200, sharex=True,
                             gridspec_kw={"height_ratios": [5, 2], "hspace": 0.38})


def draw(ax, rows, title):
    for y, (lab, vals) in enumerate(rows):
        left = 0
        for b, v in zip(ORDER, vals):
            if v:
                ax.barh(y, v, left=left, color=COL[b], height=0.68, edgecolor="white", linewidth=1.2)
                if v >= 2:
                    ax.text(left + v / 2, y, str(v), ha="center", va="center", color=TXT[b], fontsize=10.5)
            left += v
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color="#444444")
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=12, pad=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.tick_params(axis="y", length=4, color="#555555")
    ax.set_xlim(0, 35)


n25 = len(k)
draw(a1, top, f"2025 primary population ({n25} GFW identities)")
draw(a2, bot, f"January–October 2026 primary population ({len(k6)} vessels)")
a1.tick_params(axis="x", length=4, color="#555555", labelbottom=False)
a2.tick_params(axis="x", length=4, color="#555555", labelcolor="#444444")
a2.set_xticks(range(0, 36, 5))
a2.set_xlabel("Number of vessels", fontsize=12)
handles = [plt.Rectangle((0, 0), 1, 1, color=COL[b]) for b in ORDER]
fig.legend(handles, ORDER, loc="lower right", ncol=5, frameon=False, fontsize=10.5,
           bbox_to_anchor=(0.99, -0.02), handlelength=1.3, columnspacing=2.2)
fig.subplots_adjust(left=0.445, right=0.955, top=0.93, bottom=0.22)
fig.savefig(BASE / "outputs" / "figures" / "Figure_8_risk_categories_updated.png", dpi=200)
print("saved")
