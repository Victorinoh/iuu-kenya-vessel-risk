"""30_figure9_analyst_agreement.py - Figure 9 (agreement between model rankings and analyst ratings, vessels with
sufficient data), naval vessel excluded from the 2025 ratings (n = 17); 2021-2024 ratings unchanged (n = 18).
Values from outputs\\26_log.txt (2025) and outputs\\13_log.txt / 14_log.txt (2021-2024).
Run from the project root:  python scripts\\30_figure9_analyst_agreement.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 11})
OUT = Path(__file__).resolve().parent.parent / "outputs" / "figures" / "Figure_9_analyst_agreement_updated.png"
OUT.parent.mkdir(parents=True, exist_ok=True)
rows = [("Frozen mixed-fleet model", 0.246, 0.351),
        ("Fishing-vessel benchmark", 0.055, None),
        ("… without port visits", 0.282, None),
        ("… without port visits, with location", 0.498, 0.161),
        ("… with port visits and location", 0.245, None),
        ("EEZ-only sensitivity model", 0.537, 0.261)]
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#c9c7c1"
fig, ax = plt.subplots(figsize=(6.6, 3.4), dpi=200)
for y, (lab, r25, r21) in enumerate(rows):
    if r21 is not None:
        ax.plot([r25, r21], [y, y], color=GREY, lw=2.5, zorder=1)
        ax.scatter(r21, y, marker="s", s=70, facecolor="white", edgecolor=ORANGE, linewidth=2.2, zorder=3)
    ax.scatter(r25, y, s=70, facecolor="white", edgecolor=BLUE, linewidth=2.2, zorder=3)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], color="#444444")
ax.invert_yaxis()
ax.axvline(0, color="#555555", lw=1)
ax.set_xlim(-0.05, 0.7)
ax.grid(axis="x", color="#e4e3df", lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlabel("Spearman ρ with analyst suspicion rating (vessels with sufficient data)", fontsize=10.5)
h1 = ax.scatter([], [], s=60, facecolor="white", edgecolor=BLUE, linewidth=2, label="2025 ratings, n = 17")
h2 = ax.scatter([], [], marker="s", s=60, facecolor="white", edgecolor=ORANGE, linewidth=2, label="2021–2024 ratings, n = 18 (pre-specified)")
fig.legend(handles=[h1, h2], loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.6, -0.01))
fig.subplots_adjust(left=0.37, right=0.97, top=0.97, bottom=0.27)
fig.savefig(OUT, dpi=200)
print("saved", OUT)
