"""Figure 3 of the white paper from results/equal_hours_report.json.

  python make_figures.py      (writes fig3_equal_hours.pdf and .png next to this file)
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = json.loads((HERE.parents[1] / "results/equal_hours_report.json").read_text())
JEPA, VLM = "#257de0", "#f47230"                 # categorical slots 1 and 2 of the default palette
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": TEXT, "font.family": "DejaVu Sans", "pdf.fonttype": 42})

rows = [f"{r['config']}-cut, {r['shape']}, {r['dir']}" for r in R]
panels = [("a. Same five candidates, same training hours", "jepa", "Shred-JEPA", "vlm_hours", "VLM (Qwen3.5-2B + LoRA)", "jepa - vlm_hours"),
          ("b. Whole page, similar total hours", "jepa_long page", "Shred-JEPA long", "vlm_hours+ranker page", "VLM + ranker",
           "jepa_long page - (vlm_hours+ranker)")]
for r in R: r["vlm_hours+ranker page"] = r["vlm_hours+ranker"]       # the blend searches the page through its ranker

fig, grid = plt.subplots(2, 2, figsize=(7.2, 6.6), gridspec_kw={"width_ratios": [2.1, 1.35], "wspace": 0.04, "hspace": 0.45})
axes = grid[:, 0]
HEAD = {"jepa": "Shred-\nJEPA", "vlm_hours": "VLM", "jepa_long page": "Shred-JEPA\nlong", "vlm_hours+ranker page": "VLM +\nranker"}
for ax, tab, (title, a, an, b, bn, ci) in zip(axes, grid[:, 1], panels):
    for y, r in enumerate(R):
        xa, xb = r[a], r[b]; lo, hi = r[ci]
        ax.plot([xa, xb], [y, y], color="#bdbdbd", lw=2, zorder=1, solid_capstyle="round")
        for x, c in ((xb, VLM), (xa, JEPA)):
            ax.scatter([x], [y], s=46, color=c, zorder=3, edgecolors="white", linewidths=1.2)   # surface ring where dots overlap
        close = lo <= 0 <= hi
        for x0, s, col in ((0.20, f"{xa:.1f}", TEXT), (0.42, f"{xb:.1f}", TEXT), (1.0, f"{lo:+.1f} to {hi:+.1f}", MUTED if close else TEXT)):
            tab.text(x0, y, s, ha="right", va="center", color=col, fontsize=7.8)
    for x0, s in zip((0.20, 0.42, 1.0), (HEAD[a], HEAD[b], "difference,\n95% range")):
        tab.text(x0, -0.75, s, ha="right", va="bottom", color=MUTED, fontsize=7.2, linespacing=1.1)
    tab.set_xlim(0, 1); tab.set_ylim(len(R) - 0.45, -0.9); tab.axis("off")
    ax.set_xlim(0, 101); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(len(R) - 0.45, -0.9); ax.set_yticks(range(len(R))); ax.set_yticklabels(rows)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=9.5, color=TEXT, pad=26, x=-0.57)
    ax.scatter([], [], s=46, color=JEPA, label=an); ax.scatter([], [], s=46, color=VLM, label=bn)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.58, 1.0), ncol=2, frameon=False, fontsize=8, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.6)
axes[1].set_xlabel("top-1, % of test pieces")
fig.subplots_adjust(left=0.27, right=0.98, top=0.9, bottom=0.08)
for ext in ("pdf", "png"): fig.savefig(HERE / f"fig3_equal_hours.{ext}", dpi=220, bbox_inches="tight")
print("ok")
