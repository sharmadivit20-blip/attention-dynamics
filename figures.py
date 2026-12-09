"""Build the report figure from the checked-in summary."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import OUT, ROOT

with (OUT / "simulation.csv").open() as file:
    rows = [r for r in csv.DictReader(file) if r["policy"] == "learned" and r["period"] == "40"]


def errors(row, metric, factor=1.):
    mid = float(row[metric + "_delta"])
    return [[factor * (mid - float(row[metric + "_lo"]))],
            [factor * (float(row[metric + "_hi"]) - mid)]]


fig, axes = plt.subplots(1, 2, figsize=(10, 3.65), layout="constrained",
                         gridspec_kw={"width_ratios": [1, 1.05]})
ink, accent, warm = "#192d27", "#096856", "#9d4429"
ax, bx = axes
for panel in axes:
    panel.spines[["top", "right"]].set_visible(False)
    panel.grid(alpha=.23, axis="x")
    panel.tick_params(labelsize=8)
ax.axhline(0, color="#809189", lw=.8)
ax.axhline(-1, color=warm, ls="--", lw=.9)
for row in rows:
    if row["scenario"] != "reference" or row["penalty"] == "0.0":
        continue
    x = float(row["exposure_gini_delta"])
    y = 100 * float(row["engagement_delta"])
    ax.errorbar(x, y, xerr=errors(row, "exposure_gini"), yerr=errors(row, "engagement", 100),
                color=accent, fmt="o", markersize=4, capsize=2)
    offsets = {"0.015": (1, -15), "0.03": (-8, 14), "0.06": (-21, -12),
               "0.12": (-8, 9), "0.24": (-7, 7), "0.48": (18, 7)}
    ax.annotate(row["penalty"], (x, y), xytext=offsets[row["penalty"]], textcoords="offset points",
                ha="center", fontsize=8, arrowprops={"arrowstyle": "-", "lw": .45, "color": "#4d625a"})
ax.scatter([0], [0], marker="x", color=ink, s=22)
ax.set(title="A  Reference trade-off", xlabel="Change in creator exposure Gini",
       ylabel="Change in clicks per 100 visits")
ax.set_xlim(-.51, .025)
ax.set_ylim(-32, 4)
labels = ["reference", "reference replication", "strong shrinkage", "thin warm-up",
          "social proof", "joint stress"]
for index, label in enumerate(labels):
    row = next(r for r in rows if r["scenario"] == label and r["penalty"] == "0.06")
    bx.errorbar(100 * float(row["engagement_delta"]), index, xerr=errors(row, "engagement", 100),
                color=accent, fmt="o", markersize=4, capsize=2)
bx.axvline(0, color="#809189", lw=.8)
bx.axvline(-1, color=warm, ls="--", lw=.9)
bx.set(title="B  Same penalty (0.06), different assumptions",
       xlabel="Change in clicks per 100 visits", yticks=range(len(labels)),
       yticklabels=[label.capitalize() for label in labels])
bx.invert_yaxis()
fig.savefig(ROOT / "docs/tradeoff.png", dpi=220, facecolor="white")
