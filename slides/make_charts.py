"""Charts for the slides, computed from the saved prediction CSVs (via app/results.py).  Run: python slides/make_charts.py"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from app import results  # noqa: E402

PRE, SCRATCH, INK, MUTED = "#00927f", "#d0702a", "#191919", "#666666"  # validated pair (dataviz validator, white surface)
plt.rcParams.update({"font.family": "Avenir Next", "font.size": 13, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})

groups = {g["group"]: g for g in results.summary()}
rows = [("SmallCNN from scratch", "v2_small_cnn_aug1", SCRATCH),
        ("ResNet18 frozen + new head", "v2_resnet18_frozen_aug1", PRE),
        ("ResNet18 fine-tune, Adam", "v2_resnet18_finetune_aug1", PRE),
        ("Final: fine-tune, SGD + strong aug", "conf_sgd_strong", PRE)]

fig, ax = plt.subplots(figsize=(8.6, 3.9))
for y, (label, g, color) in enumerate(rows):
    d = groups[g]
    ax.barh(y, d["macro_f1"], height=0.56, color=color, zorder=2)
    if d["macro_f1_std"]:
        ax.errorbar(d["macro_f1"], y, xerr=d["macro_f1_std"], color=INK, capsize=4, lw=1.2, zorder=3)
    text = f"{d['macro_f1']:.3f}" + (f" ± {d['macro_f1_std']:.3f}" if d["macro_f1_std"] else "") + f"   ({d['seeds']} seed{'s' if d['seeds'] > 1 else ''})"
    ax.text(d["macro_f1"] + (d["macro_f1_std"] or 0) + 0.012, y, text, va="center", color=INK, fontsize=12)
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.set_xlim(0, 0.75)
ax.set_xlabel("test macro-F1 on my 205 phone photos (higher is better)")
ax.xaxis.grid(True, color="#e6e6e6", zorder=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=PRE), plt.Rectangle((0, 0), 1, 1, color=SCRATCH)],
          labels=["pretrained on ImageNet", "trained from scratch"], loc="lower right", frameon=False, fontsize=11)
fig.tight_layout()
fig.savefig("slides/chart_results.png", dpi=200, facecolor="white")

# one fruit vs several fruits in the photo (final model, mean over 3 seeds)
import statistics  # noqa: E402
fin = [results.run_detail(r) for r in groups["conf_sgd_strong"]["runs"]]
small = [results.run_detail(r) for r in groups["v2_small_cnn_aug1"]["runs"]]
vals = {(name, sub): statistics.mean(d[sub]["macro_f1"] for d in ds) for name, ds in [("final", fin), ("small", small)] for sub in ["single", "multi"]}
fig, ax = plt.subplots(figsize=(5.2, 3.6))
x = [0, 1]
w = 0.36
for i, (name, color, label) in enumerate([("final", PRE, "final fine-tuned ResNet18"), ("small", SCRATCH, "SmallCNN from scratch")]):
    v = [vals[(name, "single")], vals[(name, "multi")]]
    ax.bar([xi + (i - 0.5) * (w + 0.02) for xi in x], v, width=w, color=color, label=label, zorder=2)
    for xi, vi in zip(x, v):
        ax.text(xi + (i - 0.5) * (w + 0.02), vi + 0.012, f"{vi:.2f}", ha="center", color=INK, fontsize=12)
ax.set_xticks(x, ["one fruit (117 photos)", "several fruits (88)"])
ax.set_ylabel("test macro-F1")
ax.set_ylim(0, 0.65)
ax.yaxis.grid(True, color="#e6e6e6", zorder=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.legend(frameon=False, fontsize=10, loc="upper right")
fig.tight_layout()
fig.savefig("slides/chart_subsets.png", dpi=200, facecolor="white")
print({k: round(v, 3) for k, v in vals.items()})
