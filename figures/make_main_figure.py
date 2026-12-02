"""Main figure: known facts kept and new-fact accuracy vs intruder strength removed (GPT-2, Qwen2.5-0.5B).

  python figures/make_main_figure.py          (run from the lora-circuits folder)
Reads results/<model>/sweep_v2/*.json and results/<model>/known_facts_v2.json,
writes figures/main_figure_intruder_sweep.png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"GPT-2 small": "gpt2", "Qwen2.5-0.5B": "Qwen2.5-0.5B"}
RANKS = ["lora_r1", "lora_r4", "lora_r16"]
SCALES = ["1.0", "0.7", "0.5", "0.3", "0.0"]
LABELS = {"lora_r1": "LoRA r1", "lora_r4": "LoRA r4", "lora_r16": "LoRA r16"}
BLUES = ["#9ecae1", "#4292c6", "#08306b"]
TITLES = [["GPT-2: fewer intruders, more facts kept", "Qwen: gains at r4, r16 (r1 has no intruders)"],
          ["GPT-2: new facts hold to 70% removal", "Qwen: new facts unaffected"]]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})


def load(tag):
    base = json.load(open(ROOT / f"results/{tag}/known_facts_v2.json"))["n_known"]
    d = {}
    for c in RANKS + ["full"]:
        for s in range(3):
            r = json.load(open(ROOT / f"results/{tag}/sweep_v2/{c}_s{s}.json"))["scales"]
            sc = SCALES if c != "full" else ["1.0"]
            d[(c, s)] = (np.array([r[k]["still_known"] / base * 100 for k in sc]),
                         np.array([r[k]["new_facts"]["acc"] * 100 for k in sc]))
    return d


x = np.array([0, 30, 50, 70, 100])  # % of intruder strength removed
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0),
                         gridspec_kw=dict(height_ratios=[1.5, 1.1], hspace=0.55, wspace=0.3))
for j, (name, tag) in enumerate(MODELS.items()):
    d = load(tag)
    for row in (0, 1):
        ax = axes[row, j]
        full = np.array([d[("full", s)][row][0] for s in range(3)])
        ax.axhspan(full.min(), full.max(), color="0.88", lw=0, zorder=0)
        ax.axhline(full.mean(), color="0.45", ls="--", lw=1, zorder=1)
        for c, col in zip(RANKS, BLUES):
            ys = np.array([d[(c, s)][row] for s in range(3)])
            for y in ys:
                ax.plot(x, y, color=col, lw=0.7, alpha=0.45, zorder=2)
            ax.plot(x, ys.mean(0), color=col, lw=2, marker="o", ms=3.5, zorder=3, label=LABELS[c])
        ax.set_xticks(x)
        ax.margins(x=0.04)
        ax.set_title(TITLES[row][j])
        if row == 1:
            ax.set_xlabel("Intruder strength removed (%)")
            ax.set_ylim(55, 103)
    for row, letters in ((0, "ab"), (1, "cd")):
        axes[row, j].text(-0.2, 1.02, letters[j], transform=axes[row, j].transAxes, fontweight="bold",
                          fontsize=10, va="bottom")
axes[0, 0].set_ylabel("Known facts kept (%)")
axes[1, 0].set_ylabel("New facts (%)")
axes[0, 1].text(50, 33, "full fine-tuning (seed range)", color="0.35", fontsize=8, ha="center")
axes[0, 0].legend(loc="upper left", handlelength=1.5)
out = ROOT / "figures" / "main_figure_intruder_sweep.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
print("saved", out)
