"""Figure 2: (a) intruders by LoRA rank at a fixed learning rate, (b) GPT-2 intruder mass on circuit heads vs a layer-matched null,
(c) Qwen facts regained when intruders are removed from selected layers.

  python figures/make_figure2.py          (run from the lora-circuits folder)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SWEEPS = {"GPT-2": ROOT / "results/gpt2/sweep_v2", "Qwen": ROOT / "results/Qwen2.5-0.5B/sweep_v2"}
PROBES = ["factual_recall", "context_copy", "ioi", "greater_than"]
PROBE_NAMES = ["fact\nrecall", "context\ncopy", "IOI", "year\ncomparison"]
PARTS = ["all", "late_mlp", "early_mlp", "attn"]
PART_NAMES = ["all", "MLP\n8–23", "MLP\n1–7", "attn."]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15, 1], wspace=0.55))
rng = np.random.default_rng(1)

ax = axes[0]
def n_intr(folder, cond):
    return [json.load(open(ROOT / folder / f"{cond}_s{s}.json"))["scales"]["0.0"].get("n_intruders_scaled", 0)
            for s in range(3)]
# every rank at learning rate 2e-4 (GPT-2 matched test; Qwen main runs at r1-16 plus matched r64)
series = {"GPT-2": {r: n_intr("results/gpt2/sweep_lr2e4", f"lora_r{r}") for r in (4, 16, 64)},
          "Qwen": {**{r: n_intr("results/Qwen2.5-0.5B/sweep_v2", f"lora_r{r}") for r in (1, 4, 16)},
                   64: n_intr("results/Qwen2.5-0.5B/sweep_lr2e4", "lora_r64")}}
for (m, d), col, mk, (tx, ty) in zip(series.items(), ["#08306b", "#d95f02"], ["o", "s"], [(18, 4.2), (14, 420)]):
    rs = sorted(d)
    n = np.array([d[r] for r in rs])
    for i, r in enumerate(rs):
        ax.scatter([r] * 3, n[i], color=col, s=10, alpha=0.45, marker=mk, zorder=2, lw=0)
    ax.plot(rs, n.mean(1), color=col, marker=mk, ms=4, lw=1.6, zorder=3)
    ax.text(tx, ty, m, color=col, fontsize=8, va="center")
fast = {r: n_intr("results/gpt2/sweep_v2", f"lora_r{r}") for r in (1, 4, 16)}  # GPT-2 at 1e-3
rs = sorted(fast)
ax.plot(rs, np.array([fast[r] for r in rs]).mean(1), color="#08306b", ls=":", marker="o", mfc="white",
        ms=4, lw=1.2, zorder=3)
ax.text(1.1, 170, "GPT-2 at 1e-3", color="#08306b", fontsize=7)
ax.set_xscale("log", base=2)
ax.set_yscale("symlog", linthresh=1)
ax.set_xticks([1, 4, 16, 64])
ax.set_xticklabels(["1", "4", "16", "64"])
ax.set_yticks([0, 1, 10, 100])
ax.set_yticklabels(["0", "1", "10", "100"])
ax.set_ylim(-0.3, 700)
ax.set_xlabel("LoRA rank")
ax.set_ylabel("Intruder dimensions")
ax.set_title("Rank adds intruders")
ax.margins(x=0.08)

ax = axes[1]
for i, p in enumerate(PROBES):
    df = pd.read_csv(ROOT / f"results/gpt2/{p}/comparison_n400.csv").set_index("condition")
    rows = [df.loc[f"lora_r{r}_s{s}"] for r in (1, 4, 16) for s in range(3) if f"lora_r{r}_s{s}" in df.index]
    rows = [r for r in rows if not np.isnan(r["intr_ratio_p"])]
    enrich = np.array([r["intr_circuit_ratio"] / r["intr_ratio_null"] for r in rows])
    sig = np.array([r["intr_ratio_p"] < 0.05 for r in rows])
    xj = i + rng.uniform(-0.15, 0.15, len(enrich))
    ax.scatter(xj[sig], enrich[sig], s=14, color="#4292c6", zorder=3, lw=0)
    ax.scatter(xj[~sig], enrich[~sig], s=14, facecolor="white", edgecolor="#4292c6", zorder=3, lw=0.9)
    ax.plot([i - 0.25, i + 0.25], [np.median(enrich)] * 2, color="#08306b", lw=2, zorder=4)
ax.axhline(1, color="0.45", ls="--", lw=1, zorder=1)
ax.set_xticks(range(4))
ax.set_xticklabels(PROBE_NAMES)
ax.set_ylabel("Intruder mass on circuit heads\n(× layer-matched null)")
ax.set_title("GPT-2: circuits favoured")
ax.margins(x=0.08, y=0.1)
ax.text(3.35, 1.0, "null", color="0.4", fontsize=7, va="bottom", ha="right")

ax = axes[2]
qs, lt = SWEEPS["Qwen"], ROOT / "results/Qwen2.5-0.5B/layer_test"
gains = {p: [] for p in PARTS}
for c in ("lora_r4", "lora_r16"):
    for s in range(3):
        base = json.load(open(qs / f"{c}_s{s}.json"))["scales"]["1.0"]["still_known"]
        for p in PARTS:
            gains[p].append(json.load(open(lt / f"{c}_s{s}_{p}.json"))["scales"]["0.0"]["still_known"] - base)
for i, p in enumerate(PARTS):
    v = np.array(gains[p])
    ax.bar(i, v.mean(), color="#d95f02" if p != "attn" else "0.6", width=0.6, alpha=0.85, zorder=2)
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, color="k", s=8, zorder=3, lw=0)
ax.axhline(0, color="0.3", lw=0.8)
ax.set_xticks(range(4))
ax.set_xticklabels(PART_NAMES)
ax.set_xlabel("Intruders removed from")
ax.set_ylabel("Known facts regained")
ax.set_title("Qwen: later MLPs matter")
ax.margins(y=0.08)

for a, letter in zip(axes, "abc"):
    a.text(-0.3, 1.02, letter, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")
out = ROOT / "figures" / "figure2_where_intruders_strike.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
print("saved", out)
