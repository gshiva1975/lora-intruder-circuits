"""Summarise sweep results (mean ± sd over seeds) into a table and CSV.

  python sweep_table.py results/gpt2/sweep
"""
import csv
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict


def main(d):
    rows = defaultdict(lambda: defaultdict(list))  # (cond, scale) -> metric -> values
    train = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        name = os.path.basename(f)[:-5]
        m = re.match(r"(.+)_s(\d+)$", name)
        if not m:
            continue
        cond = m.group(1)
        r = json.load(open(f))
        if "train_acc" in r:
            train[cond].append(r["train_acc"])
        for scale, row in r["scales"].items():
            for k, v in row.items():
                if isinstance(v, dict):
                    rows[(cond, scale)][k].append(v["acc"])
            rows[(cond, scale)]["facts"].append(row["still_known"])
    if not rows:
        print("no sweep results in", d)
        return
    cols = ["new_facts", "ioi", "greater_than", "context_copy", "factual_recall", "facts"]

    def order(key):
        c, s = key
        r = int(re.findall(r"\d+", c)[0]) if c.startswith("lora") else -1
        return (r, -float(s))

    out = os.path.join(d, "sweep_table.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "scale", "train_acc"] + [f"{c}_mean" for c in cols] + [f"{c}_sd" for c in cols] + ["n_seeds"])
        print(f"{'condition':12s} {'scale':>5s} " + " ".join(f"{c[:12]:>13s}" for c in cols))
        for key in sorted(rows, key=order):
            v = rows[key]
            mean = [st.mean(v[c]) if v[c] else float("nan") for c in cols]
            sd = [st.stdev(v[c]) if len(v[c]) > 1 else 0.0 for c in cols]
            ta = st.mean(train[key[0]]) if train[key[0]] else float("nan")
            w.writerow([key[0], key[1], round(ta, 3)] + [round(x, 3) for x in mean] + [round(x, 3) for x in sd]
                       + [len(v["facts"])])
            print(f"{key[0]:12s} {float(key[1]):5.2f} " + " ".join(
                f"{m:6.2f}±{s:<5.2f}" if c != "facts" else f"{m:6.1f}±{s:<5.1f}" for c, m, s in zip(cols, mean, sd)))
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/gpt2/sweep")
