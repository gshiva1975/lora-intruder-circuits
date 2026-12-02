"""Compare circuits across fine-tuning conditions and relate them to intruder dimensions.

  python compare.py --dir results/gpt2/ioi --base base --ref full_s0 --n-edges 400

Every subfolder of --dir that has scores.pt + summary.json is one condition.
For each condition, compared with the base model's circuit and with the reference (full FT) circuit:
  edge_jacc / node_jacc   overlap of the top-n circuits
  new_edges               fraction of the condition's circuit edges absent from the base circuit
  spearman                rank correlation of all edge scores
  intr_total              intruder dimensions (if intruders.json is present)
  intr_circuit_ratio      mean intruder mass on circuit heads / mean on non-circuit heads (>1 = concentrated in circuit)
"""
import argparse
import csv
import json
import os
from types import SimpleNamespace

import torch

from lcs.eap import Graph, build_circuit, circuit_edges, circuit_nodes


def load(path, intr_path=None):
    d = torch.load(os.path.join(path, "scores.pt"))
    L = sum(1 for n in d["up"] if n.startswith("m"))
    H = (len(d["up"]) - 1) // L - 1
    g = Graph(SimpleNamespace(n_layers=L, n_heads=H, parallel_attn_mlp=d["parallel"]))
    with open(os.path.join(path, "summary.json")) as f:
        s = json.load(f)
    intr = None
    ip = intr_path or os.path.join(path, "intruders.json")
    if os.path.exists(ip):
        with open(ip) as f:
            intr = json.load(f)
    return g, d["scores"], s, intr


def ranks(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(len(x), dtype=x.dtype)
    return r


def spearman(a, b):
    return torch.corrcoef(torch.stack([ranks(a), ranks(b)]))[0, 1].item()


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def intruder_ratio(intr, g, nodes):
    mass = torch.zeros(g.L, g.H)
    for r in intr["matrices"]:
        if "head_mass" in r:
            mass[r["layer"]] += torch.tensor(r["head_mass"])
    in_c = torch.tensor([[f"a{l}.h{h}" in nodes for h in range(g.H)] for l in range(g.L)])
    if in_c.all() or (~in_c).all() or mass.sum() == 0:
        return float("nan")
    return (mass[in_c].mean() / mass[~in_c].mean().clamp_min(1e-9)).item()


def head_mass(intr, g):
    mass = torch.zeros(g.L, g.H)
    for r in intr["matrices"]:
        if "head_mass" in r:
            mass[r["layer"]] += torch.tensor(r["head_mass"])
    return mass


def intruder_ratio_control(intr, g, nodes, n_perm=2000, seed=0):
    """Layer-matched permutation control: keep the number of circuit heads in each layer, but pick
    WHICH heads at random. Returns (mean ratio under the null, p-value = P(null ratio >= observed)).
    Controls for intruders simply landing on whichever layers circuits use."""
    mass = head_mass(intr, g)
    in_c = torch.tensor([[f"a{l}.h{h}" in nodes for h in range(g.H)] for l in range(g.L)])
    if in_c.all() or (~in_c).all() or mass.sum() == 0:
        return float("nan"), float("nan")

    def ratio(m):
        return (mass[m].mean() / mass[~m].mean().clamp_min(1e-9)).item()

    obs = ratio(in_c)
    gen = torch.Generator().manual_seed(seed)
    null = []
    for _ in range(n_perm):
        perm = torch.stack([in_c[l][torch.randperm(g.H, generator=gen)] for l in range(g.L)])
        if perm.all() or (~perm).all():
            continue
        null.append(ratio(perm))
    null = torch.tensor(null)
    return null.mean().item(), ((null >= obs).float().mean().item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--base", default="base")
    p.add_argument("--ref", default=None, help="reference condition, e.g. full_s0")
    p.add_argument("--n-edges", type=int, default=400)
    p.add_argument("--method", default="greedy", choices=["greedy", "topn_pruned", "topn"])
    p.add_argument("--intr-dir", default=None, help="read <intr-dir>/<condition>/intruders.json instead")
    args = p.parse_args()

    conds = sorted(c for c in os.listdir(args.dir) if os.path.exists(os.path.join(args.dir, c, "scores.pt")))
    data = {c: load(os.path.join(args.dir, c),
                    os.path.join(args.intr_dir, c, "intruders.json") if args.intr_dir else None) for c in conds}
    g, _, _, _ = data[args.base]
    valid = g.valid_mask()

    def circuit(c):
        _, sc, _, _ = data[c]
        keep = build_circuit(g, sc, args.n_edges, args.method)
        return circuit_edges(g, keep), circuit_nodes(g, keep), sc[valid]

    E0, N0, S0 = circuit(args.base)
    Er, Nr, Sr = circuit(args.ref) if args.ref else (None, None, None)

    rows = []
    for c in conds:
        E, N, S = circuit(c)
        _, _, summ, intr = data[c]
        f = min(summ["faithfulness"], key=lambda x: abs(x["n_edges"] - args.n_edges))
        row = {"condition": c, "clean_metric": round(summ["clean_metric"], 3), "clean_acc": round(summ["clean_acc"], 3),
               f"faith@{f['n_edges']}": round(f["faithfulness"], 3),
               "edge_jacc_base": round(jacc(E, E0), 3), "node_jacc_base": round(jacc(N, N0), 3),
               "new_edges": round(len(E - E0) / len(E), 3), "spearman_base": round(spearman(S, S0), 3)}
        if args.ref:
            row.update({"edge_jacc_ref": round(jacc(E, Er), 3), "spearman_ref": round(spearman(S, Sr), 3)})
        if intr:
            null, pval = intruder_ratio_control(intr, g, N)
            row.update({"intr_total": intr["total"], "intr_circuit_ratio": round(intruder_ratio(intr, g, N), 3),
                        "intr_ratio_null": round(null, 3), "intr_ratio_p": round(pval, 4)})
        rows.append(row)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    out = os.path.join(args.dir, f"comparison_n{args.n_edges}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    print("saved", out)


if __name__ == "__main__":
    main()
