"""Check that circuit discovery on base GPT-2 small recovers the known IOI circuit (Wang et al. 2022).

  python validate_ioi.py results/gpt2/ioi/base/summary.json
Exit code 0 = pass, 1 = fail (pipeline should not be trusted yet).
"""
import json
import re
import sys

KNOWN = {
    "name movers": ["a9.h9", "a9.h6", "a10.h0"],
    "S-inhibition": ["a7.h3", "a7.h9", "a8.h6", "a8.h10"],
    "induction": ["a5.h5", "a6.h9"],
    "duplicate-token": ["a0.h1", "a3.h0"],
}


def main(path, n_edges=400):
    with open(path) as f:
        s = json.load(f)
    nodes = set()
    for name, _ in s["top_edges"][:n_edges]:
        for part in name.split("->"):
            m = re.match(r"(a\d+\.h\d+)", part)
            if m:
                nodes.add(m.group(1))
    found = 0
    for group, heads in KNOWN.items():
        hit = [h for h in heads if h in nodes]
        found += len(hit)
        print(f"  {group:16s} {len(hit)}/{len(heads)}  found: {', '.join(hit) or '-'}")
    total = sum(len(v) for v in KNOWN.values())
    print(f"  known IOI heads in top-{n_edges} circuit edges: {found}/{total}")
    print("  faithfulness curve (edge budget -> connected edges kept: faithfulness):")
    for x in s["faithfulness"]:
        print(f"    {x['n_edges']:6d} -> {x.get('n_kept', x['n_edges']):6d}: {x['faithfulness']:.2f}")
    best = max(x["faithfulness"] for x in s["faithfulness"] if x["n_edges"] <= 3200)
    print(f"  best faithfulness with <= 3200 edges: {best:.2f}")
    print(f"  base model: logit diff {s['clean_metric']:.2f}, accuracy {s['clean_acc']:.2f}")
    ok = found >= 8 and best > 0.6 and s["clean_acc"] > 0.8
    print("VALIDATION " + ("PASSED" if ok else "FAILED: check the setup before running the full experiment"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "results/gpt2/ioi/base/summary.json"))
