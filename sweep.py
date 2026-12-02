"""Intruder scaling sweep: scale a fine-tuned model's intruder dimensions by several factors and
measure every ability (behaviour only, no circuit discovery, so it takes seconds per scale).

  python sweep.py --model gpt2 --weights runs/gpt2/sweep/lora_r4_s0 \
      --known results/gpt2/known_facts.json --out results/gpt2/sweep/lora_r4_s0.json

scale 1 = original model, 0 = intruders removed, 0.7 = Shuttleworth et al.'s setting.
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetune import evaluate
from known_facts import top1_correct
from lcs.common import get_device
from lcs.intruder import ablate
from lcs.tasks import get_task

TASKS = ["new_facts", "ioi", "greater_than", "context_copy", "factual_recall"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--weights", required=True)
    p.add_argument("--known", required=True, help="known_facts.json of the base model")
    p.add_argument("--scales", default="1,0.7,0.5,0.3,0")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--eps", type=float, default=0.5)
    p.add_argument("--layers", default=None, help='only remove intruders in these layers, e.g. "1-7" or "8-23"')
    p.add_argument("--kinds", default=None, choices=[None, "mlp", "attn"], help="only MLP or only attention matrices")
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = get_device(args.device)
    layers = None
    if args.layers:
        a, b = (int(x) for x in args.layers.split("-"))
        layers = set(range(a, b + 1))
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    with open(args.known) as f:
        base_known = json.load(f)["known"]

    tasks = {}
    for name in TASKS:
        try:
            kw = {"known_facts": args.known} if name == "factual_recall" else {}
            t = get_task(name, tok, "eval", **kw)
            tasks[name] = (t, t.make_batches(400, 50, seed=12345))
        except ValueError as e:
            print(f"skipping {name}: {e}")

    results = {"weights": args.weights, "layers": args.layers, "kinds": args.kinds, "scales": {}}
    for scale in [float(s) for s in args.scales.split(",")]:
        ft = AutoModelForCausalLM.from_pretrained(args.weights, dtype=torch.float32)
        n = ablate(base, ft, args.k, args.eps, scale, layers, args.kinds) if scale != 1 else None
        ft.to(device).eval()
        row = {}
        for name, (t, batches) in tasks.items():
            m, a = evaluate(ft, t, batches, device)
            row[name] = {"metric": m, "acc": a}
        ft.eval()
        known = top1_correct(ft, tok, device)
        row["still_known"] = sum(bool(known.get(k)) for k in base_known)
        row["base_known"] = len(base_known)
        if n is not None:
            row["n_intruders_scaled"] = n
        results["scales"][str(scale)] = row
        print(f"scale {scale}: " + " ".join(f"{k}={v['acc']:.3f}" for k, v in row.items() if isinstance(v, dict))
              + f" facts={row['still_known']}/{len(base_known)}")
        del ft
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
