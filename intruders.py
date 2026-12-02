"""Count intruder dimensions in a fine-tuned checkpoint, and optionally save a copy with them removed.

  python intruders.py --model gpt2 --weights runs/gpt2/ioi/lora_r4_s0 --out results/gpt2/ioi/lora_r4_s0/intruders.json
  python intruders.py --model gpt2 --weights runs/gpt2/ioi/lora_r4_s0 --out ... \
      --ablate-out runs/gpt2/ioi/lora_r4_s0_noIntr        # then run find_circuit.py on the ablated copy
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lcs.intruder import ablate, analyze


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--weights", required=True)
    p.add_argument("--k", type=int, default=10, help="top-k fine-tuned singular vectors to test")
    p.add_argument("--eps", type=float, default=0.5, help="cosine-similarity threshold")
    p.add_argument("--out", required=True)
    p.add_argument("--ablate-out", default=None)
    p.add_argument("--scale", type=float, default=0.0, help="intruder singular values are multiplied by this")
    args = p.parse_args()

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    ft = AutoModelForCausalLM.from_pretrained(args.weights, dtype=torch.float32)
    recs = analyze(base, ft, args.k, args.eps)
    total = sum(r["n_intruders"] for r in recs)
    by_kind = {}
    for r in recs:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + r["n_intruders"]
    print(f"intruder dimensions: {total} total, by matrix type {by_kind}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "total": total, "by_kind": by_kind, "matrices": recs}, f, indent=1)

    if args.ablate_out and total == 0:
        print("no intruder dimensions: ablated copy not saved (it would equal the original)")
    elif args.ablate_out:
        n = ablate(base, ft, args.k, args.eps, args.scale)
        ft.save_pretrained(args.ablate_out)
        AutoTokenizer.from_pretrained(args.model).save_pretrained(args.ablate_out)
        print(f"scaled {n} intruder dimensions by {args.scale}; saved {args.ablate_out}")


if __name__ == "__main__":
    main()
