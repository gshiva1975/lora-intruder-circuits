"""List the facts a model answers correctly (greedy top-1), for the factual_recall probe.

Run it once on the BASE model; use the output for every condition, so forgetting is measured
as fine-tuned models losing facts the base model knew:

  python known_facts.py --model gpt2 --out results/gpt2/known_facts.json
  python find_circuit.py --model gpt2 --weights runs/... --task factual_recall \
      --known-facts results/gpt2/known_facts.json --out ...

With --weights it also reports how many of those facts a fine-tuned model still knows
(a direct forgetting number for the paper).
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lcs.common import encode, get_device, single_token
from lcs.tasks import FACTS


@torch.no_grad()
def top1_correct(model, tok, device):
    out = {}
    for rel, (tmpl, items) in FACTS.items():
        for s, a in items:
            ans = single_token(tok, " " + a)
            if ans is None:
                continue
            ids = torch.tensor([encode(tok, tmpl.format(S=s))], device=device)
            pred = model(input_ids=ids).logits[0, -1].argmax().item()
            out[f"{rel}:{s}"] = pred == ans
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--weights", default=None, help="fine-tuned checkpoint to check against --known")
    p.add_argument("--known", default=None, help="known_facts.json from the base model (with --weights)")
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = get_device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.weights or args.model, dtype=torch.float32).to(device).eval()
    res = top1_correct(model, tok, device)
    known = sorted(k for k, v in res.items() if v)

    report = {"model": args.model, "weights": args.weights, "n_testable": len(res), "n_known": len(known),
              "known": known}
    if args.known:
        with open(args.known) as f:
            base_known = json.load(f)["known"]
        kept = [k for k in base_known if res.get(k)]
        report["base_known"] = len(base_known)
        report["still_known"] = len(kept)
        report["forgotten"] = sorted(set(base_known) - set(kept))
        print(f"still knows {len(kept)}/{len(base_known)} facts the base model knew")
    print(f"knows {len(known)}/{len(res)} single-token facts (greedy top-1)")
    if len(known) < 20 and not args.weights:
        print("warning: few known facts; results will be noisy. Use a larger model (e.g. Qwen2.5-0.5B/1.5B).")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
