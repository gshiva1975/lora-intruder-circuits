"""Find a task circuit with EAP-IG and measure its faithfulness.

  python find_circuit.py --model gpt2 --task ioi --out results/gpt2/ioi/base
  python find_circuit.py --model gpt2 --weights runs/gpt2/ioi/lora_r4_s0 --task ioi --out results/gpt2/ioi/lora_r4_s0

Writes  <out>/scores.pt     full edge-score matrix [n_up, n_down]
        <out>/summary.json  clean/corrupt metric, faithfulness at several circuit sizes, top edges
"""
import argparse
import json
import os
import time

import torch

from lcs.common import load_tl_model, set_seed
from lcs.eap import Graph, attribute, build_circuit, circuit_nodes, evaluate, evaluate_corrupt
from lcs.tasks import get_task


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2", help="base model name (HF)")
    p.add_argument("--weights", default=None, help="fine-tuned checkpoint dir (omit for the base model)")
    p.add_argument("--task", default="ioi")
    p.add_argument("--n", type=int, default=200, help="examples for attribution")
    p.add_argument("--n-eval", type=int, default=200, help="held-out examples for faithfulness")
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--ig-steps", type=int, default=5)
    p.add_argument("--sizes", default="50,100,200,400,800,1600,3200")
    p.add_argument("--method", default="greedy", choices=["greedy", "topn_pruned", "topn"],
                   help="greedy = connected circuit grown from the logits (recommended)")
    p.add_argument("--known-facts", default=None, help="factual_recall only: known_facts.json of the base model")
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    set_seed(0)
    t0 = time.time()
    model = load_tl_model(args.model, args.weights, args.device)
    graph = Graph(model.cfg)
    kw = {"known_facts": args.known_facts} if args.task == "factual_recall" else {}
    task = get_task(args.task, model.tokenizer, "eval", **kw)
    attr_b = task.make_batches(args.n, args.batch_size, seed=1)
    eval_b = task.make_batches(args.n_eval, args.batch_size, seed=2)  # different examples than attribution

    scores = attribute(model, graph, task, attr_b, ig_steps=args.ig_steps)
    valid = graph.valid_mask(scores.device)

    clean, clean_acc = evaluate(model, graph, task, eval_b, keep=None)
    corrupt = evaluate_corrupt(model, task, eval_b)
    faith = []
    for n in [int(s) for s in args.sizes.split(",")]:
        n = min(n, int(valid.sum()))
        keep = build_circuit(graph, scores, n, args.method)
        m, acc = evaluate(model, graph, task, eval_b, keep=keep)
        f = (m - corrupt) / (clean - corrupt) if abs(clean - corrupt) > 1e-8 else float("nan")
        faith.append({"n_edges": n, "n_kept": int(keep.sum()), "metric": m, "acc": acc, "faithfulness": f,
                      "n_nodes": len(circuit_nodes(graph, keep))})
        print(f"budget {n} edges ({int(keep.sum())} connected): faithfulness={f:.3f} acc={acc:.3f}")

    max_n = max(x["n_edges"] for x in faith)
    keep = build_circuit(graph, scores, max_n, args.method)
    edges = sorted(((graph.edge_name(u, d), scores[u, d].item()) for u, d in keep.nonzero().tolist()),
                   key=lambda x: -abs(x[1]))
    os.makedirs(args.out, exist_ok=True)
    torch.save({"scores": scores.cpu(), "up": graph.up_names, "down": graph.down_names,
                "parallel": graph.parallel}, os.path.join(args.out, "scores.pt"))
    summary = {"args": vars(args), "clean_metric": clean, "clean_acc": clean_acc, "corrupt_metric": corrupt,
               "faithfulness": faith, "top_edges": edges, "seconds": time.time() - t0}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"clean={clean:.3f} (acc {clean_acc:.3f}) corrupt={corrupt:.3f}  saved {args.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
