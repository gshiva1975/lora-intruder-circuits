"""Sanity checks for EAP-IG and edge patching on tiny random models (runs offline, CPU, ~1 min).

  python -m tests.test_eap
"""
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from lcs.common import prepare_for_eap
from lcs.eap import Graph, _node_inputs, attribute, build_circuit, evaluate, evaluate_corrupt, top_edges
from lcs.tasks import Batch


class ToyTask:
    """Metric = logit(token 1) - logit(token 2) at the last position."""

    def metric(self, ll, b):
        return (ll[:, 1] - ll[:, 2]).mean()

    def accuracy(self, ll, b):
        return (ll[:, 1] > ll[:, 2]).float().mean()


def tiny(parallel: bool, gqa: bool = False):
    if gqa:  # Qwen / Llama style: RMSNorm, SwiGLU, rotary, grouped-query attention
        cfg = HookedTransformerConfig(
            n_layers=3, d_model=32, n_heads=4, d_head=8, d_mlp=64, n_ctx=32, d_vocab=40,
            act_fn="silu", normalization_type="RMS", gated_mlp=True, n_key_value_heads=2,
            positional_embedding_type="rotary", rotary_dim=8, seed=0,
        )
    else:
        cfg = HookedTransformerConfig(
            n_layers=3, d_model=32, n_heads=4, d_head=8, d_mlp=64, n_ctx=32, d_vocab=40,
            act_fn="gelu", normalization_type="LN", parallel_attn_mlp=parallel,
            positional_embedding_type="rotary" if parallel else "standard",
            rotary_dim=8 if parallel else None, seed=0,
        )
    m = HookedTransformer(cfg)
    prepare_for_eap(m)
    return m


def batches(n=3, B=6, P=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        clean = torch.randint(3, 40, (B, P), generator=g)
        corrupt = clean.clone()
        corrupt[:, 1:4] = torch.randint(3, 40, (B, 3), generator=g)  # perturb a few positions
        last = torch.randint(4, P, (B,), generator=g)  # also exercises the "last real token" indexing
        out.append(Batch(clean, corrupt, last))
    return out


def run(parallel, gqa=False):
    torch.manual_seed(0)
    model, task, bs = tiny(parallel, gqa), ToyTask(), batches()
    graph = Graph(model.cfg)
    valid = graph.valid_mask()

    clean, _ = evaluate(model, graph, task, bs, keep=None)
    full, _ = evaluate(model, graph, task, bs, keep=valid)
    empty, _ = evaluate(model, graph, task, bs, keep=torch.zeros_like(valid))
    corrupt = evaluate_corrupt(model, task, bs)
    print(f"parallel={parallel} gqa={gqa}: clean={clean:.4f} all-edges={full:.4f} | corrupt={corrupt:.4f} no-edges={empty:.4f}")
    assert abs(clean - full) < 1e-4, "keeping every edge must reproduce the clean run"
    assert abs(corrupt - empty) < 1e-4, "keeping no edges must reproduce the corrupted run"

    # EAP-IG scores should predict the true effect of removing single edges
    scores = attribute(model, graph, task, bs, ig_steps=8, progress=False)
    assert torch.all(scores[~valid] == 0)
    cand = top_edges(scores, 40, valid).nonzero().tolist()
    true, est = [], []
    for u, d in cand:
        keep = valid.clone(); keep[u, d] = False
        patched, _ = evaluate(model, graph, task, bs, keep=keep)
        true.append(clean - patched)
        est.append(scores[u, d].item())
    r = torch.corrcoef(torch.tensor([true, est]))[0, 1].item()
    print(f"  corr(EAP-IG score, true single-edge effect) over top-40 edges = {r:.3f}")
    assert r > 0.8, "EAP-IG estimates should track true patching effects"

    # faithfulness: plain top-n vs connected greedy circuits
    for n in [10, 30, 100, int(valid.sum())]:
        f = {}
        for method in ["topn", "greedy"]:
            keep = build_circuit(graph, scores, n, method)
            m, _ = evaluate(model, graph, task, bs, keep=keep)
            f[method] = ((m - corrupt) / (clean - corrupt), int(keep.sum()))
        print(f"  budget {n:4d}: top-n faithfulness={f['topn'][0]:.3f} | greedy={f['greedy'][0]:.3f} ({f['greedy'][1]} edges)")
        g = build_circuit(graph, scores, n, "greedy")
        assert torch.all(~g | valid), "greedy circuit must use valid edges only"
        # every non-input source of a kept edge must itself have a kept incoming edge
        for u in g.any(1).nonzero().flatten().tolist():
            name = graph.up_names[u]
            if name != "input":
                assert g[:, _node_inputs(graph, name)].any(), f"dead source {name}"
    m, _ = evaluate(model, graph, task, bs, keep=build_circuit(graph, scores, int(valid.sum()), "greedy"))
    assert abs(m - clean) < 1e-4, "greedy with the full budget must reproduce the clean run"


if __name__ == "__main__":
    run(parallel=False)  # GPT-2 style
    run(parallel=True)   # Pythia / GPT-NeoX style
    run(parallel=False, gqa=True)  # Qwen / Llama style
    print("all EAP tests passed")
