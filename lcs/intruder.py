"""Intruder dimensions (Shuttleworth et al., "LoRA vs Full Fine-tuning: An Illusion of Equivalence").

For each weight matrix W (fine-tuned) and W0 (pre-trained), written as [out, in]:
  take the top-k left singular vectors of W; one is an *intruder* if its max |cosine similarity|
  with every left singular vector of W0 is below eps.

We also map each intruder onto attention heads, so it can be compared with circuit membership:
  qkv matrix -> mass of the left singular vector u on each head's q/k/v output rows
  out matrix -> mass of the right singular vector v on each head's input columns
"""
from __future__ import annotations

import torch


def weight_matrices(model):
    """Yield (key, layer, kind, W[out,in], setter) for every attention / MLP matrix."""
    mt = model.config.model_type
    sd = dict(model.named_parameters())
    if mt == "gpt2":
        L = model.config.n_layer
        spec = {"qkv": "attn.c_attn", "o": "attn.c_proj", "mlp_in": "mlp.c_fc", "mlp_out": "mlp.c_proj"}
        prefix, transpose = "transformer.h", True  # Conv1D stores [in, out]
    elif mt == "gpt_neox":
        L = model.config.num_hidden_layers
        spec = {"qkv": "attention.query_key_value", "o": "attention.dense",
                "mlp_in": "mlp.dense_h_to_4h", "mlp_out": "mlp.dense_4h_to_h"}
        prefix, transpose = "gpt_neox.layers", False
    elif mt in ("qwen2", "qwen3", "llama"):
        L = model.config.num_hidden_layers
        spec = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
                "o": "self_attn.o_proj", "mlp_gate": "mlp.gate_proj", "mlp_in": "mlp.up_proj",
                "mlp_out": "mlp.down_proj"}
        prefix, transpose = "model.layers", False
    else:
        raise NotImplementedError(f"model_type {mt}")
    for l in range(L):
        for kind, name in spec.items():
            key = f"{prefix}.{l}.{name}.weight"
            p = sd[key]

            def setter(new, p=p, t=transpose):
                with torch.no_grad():
                    p.copy_(new.T if t else new)

            W = p.detach().float().cpu()
            yield key, l, kind, (W.T if transpose else W), setter


def head_rows(model, n_heads, d_model):
    """For the fused qkv output: list over heads of the row indices belonging to that head."""
    dh = d_model // n_heads
    if model.config.model_type == "gpt2":  # [q_all | k_all | v_all]
        return [torch.cat([torch.arange(part * d_model + h * dh, part * d_model + (h + 1) * dh) for part in range(3)])
                for h in range(n_heads)]
    # gpt_neox: per head [q | k | v]
    return [torch.arange(h * 3 * dh, (h + 1) * 3 * dh) for h in range(n_heads)]


def find_intruders(W0, W, k=10, eps=0.5):
    U0 = torch.linalg.svd(W0, full_matrices=False).U
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    sims = (U[:, :k].T @ U0).abs().max(dim=1).values  # [k]
    idx = (sims < eps).nonzero().flatten()
    return idx, sims, U, S, Vh


def analyze(base_model, ft_model, k=10, eps=0.5):
    cfg = base_model.config
    H = getattr(cfg, "n_head", None) or cfg.num_attention_heads
    d = getattr(cfg, "n_embd", None) or cfg.hidden_size
    dh = getattr(cfg, "head_dim", None) or d // H
    Hkv = getattr(cfg, "num_key_value_heads", None) or H
    group = H // Hkv  # query heads sharing one key/value head
    rows = head_rows(base_model, H, d) if base_model.config.model_type in ("gpt2", "gpt_neox") else None
    out = []
    for (key, l, kind, W0, _), (_, _, _, W, _) in zip(weight_matrices(base_model), weight_matrices(ft_model)):
        idx, sims, U, S, Vh = find_intruders(W0, W, k, eps)
        rec = {"key": key, "layer": l, "kind": kind, "n_intruders": len(idx),
               "max_sims": [round(x, 4) for x in sims.tolist()],
               "rel_update_norm": ((W - W0).norm() / W0.norm()).item()}
        if kind in ("qkv", "q", "k", "v", "o"):
            mass = torch.zeros(H)
            for i in idx.tolist():
                if kind == "qkv":  # fused (GPT-2, Pythia): output rows per head
                    u = U[:, i] ** 2
                    mass += torch.stack([u[r].sum() for r in rows])
                elif kind == "q":  # separate projections (Qwen, Llama): output rows per head
                    mass += (U[:, i] ** 2).view(H, dh).sum(-1)
                elif kind in ("k", "v"):  # shared kv head -> spread over the query heads that use it
                    mass += ((U[:, i] ** 2).view(Hkv, dh).sum(-1) / group).repeat_interleave(group)
                else:  # output projection: input columns per head
                    mass += (Vh[i] ** 2).view(H, dh).sum(-1)
            rec["head_mass"] = mass.tolist()
        out.append(rec)
    return out


def ablate(base_model, ft_model, k=10, eps=0.5, scale=0.0, layers=None, kinds=None):
    """Scale every intruder dimension's singular value by `scale` (0 = remove) in place on ft_model.
    layers: optional set of layer indices; kinds: optional "mlp" or "attn" — only those matrices are touched."""
    n = 0
    for (_, l, kind, W0, _), (key, _, _, W, setter) in zip(weight_matrices(base_model), weight_matrices(ft_model)):
        if layers is not None and l not in layers:
            continue
        if kinds == "mlp" and not kind.startswith("mlp"):
            continue
        if kinds == "attn" and kind.startswith("mlp"):
            continue
        idx, _, U, S, Vh = find_intruders(W0, W, k, eps)
        if len(idx) == 0:
            continue
        delta = (U[:, idx] * S[idx]) @ Vh[idx]
        setter(W - (1 - scale) * delta)
        n += len(idx)
    return n
