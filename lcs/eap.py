"""Edge attribution patching with integrated gradients (EAP-IG), plus exact circuit evaluation.

Graph (same convention as Hanna et al. 2024, "Have Faith in Faithfulness"):
  upstream nodes   : input embedding, every attention head output, every MLP output
  downstream nodes : every head's q / k / v input, every MLP input, the final logits
  edge (u -> v)    : u writes to the residual stream before v reads it

Edge score  s(u->v) = (a_u(clean) - a_u(corrupt)) . mean_alpha dM/d(input_v)
  ~ how much the metric M drops if edge u->v is patched to its corrupted value.

Edge patching for evaluation: input_v := input_v + sum_{u not in circuit} (a_u(corrupt) - a_u(current run)).
With all edges kept this reproduces the clean run; with none kept it reproduces the corrupted run exactly.
"""
from __future__ import annotations

import torch
from tqdm.auto import tqdm


class Graph:
    def __init__(self, cfg):
        self.L, self.H = cfg.n_layers, cfg.n_heads
        self.parallel = bool(getattr(cfg, "parallel_attn_mlp", False))
        L, H = self.L, self.H
        self.up_names = ["input"]
        for l in range(L):
            self.up_names += [f"a{l}.h{h}" for h in range(H)] + [f"m{l}"]
        self.down_names = []
        for l in range(L):
            for t in "qkv":
                self.down_names += [f"a{l}.h{h}<{t}>" for h in range(H)]
            self.down_names.append(f"m{l}")
        self.down_names.append("logits")
        self.n_up, self.n_down = len(self.up_names), len(self.down_names)

    # upstream indices
    def up_attn(self, l):
        return 1 + l * (self.H + 1)

    def up_mlp(self, l):
        return 1 + l * (self.H + 1) + self.H

    # number of upstream nodes that can feed a given downstream input
    def n_prev_attn(self, l):
        return 1 + l * (self.H + 1)

    def n_prev_mlp(self, l):
        return self.n_prev_attn(l) + (0 if self.parallel else self.H)

    # downstream indices
    def down_attn(self, l, t):
        return l * (3 * self.H + 1) + "qkv".index(t) * self.H

    def down_mlp(self, l):
        return l * (3 * self.H + 1) + 3 * self.H

    @property
    def down_logits(self):
        return self.L * (3 * self.H + 1)

    def valid_mask(self, device="cpu"):
        m = torch.zeros(self.n_up, self.n_down, dtype=torch.bool, device=device)
        for l in range(self.L):
            for t in "qkv":
                d = self.down_attn(l, t)
                m[: self.n_prev_attn(l), d : d + self.H] = True
            m[: self.n_prev_mlp(l), self.down_mlp(l)] = True
        m[:, self.down_logits] = True
        return m

    def edge_name(self, u, d):
        return f"{self.up_names[u]}->{self.down_names[d]}"

    @staticmethod
    def node_of_down(name):
        return name.split("<")[0]  # "a3.h2<q>" -> "a3.h2"


# ----------------------------------------------------------------- hook helpers
def _upstream_store_hooks(graph: Graph, store: torch.Tensor):
    """Forward hooks that write upstream activations into store[n_up, B, P, d]."""

    def input_hook(x, hook):
        store[0] = x.detach()

    def attn_hook(l):
        s = graph.up_attn(l)

        def f(x, hook):  # x: [B, P, H, d]
            store[s : s + graph.H] = x.detach().permute(2, 0, 1, 3)

        return f

    def mlp_hook(l):
        s = graph.up_mlp(l)

        def f(x, hook):
            store[s] = x.detach()

        return f

    hooks = [("blocks.0.hook_resid_pre", input_hook)]
    for l in range(graph.L):
        hooks.append((f"blocks.{l}.attn.hook_result", attn_hook(l)))
        hooks.append((f"blocks.{l}.hook_mlp_out", mlp_hook(l)))
    return hooks


@torch.no_grad()
def upstream_acts(model, graph: Graph, tokens: torch.Tensor) -> torch.Tensor:
    B, P = tokens.shape
    store = torch.zeros(graph.n_up, B, P, model.cfg.d_model, device=tokens.device)
    model.run_with_hooks(tokens, fwd_hooks=_upstream_store_hooks(graph, store))
    return store


def _last_logits(logits, last):
    return logits[torch.arange(len(last), device=logits.device), last]


# ------------------------------------------------------------------- attribution
def attribute(model, graph: Graph, task, batches, ig_steps: int = 5, device=None, progress=True):
    """Return edge scores [n_up, n_down] (invalid edges are 0). ig_steps=1 gives plain EAP."""
    device = device or next(model.parameters()).device
    scores = torch.zeros(graph.n_up, graph.n_down, device=device)
    for b in tqdm(batches, desc="EAP-IG", disable=not progress):
        b = b.to(device)
        delta = upstream_acts(model, graph, b.clean) - upstream_acts(model, graph, b.corrupt)

        with torch.no_grad():
            _, c_clean = model.run_with_cache(b.clean, names_filter="hook_embed")
            _, c_corr = model.run_with_cache(b.corrupt, names_filter="hook_embed")
        e_clean, e_corr = c_clean["hook_embed"], c_corr["hook_embed"]

        def bwd_attn(l, t):
            n, d = graph.n_prev_attn(l), graph.down_attn(l, t)

            def f(grad, hook):  # grad: [B, P, H, d]
                scores[:n, d : d + graph.H] += torch.einsum("ubpd,bphd->uh", delta[:n], grad) / ig_steps

            return f

        def bwd_mlp(l):
            n, d = graph.n_prev_mlp(l), graph.down_mlp(l)

            def f(grad, hook):
                scores[:n, d] += torch.einsum("ubpd,bpd->u", delta[:n], grad) / ig_steps

            return f

        def bwd_logits(grad, hook):
            scores[:, graph.down_logits] += torch.einsum("ubpd,bpd->u", delta, grad) / ig_steps

        bwd = [(f"blocks.{graph.L - 1}.hook_resid_post", bwd_logits)]
        for l in range(graph.L):
            for t in "qkv":
                bwd.append((f"blocks.{l}.hook_{t}_input", bwd_attn(l, t)))
            bwd.append((f"blocks.{l}.hook_mlp_in", bwd_mlp(l)))

        for k in range(1, ig_steps + 1):
            alpha = k / ig_steps

            def interp(x, hook, alpha=alpha):
                out = e_corr + alpha * (e_clean - e_corr)
                return out.clone().requires_grad_(True)

            with model.hooks(fwd_hooks=[("hook_embed", interp)], bwd_hooks=bwd):
                logits = model(b.clean)
                m = task.metric(_last_logits(logits, b.last), b)
                m.backward()
            model.zero_grad(set_to_none=True)

    scores /= len(batches)
    return scores * graph.valid_mask(device)


# -------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, graph: Graph, task, batches, keep: torch.Tensor | None, device=None):
    """Mean metric when only edges in `keep` [n_up, n_down] (bool) carry clean activations.
    keep=None -> plain clean run."""
    device = device or next(model.parameters()).device
    vals, accs = [], []
    for b in batches:
        b = b.to(device)
        if keep is None:
            logits = model(b.clean)
        else:
            missing = (graph.valid_mask(device) & ~keep.to(device)).float()
            corr = upstream_acts(model, graph, b.corrupt)
            cur = torch.zeros_like(corr)

            def attn_in(l, t):
                n, d = graph.n_prev_attn(l), graph.down_attn(l, t)

                def f(x, hook):
                    return x + torch.einsum("ubpd,uh->bphd", corr[:n] - cur[:n], missing[:n, d : d + graph.H])

                return f

            def mlp_in(l):
                n, d = graph.n_prev_mlp(l), graph.down_mlp(l)

                def f(x, hook):
                    return x + torch.einsum("ubpd,u->bpd", corr[:n] - cur[:n], missing[:n, d])

                return f

            def logits_in(x, hook):
                return x + torch.einsum("ubpd,u->bpd", corr - cur, missing[:, graph.down_logits])

            hooks = _upstream_store_hooks(graph, cur)
            for l in range(graph.L):
                for t in "qkv":
                    hooks.append((f"blocks.{l}.hook_{t}_input", attn_in(l, t)))
                hooks.append((f"blocks.{l}.hook_mlp_in", mlp_in(l)))
            hooks.append((f"blocks.{graph.L - 1}.hook_resid_post", logits_in))
            logits = model.run_with_hooks(b.clean, fwd_hooks=hooks)
        ll = _last_logits(logits, b.last)
        vals.append(task.metric(ll, b).item())
        accs.append(task.accuracy(ll, b).item())
    return sum(vals) / len(vals), sum(accs) / len(accs)


@torch.no_grad()
def evaluate_corrupt(model, task, batches, device=None):
    device = device or next(model.parameters()).device
    vals = []
    for b in batches:
        b = b.to(device)
        vals.append(task.metric(_last_logits(model(b.corrupt), b.last), b).item())
    return sum(vals) / len(vals)


# ---------------------------------------------------------------------- circuits
def top_edges(scores: torch.Tensor, n: int, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Keep the n edges with the largest |score|."""
    s = scores.abs().flatten().clone()
    if valid is not None:
        s[~valid.flatten()] = -1
    keep = torch.zeros_like(s, dtype=torch.bool)
    keep[s.topk(n).indices] = True
    return keep.view_as(scores)


def _node_inputs(graph: Graph, node: str) -> list[int]:
    """Downstream (input) indices belonging to a node."""
    if node == "logits":
        return [graph.down_logits]
    if node.startswith("m"):
        return [graph.down_mlp(int(node[1:]))]
    if node.startswith("a"):
        l, h = node[1:].split(".h")
        return [graph.down_attn(int(l), t) + int(h) for t in "qkv"]
    return []  # input embedding has no inputs


def prune_dead(graph: Graph, keep: torch.Tensor) -> torch.Tensor:
    """Remove edges that cannot carry clean information to the logits:
    edges out of a node with no kept incoming edge (its output is fully corrupted), and
    edges into a node with no kept outgoing edge (its output is never used)."""
    keep = keep.clone()
    while True:
        before = int(keep.sum())
        for u, name in enumerate(graph.up_names):
            if name == "input":
                continue
            if not keep[u].any() or not keep[:, _node_inputs(graph, name)].any():
                keep[u] = False  # dead source
                keep[:, _node_inputs(graph, name)] = False  # unused sink
        if int(keep.sum()) == before:
            return keep


def greedy_circuit(graph: Graph, scores: torch.Tensor, n: int, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Grow a connected circuit backwards from the logits (as in Hanna et al.'s EAP-IG code):
    repeatedly add the highest-|score| edge whose target node is already in the circuit,
    then prune dead ends. Returns at most n edges, all on input -> logits paths."""
    import heapq

    valid = graph.valid_mask(scores.device) if valid is None else valid
    s = scores.abs().cpu()
    vmask = valid.cpu()
    keep = torch.zeros_like(vmask)
    in_circuit, heap = set(), []

    def add_node(name):
        if name in in_circuit or name == "input":
            return
        in_circuit.add(name)
        for d in _node_inputs(graph, name):
            for u in vmask[:, d].nonzero().flatten().tolist():
                heapq.heappush(heap, (-float(s[u, d]), u, d))

    add_node("logits")
    count = 0
    while heap and count < n:
        _, u, d = heapq.heappop(heap)
        if keep[u, d]:
            continue
        keep[u, d] = True
        count += 1
        add_node(graph.up_names[u])
    return prune_dead(graph, keep).to(scores.device)


def build_circuit(graph: Graph, scores: torch.Tensor, n: int, method: str = "greedy") -> torch.Tensor:
    valid = graph.valid_mask(scores.device)
    if method == "topn":
        return top_edges(scores, n, valid)
    if method == "topn_pruned":
        return prune_dead(graph, top_edges(scores, n, valid))
    return greedy_circuit(graph, scores, n, valid)


def circuit_nodes(graph: Graph, keep: torch.Tensor) -> set[str]:
    nodes = set()
    for u, d in keep.nonzero().tolist():
        nodes.add(graph.up_names[u])
        nodes.add(Graph.node_of_down(graph.down_names[d]))
    return nodes


def circuit_edges(graph: Graph, keep: torch.Tensor) -> set[str]:
    return {graph.edge_name(u, d) for u, d in keep.nonzero().tolist()}
