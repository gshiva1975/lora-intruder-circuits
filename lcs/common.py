"""Shared helpers: device selection, tokenization, model loading."""
from __future__ import annotations

import os
import random

import numpy as np
import torch

# Some ops used by TransformerLens are not implemented on Apple MPS yet.
# This makes PyTorch fall back to CPU for those ops instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def get_device(prefer: str | None = None) -> str:
    if prefer:
        return prefer
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode(tokenizer, text: str, prepend_bos: bool = True) -> list[int]:
    """Tokenize exactly the same way for fine-tuning (HF) and analysis (TransformerLens)."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if prepend_bos:
        bos = tokenizer.bos_token_id
        if bos is None:
            bos = tokenizer.eos_token_id
        ids = [bos] + ids
    return ids


def single_token(tokenizer, text: str) -> int | None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def pad_batch(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad. With causal attention, padding after the last real token cannot
    affect earlier positions, so we just read logits at each example's last real position."""
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    last = torch.tensor([len(s) - 1 for s in seqs])
    return out, last


def load_tl_model(base_name: str, weights_dir: str | None = None, device: str | None = None):
    """Load a TransformerLens HookedTransformer, optionally with fine-tuned weights.

    base_name:   official HF name, e.g. "gpt2" or "EleutherAI/pythia-410m"
    weights_dir: directory saved by finetune.py / ablate_intruders.py (HF format), or None for the base model
    """
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM

    device = get_device(device)
    hf_model = None
    if weights_dir is not None:
        hf_model = AutoModelForCausalLM.from_pretrained(weights_dir, dtype=torch.float32)
    if os.path.isdir(base_name):  # local checkpoint (used by the offline tests)
        from transformer_lens.loading_from_pretrained import get_pretrained_model_config, get_pretrained_state_dict
        from transformers import AutoTokenizer

        cfg = get_pretrained_model_config(base_name, fold_ln=True, device=device, dtype=torch.float32)
        model = HookedTransformer(cfg, tokenizer=AutoTokenizer.from_pretrained(base_name))
        if hf_model is None:
            hf_model = AutoModelForCausalLM.from_pretrained(base_name, dtype=torch.float32)
        state = get_pretrained_state_dict(base_name, cfg, hf_model=hf_model)
        model.load_and_process_state_dict(state, fold_ln=True, center_writing_weights=True, center_unembed=True)
        model.to(device)
        prepare_for_eap(model)
        return model
    model = HookedTransformer.from_pretrained(
        base_name,
        hf_model=hf_model,
        device=device,
        dtype=torch.float32,
        # Same processing for every model so circuits are comparable.
        fold_ln=True,
        center_writing_weights=True,
        center_unembed=True,
    )
    prepare_for_eap(model)
    return model


def prepare_for_eap(model) -> None:
    """Turn on the per-head hooks that edge attribution patching needs."""
    model.set_use_attn_result(True)
    model.set_use_split_qkv_input(True)
    model.set_use_hook_mlp_in(True)
    if getattr(model.cfg, "n_key_value_heads", None) not in (None, model.cfg.n_heads):
        # Grouped-query attention (Qwen, Llama-3): give every query head its own copy of the
        # shared key/value input so each head has separate q/k/v edges. The model's outputs are unchanged.
        model.set_ungroup_grouped_query_attention(True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
