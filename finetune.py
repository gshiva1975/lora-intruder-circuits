"""Fine-tune a model on a task with full fine-tuning or LoRA, and save the (merged) weights.

Examples
  python finetune.py --model gpt2 --task ioi --method full --out runs/gpt2/ioi/full_s0
  python finetune.py --model gpt2 --task ioi --method lora --rank 4 --out runs/gpt2/ioi/lora_r4_s0

LoRA adapters are merged into the base weights before saving, so every run is a plain HF
checkpoint that find_circuit.py and intruders.py can load the same way.
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lcs.common import get_device, set_seed
from lcs.tasks import get_task

LORA_TARGETS = {
    "gpt2": ["c_attn", "c_proj", "c_fc"],  # attention qkv + out, MLP in + out
    "gpt_neox": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],  # Pythia
    "qwen2": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # Qwen2.5
    "qwen3": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def last_logits(model, b):
    mask = (torch.arange(b.clean.shape[1], device=b.clean.device)[None] <= b.last[:, None]).long()
    logits = model(input_ids=b.clean, attention_mask=mask).logits
    return logits[torch.arange(len(b.last), device=logits.device), b.last]


@torch.no_grad()
def evaluate(model, task, batches, device):
    model.eval()
    m, a = [], []
    for b in batches:
        b = b.to(device)
        ll = last_logits(model, b)
        m.append(task.metric(ll, b).item()); a.append(task.accuracy(ll, b).item())
    model.train()
    return sum(m) / len(m), sum(a) / len(a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--task", default="ioi")
    p.add_argument("--method", choices=["full", "lora"], required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default 2*rank)")
    p.add_argument("--lr", type=float, default=None, help="default 1e-5 full, 2e-4 LoRA")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    lr = args.lr or (1e-5 if args.method == "full" else 2e-4)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    mtype = model.config.model_type

    if args.method == "lora":
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha or 2 * args.rank,
            lora_dropout=0.0,
            target_modules=LORA_TARGETS[mtype],
            fan_in_fan_out=(mtype == "gpt2"),  # GPT-2 uses Conv1D layers
            bias="none",
        )
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    model.to(device).train()

    # train and eval examples use disjoint name / noun pools and different seeds
    train = get_task(args.task, tok, "train").make_batches(args.steps * args.batch_size, args.batch_size, seed=1000 + args.seed)
    task = get_task(args.task, tok, "eval")
    evalb = task.make_batches(400, 50, seed=12345)

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=0.0)
    warmup = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))

    log = {"args": vars(args), "lr": lr, "curve": []}
    m0, a0 = evaluate(model, task, evalb, device)
    log["curve"].append({"step": 0, "metric": m0, "acc": a0})
    print(f"step 0: metric={m0:.3f} acc={a0:.3f}")
    t0 = time.time()
    for step, b in enumerate(train, 1):
        b = b.to(device)
        loss = task.loss(last_logits(model, b), b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % args.eval_every == 0 or step == len(train):
            m, a = evaluate(model, task, evalb, device)
            log["curve"].append({"step": step, "loss": loss.item(), "metric": m, "acc": a})
            print(f"step {step}: loss={loss.item():.3f} metric={m:.3f} acc={a:.3f} ({time.time() - t0:.0f}s)")

    if args.method == "lora":
        model = model.merge_and_unload()
    os.makedirs(args.out, exist_ok=True)
    model.to("cpu").save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
