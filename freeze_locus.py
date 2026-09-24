"""N5 — freeze-the-locus intervention (causal corroboration of the placement lever).

Placement co-varies the locus with where the trainable params live. A complementary
test decouples them: give the model FULL (all-module) LoRA, then FREEZE one module's
LoRA gradients during conflicting-skill B training. If the LLM is the destructive
locus, freezing IT (and only it) during B should minimize forgetting — mirroring the
parent project's freeze experiment.

  freeze=none  : full LoRA, train B normally         (baseline)
  freeze=llm   : full LoRA, freeze LLM LoRA during B  (predict: least forgetting)
  freeze=vision: full LoRA, freeze vision LoRA during B (control)

Reuses load_vlm / datasets / evaluate. Full LoRA = union of vision+projector+llm
targets so every module has an adapter to (optionally) freeze.

Usage:
  python3 freeze_locus.py --model qwen2vl --pair RDT --freeze llm --seed 42 \
      --device cuda --out results/stage11_freeze_qwen2vl.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    raise SystemExit("peft required")

import vis_skills
from vlm_locus import (set_global_seed, MODELS, load_vlm, VLMSkillDataset, collate_train, evaluate,
                       select_targets)


def _loader(items, processor, kind, device):
    return DataLoader(VLMSkillDataset(items, processor, kind), batch_size=1,
                      shuffle=True,
                      collate_fn=lambda b: collate_train(b, processor, kind, device))


def _prep(model):
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def train(model, loader, epochs, lr):
    _prep(model); model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for ep in range(epochs):
        tot = 0.0
        for b in loader:
            opt.zero_grad(); out = model(**b); out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); tot += out.loss.item()
        print(f"      ep{ep+1}/{epochs} loss={tot/len(loader):.4f}", flush=True)
    model.eval()


def set_freeze(model, cfg, freeze):
    """Freeze the LoRA params whose module belongs to `freeze` net; unfreeze others.
    Returns (#frozen, #trainable) LoRA tensors."""
    marker = None if freeze == "none" else {
        "llm": cfg["llm_marker"], "vision": cfg["vision_marker"],
        "projector": cfg["projector_marker"]}[freeze]
    nf = nt = 0
    for n, p in model.named_parameters():
        if "lora_" not in n:
            continue
        if marker is not None and marker in n:
            p.requires_grad_(False); nf += 1
        else:
            p.requires_grad_(True); nt += 1
    return nf, nt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--pair", default="RDT", choices=["DIR", "RDT"])
    ap.add_argument("--freeze", required=True, choices=["none", "llm", "vision"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-eval", type=int, default=48)
    ap.add_argument("--n-obj", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_global_seed(args.seed)   # seed torch/numpy/random, not just the scene RNG

    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    cfg = MODELS[args.model]
    base_skill, conf_skill = vis_skills.PAIR_BY_KEY[args.pair]
    base_tr, base_ev = vis_skills.train_eval_split(base_skill, args.n_train, args.n_eval,
                                                   base_seed=args.seed, n_obj=args.n_obj)
    conf_tr, _ = vis_skills.train_eval_split(conf_skill, args.n_train, args.n_eval,
                                            base_seed=args.seed, n_obj=args.n_obj)
    conf_ev = vis_skills.train_eval_split(conf_skill, args.n_train, args.n_eval,
                                          base_seed=args.seed, n_obj=args.n_obj)[1]

    model, processor = load_vlm(cfg, args.device)
    kind = cfg["kind"]
    # FULL LoRA = union of all three modules
    tv, _ = select_targets(model, cfg, "vision")
    tp, _ = select_targets(model, cfg, "projector")
    tl, _ = select_targets(model, cfg, "llm")
    targets = tv + tp + tl
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank,
                                             target_modules=targets, lora_dropout=0.05, bias="none"))
    print(f"[freeze|{args.model}|{args.pair}|freeze={args.freeze}|seed{args.seed}]", flush=True)

    # train A with everything trainable
    set_freeze(model, cfg, "none")
    train(model, _loader(base_tr, processor, kind, args.device), args.epochs, args.lr)
    acc_before = evaluate(model, processor, kind, base_ev, args.device)
    print(f"  A before B: {acc_before:.3f}", flush=True)

    # train B with the chosen module frozen
    nf, nt = set_freeze(model, cfg, args.freeze)
    print(f"  froze {nf} LoRA tensors, {nt} trainable during B", flush=True)
    train(model, _loader(conf_tr, processor, kind, args.device), args.epochs, args.lr)
    acc_after = evaluate(model, processor, kind, base_ev, args.device)
    acquired = evaluate(model, processor, kind, conf_ev, args.device)
    forgetting = round(acc_before - acc_after, 4)
    print(f"  A after: {acc_after:.3f} | acquired: {acquired:.3f} | "
          f">>> FORGETTING(freeze={args.freeze}) = {forgetting:+.3f}", flush=True)

    rec = {"model": args.model, "exp": "freeze", "pair": args.pair,
           "freeze": args.freeze, "seed": args.seed, "rank": args.rank,
           "acc_before": round(acc_before, 4), "acc_after": round(acc_after, 4),
           "acquired": round(acquired, 4), "forgetting": forgetting}
    out = Path(args.out) if args.out else Path("results") / f"stage11_freeze_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
