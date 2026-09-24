"""J5 — predictive account: can we predict WHICH module forgets and HOW MUCH,
a priori, before training skill B?

For a conflict pair (A,B), after training A on a FULL (all-module) LoRA, we measure
per-module PREDICTORS from the initial gradients on a few B batches (no B training):
  gc[module]  = cosine( grad_A restricted to module , grad_B restricted to module )
                (negative => the two skills pull the module's params in opposite
                 directions => predicted conflict/forgetting at that module)
  gnorm[module] = ||grad_B|| on that module (how much B wants to change it)
We record these alongside the ACTUAL per-module forgetting (from Stage 1 results) so
the analysis can test whether gc predicts the locus + magnitude. The parent LLM
project found gradient-cosine an inconsistent magnitude predictor -> we test cross-
modally; a clean negative is also journal-worthy.

Outputs per (model,pair,seed): the per-module gc and gnorm vectors. No skill-B training.
Usage:
  python3 predictor.py --model qwen2vl --pair RDT --seed 42 \
      --device cuda --out results/stage16_predictor_qwen2vl.jsonl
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
from vlm_locus import (set_global_seed, MODELS, load_vlm, select_targets, discover_markers,
                       VLMSkillDataset, collate_train, evaluate)


def _loader(items, processor, kind, device, shuffle=False):
    return DataLoader(VLMSkillDataset(items, processor, kind), batch_size=1, shuffle=shuffle,
                      collate_fn=lambda b: collate_train(b, processor, kind, device))


def _prep(model):
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"): model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"): model.enable_input_require_grads()


def module_of(name, cfg):
    if cfg["llm_marker"] in name: return "llm"
    if cfg["projector_marker"] in name: return "projector"
    if cfg["vision_marker"] in name: return "vision"
    return None


def accumulate_grad(model, loader, cfg):
    """Sum gradients over a loader; return {module: flat grad vector} for LoRA params."""
    _prep(model); model.train()
    model.zero_grad()
    n = 0
    for b in loader:
        out = model(**b); (out.loss).backward(); n += 1
    per = {"vision": [], "projector": [], "llm": []}
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None and "lora_" in name:
            m = module_of(name, cfg)
            if m: per[m].append(p.grad.detach().flatten())
    model.zero_grad()
    return {m: (torch.cat(v) if v else None) for m, v in per.items()}, n


def train_A(model, loader, epochs, lr):
    _prep(model); model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(epochs):
        for b in loader:
            opt.zero_grad(); out = model(**b); out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
    model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl")
    ap.add_argument("--pair", default="RDT", choices=["DIR", "RDT", "PERC"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-eval", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_global_seed(args.seed)   # seed torch/numpy/random, not just the scene RNG
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MODELS[args.model]
    base_skill, conf_skill = vis_skills.PAIR_BY_KEY[args.pair]
    base_tr, base_ev = vis_skills.train_eval_split(base_skill, args.n_train, args.n_eval,
                                                   base_seed=args.seed, n_obj=4)
    conf_tr, _ = vis_skills.train_eval_split(conf_skill, args.n_train, args.n_eval,
                                            base_seed=args.seed, n_obj=4)

    model, processor = load_vlm(cfg, args.device); kind = cfg["kind"]
    discover_markers(model, cfg)
    tv, _ = select_targets(model, cfg, "vision")
    tp, _ = select_targets(model, cfg, "projector")
    tl, _ = select_targets(model, cfg, "llm")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2*args.rank,
                           target_modules=tv+tp+tl, lora_dropout=0.05, bias="none"))

    # train A so we are at the post-A point where B would be learned
    train_A(model, _loader(base_tr, processor, kind, args.device, True), args.epochs, args.lr)
    accA = evaluate(model, processor, kind, base_ev, args.device)

    # per-module gradients of A-loss and B-loss at this point (no B training)
    gA, _ = accumulate_grad(model, _loader(base_tr, processor, kind, args.device), cfg)
    gB, _ = accumulate_grad(model, _loader(conf_tr, processor, kind, args.device), cfg)

    gc, gnorm = {}, {}
    for m in ("vision", "projector", "llm"):
        a, b = gA.get(m), gB.get(m)
        if a is not None and b is not None and a.numel() == b.numel() and a.norm() > 0 and b.norm() > 0:
            gc[m] = round(float(torch.dot(a, b) / (a.norm() * b.norm())), 4)
            gnorm[m] = round(float(b.norm()), 4)
        else:
            gc[m] = None; gnorm[m] = None
    print(f"[pred|{args.model}|{args.pair}|seed{args.seed}] accA={accA:.3f} "
          f"gc={gc} gnorm={gnorm}", flush=True)

    rec = {"model": args.model, "exp": "predictor", "pair": args.pair, "seed": args.seed,
           "acc_A": round(accA, 4), "grad_cosine": gc, "grad_norm_B": gnorm}
    out = Path(args.out) if args.out else Path("results")/f"stage16_predictor_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
