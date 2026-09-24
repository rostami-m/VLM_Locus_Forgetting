"""N1 — CL-baseline comparison: is conflict-aware placement a real METHOD?

Compares mitigations at MATCHED ACQUISITION on the same conflict pair (base skill A
-> conflicting skill B on one adapter), reporting forgetting of A and acquired(B):

  naive     : full-LLM LoRA, train B normally                 (baseline / upper bound on forgetting)
  placement : conflict-aware placement = LoRA on vision+projector (nonllm), our method (data-free)
  l2sp      : full-LLM LoRA + L2 penalty to the post-A weights (regularization, data-free)
  ewc       : full-LLM LoRA + EWC penalty (diagonal Fisher from A)  (regularization, data-free)
  replay    : full-LLM LoRA + rehearse k stored A examples while training B  (needs stored data)

The point: our placement method needs NO stored data and NO regularizer, yet is
competitive with / complementary to the standard CL toolbox. Reuses the shared
model/targeting/eval machinery from vlm_locus so nothing about measurement changes.

Usage:
  python3 cl_methods.py --model qwen2vl --pair RDT --method ewc --seed 42 \
      --device cuda --out results/stage7_clbaseline_qwen2vl.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import vis_skills
from vlm_locus import (set_global_seed, MODELS, load_vlm, apply_lora, VLMSkillDataset, collate_train,
                       evaluate)


def _loader(items, processor, kind, device, bs=1):
    return DataLoader(VLMSkillDataset(items, processor, kind), batch_size=bs,
                      shuffle=True,
                      collate_fn=lambda b: collate_train(b, processor, kind, device))


def _prep_train(model):
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def train_plain(model, loader, device, epochs, lr):
    _prep_train(model)
    opt = torch.optim.AdamW(trainable(model), lr=lr)
    for ep in range(epochs):
        tot = 0.0
        for b in loader:
            opt.zero_grad(); out = model(**b); out.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable(model), 1.0); opt.step()
            tot += out.loss.item()
        print(f"      ep{ep+1}/{epochs} loss={tot/len(loader):.4f}", flush=True)
    model.eval()


def snapshot(model):
    """Copy of current trainable (LoRA) params, for L2-SP / EWC anchors."""
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def fisher_diag(model, loader, device):
    """Diagonal Fisher of the trainable params over skill A (for EWC)."""
    _prep_train(model)
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    n_b = 0
    for b in loader:
        model.zero_grad(); out = model(**b); out.loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.detach() ** 2
        n_b += 1
    for n in fisher:
        fisher[n] /= max(n_b, 1)
    model.eval()
    return fisher


def train_regularized(model, loader, device, epochs, lr, anchor, penalty, lam):
    """penalty in {'l2sp','ewc'}: add lam * sum w*(theta-theta_A)^2 to the loss,
    where w=1 (l2sp) or w=Fisher (ewc)."""
    _prep_train(model)
    opt = torch.optim.AdamW(trainable(model), lr=lr)
    fisher = penalty if isinstance(penalty, dict) else None
    for ep in range(epochs):
        tot = 0.0
        for b in loader:
            opt.zero_grad(); out = model(**b); loss = out.loss
            reg = 0.0
            for n, p in model.named_parameters():
                if p.requires_grad and n in anchor:
                    d = (p - anchor[n]) ** 2
                    reg = reg + (fisher[n] * d).sum() if fisher is not None else reg + d.sum()
            loss = loss + lam * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable(model), 1.0); opt.step()
            tot += float(out.loss.item())
        print(f"      ep{ep+1}/{epochs} loss={tot/len(loader):.4f} (+reg)", flush=True)
    model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--pair", default="RDT", choices=["DIR", "RDT"])
    ap.add_argument("--method", required=True,
                    choices=["naive", "placement", "l2sp", "ewc", "replay"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-eval", type=int, default=48)
    ap.add_argument("--n-obj", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lam", type=float, default=None, help="reg strength (l2sp/ewc)")
    ap.add_argument("--replay-k", type=int, default=16)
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

    # placement method routes off the LLM locus; every other method uses full LLM LoRA.
    place = "nonllm" if args.method == "placement" else "llm"
    print(f"[cl|{args.model}|{args.pair}|{args.method}|place={place}|seed{args.seed}]",
          flush=True)
    model, processor = load_vlm(cfg, args.device)
    model, n_targets, _ = apply_lora(model, cfg, place, rank=args.rank)
    kind = cfg["kind"]

    # ---- train skill A (identical across methods) ----
    train_plain(model, _loader(base_tr, processor, kind, args.device), args.device,
                args.epochs, args.lr)
    acc_before = evaluate(model, processor, kind, base_ev, args.device)
    print(f"  A acc before B: {acc_before:.3f}", flush=True)

    # ---- prepare method-specific state, then train skill B ----
    lam = args.lam
    if args.method in ("naive", "placement"):
        train_plain(model, _loader(conf_tr, processor, kind, args.device), args.device,
                    args.epochs, args.lr)
    elif args.method == "l2sp":
        lam = lam if lam is not None else 1.0
        anchor = snapshot(model)
        train_regularized(model, _loader(conf_tr, processor, kind, args.device),
                          args.device, args.epochs, args.lr, anchor, "l2sp", lam)
    elif args.method == "ewc":
        lam = lam if lam is not None else 1e4
        anchor = snapshot(model)
        fisher = fisher_diag(model, _loader(base_tr, processor, kind, args.device), args.device)
        train_regularized(model, _loader(conf_tr, processor, kind, args.device),
                          args.device, args.epochs, args.lr, anchor, fisher, lam)
    elif args.method == "replay":
        # rehearse k stored A examples interleaved with B
        replay_items = base_tr[:args.replay_k]
        mixed = conf_tr + replay_items
        train_plain(model, _loader(mixed, processor, kind, args.device), args.device,
                    args.epochs, args.lr)

    acc_after = evaluate(model, processor, kind, base_ev, args.device)
    acquired = evaluate(model, processor, kind, conf_ev, args.device)
    forgetting = round(acc_before - acc_after, 4)
    print(f"  A after: {acc_after:.3f} | acquired(B): {acquired:.3f} | "
          f">>> FORGETTING({args.method}) = {forgetting:+.3f}", flush=True)

    rec = {"model": args.model, "exp": "clbaseline", "pair": args.pair,
           "method": args.method, "place": place, "seed": args.seed,
           "rank": args.rank, "epochs": args.epochs, "lr": args.lr, "lam": lam,
           "replay_k": args.replay_k if args.method == "replay" else None,
           "acc_before": round(acc_before, 4), "acc_after": round(acc_after, 4),
           "acquired": round(acquired, 4), "forgetting": forgetting}
    out = Path(args.out) if args.out else Path("results") / f"stage7_clbaseline_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
