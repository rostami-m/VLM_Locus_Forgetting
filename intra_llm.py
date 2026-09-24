"""N2 — intra-LLM layer-band locus: WHERE inside the LLM does conflict bite?

Stage 1 established the LLM backbone is the conflict locus at MODULE granularity.
This drills in: partition the LLM's decoder layers into early/mid/late bands, place
an equal-width LoRA on ONE band, and measure forgetting per band and conflict type.
This is the direct VLM analogue of the parent project's capacity_control.py bands,
and connects to HiDe-LLaVA / D-MoLE (intra-LLM depth). Prediction (from parent):
mid/late worst for readout-style conflict; the band, not just the module, matters.

Reuses load_vlm / datasets / train / evaluate from vlm_locus; only the LoRA target
selection changes (LLM layers within [start,end)).

Usage:
  python3 intra_llm.py --model qwen2vl --pair RDT --band mid --seed 42 \
      --device cuda --out results/stage8_intrallm_qwen2vl.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    raise SystemExit("peft required")

import vis_skills
from vlm_locus import (set_global_seed, MODELS, load_vlm, VLMSkillDataset, collate_train, evaluate,
                       LINEAR_LEAVES)


def llm_layer_indices(model, cfg):
    """Sorted unique decoder-layer indices inside the LLM sub-network."""
    llm = cfg["llm_marker"]
    idxs = set()
    pat = re.compile(r"layers\.(\d+)\.")
    for name, _ in model.named_modules():
        if llm in name and "layers." in name:
            m = pat.search(name)
            if m:
                idxs.add(int(m.group(1)))
    return sorted(idxs)


def band_range(n_layers, band, width=None):
    """early/mid/late equal-width bands over n_layers LLM decoder layers."""
    w = width or max(1, n_layers // 3)
    if band == "early":
        return (0, w)
    if band == "mid":
        s = n_layers // 2 - w // 2
        return (s, s + w)
    return (n_layers - w, n_layers)  # late


def band_targets(model, cfg, lo, hi):
    """LoRA target names: LLM Linear projections in decoder layers [lo,hi)."""
    llm = cfg["llm_marker"]
    pat = re.compile(r"layers\.(\d+)\.")
    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if llm not in name or "layers." not in name:
            continue
        m = pat.search(name)
        if not m:
            continue
        li = int(m.group(1))
        if lo <= li < hi and name.split(".")[-1] in LINEAR_LEAVES:
            targets.append(name)
    return targets


def _loader(items, processor, kind, device):
    return DataLoader(VLMSkillDataset(items, processor, kind), batch_size=1,
                      shuffle=True,
                      collate_fn=lambda b: collate_train(b, processor, kind, device))


def train_plain(model, loader, epochs, lr):
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for ep in range(epochs):
        tot = 0.0
        for b in loader:
            opt.zero_grad(); out = model(**b); out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); tot += out.loss.item()
        print(f"      ep{ep+1}/{epochs} loss={tot/len(loader):.4f}", flush=True)
    model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--pair", default="RDT", choices=["DIR", "RDT"])
    ap.add_argument("--band", required=True, choices=["early", "mid", "late"])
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
    n_layers = len(llm_layer_indices(model, cfg))
    lo, hi = band_range(n_layers, args.band)
    targets = band_targets(model, cfg, lo, hi)
    assert targets, f"no LLM targets in band {args.band} [{lo},{hi}) of {n_layers} layers"
    print(f"[intrallm|{args.model}|{args.pair}|band={args.band}({lo}-{hi})/"
          f"{n_layers}L|seed{args.seed}] {len(targets)} targets", flush=True)
    lcfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=targets,
                      lora_dropout=0.05, bias="none")
    model = get_peft_model(model, lcfg)

    train_plain(model, _loader(base_tr, processor, kind, args.device), args.epochs, args.lr)
    acc_before = evaluate(model, processor, kind, base_ev, args.device)
    print(f"  A before B: {acc_before:.3f}", flush=True)
    train_plain(model, _loader(conf_tr, processor, kind, args.device), args.epochs, args.lr)
    acc_after = evaluate(model, processor, kind, base_ev, args.device)
    acquired = evaluate(model, processor, kind, conf_ev, args.device)
    forgetting = round(acc_before - acc_after, 4)
    print(f"  A after: {acc_after:.3f} | acquired: {acquired:.3f} | "
          f">>> FORGETTING(llm-{args.band}) = {forgetting:+.3f}", flush=True)

    rec = {"model": args.model, "exp": "intrallm", "pair": args.pair,
           "band": args.band, "band_layers": [lo, hi], "n_llm_layers": n_layers,
           "seed": args.seed, "rank": args.rank, "n_targets": len(targets),
           "acc_before": round(acc_before, 4), "acc_after": round(acc_after, 4),
           "acquired": round(acquired, 4), "forgetting": forgetting}
    out = Path(args.out) if args.out else Path("results") / f"stage8_intrallm_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
