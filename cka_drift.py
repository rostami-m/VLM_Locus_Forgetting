"""L1 — representational drift at the locus (CKA). Mechanistic depth.

Beyond black-box forgetting: measure HOW the LLM's representation of skill A changes
when a conflicting skill B overwrites it. We train A (full-module LoRA), record the
per-LLM-layer hidden states on skill-A eval inputs, train B on the SAME adapter,
re-record, and compute per-layer linear CKA between the before/after representations.
Low CKA = the representation at that layer was rewritten.

Prediction: CKA drops MOST at the conflict-locus layers (early for DIR, late for RDT),
i.e. the representational drift co-locates with where forgetting bites. Turns
"forgetting localizes" into "the representation at the locus is what gets rewritten".

No conflict/compatible arms needed here — this profiles a single conflict pair.
Usage:
  python3 cka_drift.py --model qwen2vl --pair RDT --seed 42 --device cuda \
      --out results/stage22_cka_qwen2vl.jsonl
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import torch
from torch.utils.data import DataLoader
try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    raise SystemExit("peft required")
import vis_skills
from vlm_locus import (set_global_seed, MODELS, load_vlm, select_targets, discover_markers,
                       VLMSkillDataset, collate_train)
from intra_llm import llm_layer_indices


def _loader(items, processor, kind, device):
    return DataLoader(VLMSkillDataset(items, processor, kind), batch_size=1, shuffle=False,
                      collate_fn=lambda b: collate_train(b, processor, kind, device))


def _prep(model):
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"): model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"): model.enable_input_require_grads()


def train(model, loader, epochs, lr):
    _prep(model); model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(epochs):
        for b in loader:
            opt.zero_grad(); out = model(**b); out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
    model.eval()


def linear_cka(X, Y):
    """Linear CKA between two [n, d] activation matrices (mean-centered).
    Computed in float64 and sanitized: rows with non-finite activations are dropped
    (a diverged/overflowed forward on a few eval items shouldn't NaN the whole layer).
    Returns None if the layer is degenerate (no finite rows or zero variance)."""
    X = X.double(); Y = Y.double()
    finite = torch.isfinite(X).all(dim=1) & torch.isfinite(Y).all(dim=1)
    if finite.sum() < 2:
        return None
    X = X[finite]; Y = Y[finite]
    X = X - X.mean(0, keepdim=True); Y = Y - Y.mean(0, keepdim=True)
    xy = (X.T @ Y).norm() ** 2
    xx = (X.T @ X).norm(); yy = (Y.T @ Y).norm()
    if not (torch.isfinite(xx) and torch.isfinite(yy)) or xx <= 0 or yy <= 0:
        return None
    val = float(xy / (xx * yy))
    return val if val == val and abs(val) != float("inf") else None


@torch.no_grad()
def layer_reps(model, processor, kind, items, device, layer_mods):
    """Mean-pooled hidden state per LLM layer, stacked over eval items -> {layer: [n,d]}."""
    model.eval()
    if hasattr(model, "config"): model.config.use_cache = True
    acc = {name: [] for name in layer_mods}
    hooks = []
    buf = {}
    def mk(name):
        def h(m, i, o):
            t = o[0] if isinstance(o, tuple) else o
            buf[name] = t.detach().float().mean(dim=1).squeeze(0).cpu()  # mean over seq -> [d]
        return h
    for name, mod in layer_mods.items():
        hooks.append(mod.register_forward_hook(mk(name)))
    from vlm_locus import _chat_text
    for it in items:
        prompt = _chat_text(processor, kind, it["question"])
        enc = processor(text=[prompt], images=[it["image"]], return_tensors="pt").to(device)
        buf.clear(); model(**{k: v for k, v in enc.items()})
        for name in layer_mods:
            if name in buf: acc[name].append(buf[name])
    for h in hooks: h.remove()
    return {name: torch.stack(v) for name, v in acc.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl"); ap.add_argument("--pair", default="RDT", choices=["DIR","RDT"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=48); ap.add_argument("--n-eval", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_global_seed(args.seed)   # seed torch/numpy/random, not just the scene RNG
    if args.device == "auto": args.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MODELS[args.model]
    base_skill, conf_skill = vis_skills.PAIR_BY_KEY[args.pair]
    base_tr, base_ev = vis_skills.train_eval_split(base_skill, args.n_train, args.n_eval, base_seed=args.seed, n_obj=4)
    conf_tr, _ = vis_skills.train_eval_split(conf_skill, args.n_train, args.n_eval, base_seed=args.seed, n_obj=4)
    model, processor = load_vlm(cfg, args.device); kind = cfg["kind"]
    discover_markers(model, cfg)
    tv,_=select_targets(model,cfg,"vision"); tp,_=select_targets(model,cfg,"projector"); tl,_=select_targets(model,cfg,"llm")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2*args.rank,
                           target_modules=tv+tp+tl, lora_dropout=0.05, bias="none"))
    # pick ~6 evenly-spaced LLM decoder layers to profile
    idxs = llm_layer_indices(model, cfg); n=len(idxs)
    picks = [idxs[int(k*(n-1)/5)] for k in range(6)]
    named = dict(model.named_modules())
    layer_mods = {}
    for li in picks:
        cand = [nm for nm in named if cfg["llm_marker"] in nm and re.search(rf"layers\.{li}$", nm)]
        if cand: layer_mods[f"L{li}"] = named[cand[0]]

    train(model, _loader(base_tr, processor, kind, args.device), args.epochs, args.lr)
    reps_before = layer_reps(model, processor, kind, base_ev, args.device, layer_mods)
    train(model, _loader(conf_tr, processor, kind, args.device), args.epochs, args.lr)
    reps_after = layer_reps(model, processor, kind, base_ev, args.device, layer_mods)

    cka = {}
    for name in layer_mods:
        if name in reps_before and name in reps_after:
            v = linear_cka(reps_before[name], reps_after[name])
            if v is not None:
                cka[name] = round(v, 4)
    print(f"[cka|{args.model}|{args.pair}|seed{args.seed}] per-layer CKA(before,after): {cka}", flush=True)
    print(f"  (LOW cka = representation rewritten; expect min at conflict locus)", flush=True)
    # Refuse to persist a degenerate row: need most profiled layers to be finite so the
    # supervisor retries a bad run instead of logging NaNs (the old LLaVA failure mode).
    if len(cka) < max(2, len(layer_mods) - 1):
        raise SystemExit(f"CKA degenerate: only {len(cka)}/{len(layer_mods)} layers finite; not saving")
    rec = {"model": args.model, "exp": "cka_drift", "pair": args.pair, "seed": args.seed,
           "layers": picks, "cka": cka}
    out = Path(args.out) if args.out else Path("results")/f"stage22_cka_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f: f.write(json.dumps(rec)+"\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
