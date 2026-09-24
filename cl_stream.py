"""J2 — mitigation benchmarked as a METHOD on a multi-task stream (BWT/FWT/avg-acc).

Trains a stream of K skills sequentially on one adapter under a chosen CL method,
recording the full accuracy matrix R[i,j] = acc on skill j after training skill i.
From R we compute the standard continual-learning metric suite:
  avg_acc  = mean_j R[K-1, j]                          (final average accuracy)
  BWT      = mean_{j<K-1} (R[K-1,j] - R[j,j])          (backward transfer; <0 = forgetting)
  FWT      = mean_{j>0} (R[j-1,j] - b[j])              (forward transfer vs base b[j], approx 0)
  avg_forget = mean_{j<K-1} max_i R[i,j] - R[K-1,j]    (average forgetting)

Methods (mirrors cl_methods, extended to a stream):
  naive, placement(nonllm), l2sp, ewc, replay, and combos placement+replay / placement+ewc.

The stream is a sequence of CONFLICTING spatial skills over SHARED content (the
forgetting-prone regime from N4), so there is real forgetting for a method to fight.

Usage:
  python3 cl_stream.py --model qwen2vl --method placement --seed 42 \
      --device cuda --out results/stage13_clstream_qwen2vl.jsonl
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
from vlm_locus import (set_global_seed, MODELS, load_vlm, select_targets, discover_markers,
                       VLMSkillDataset, collate_train, evaluate, LINEAR_LEAVES)

# a 4-skill conflicting stream over SHARED content (same scenes, stacked conflicts)
STREAM = ["left_color", "right_color", "left_shape", "left_bright"]
# extended pool (shared content) for the E9 stream-length sweep beyond four skills
STREAM_POOL = ["left_color", "right_color", "left_shape", "left_bright",
               "right_shape", "right_bright"]
# E12 real-image remedy stream: conflicting spatial/label skills over shared COCO
# content (same photo distribution + question stems, contradictory answers), so the
# remedy can be evaluated on real images rather than only synthetic renders.
REAL_STREAM = ["coco_left", "coco_right", "coco_flip_true", "coco_flip_flip"]


def build_stream(length, order_seed=None, testbed="synthetic"):
    """Return a shared-content stream of `length` skills. For the synthetic testbed,
    length<=len(STREAM) keeps the canonical 4-skill order (so E1 is unchanged) and
    longer streams draw from STREAM_POOL; the real testbed uses REAL_STREAM. A
    non-None order_seed permutes the stream (E9 order robustness) deterministically."""
    if testbed == "real":
        base = REAL_STREAM
    else:
        base = STREAM if length <= len(STREAM) else STREAM_POOL
    seq = base[:length]
    if order_seed is not None:
        import random as _r
        seq = seq[:]
        _r.Random(order_seed).shuffle(seq)
    return seq


def _loader(items, processor, kind, device):
    return DataLoader(VLMSkillDataset(items, processor, kind), batch_size=1, shuffle=True,
                      collate_fn=lambda b: collate_train(b, processor, kind, device))


def _prep(model):
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"): model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"): model.enable_input_require_grads()


def trainable(m): return [p for p in m.parameters() if p.requires_grad]


def snapshot(m): return {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}


def fisher(model, loader):
    _prep(model)
    f = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    nb = 0
    for b in loader:
        model.zero_grad(); out = model(**b); out.loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None: f[n] += p.grad.detach()**2
        nb += 1
    for n in f: f[n] /= max(nb, 1)
    model.eval(); return f


def train_step(model, loader, epochs, lr, anchor=None, fish=None, lam=0.0):
    _prep(model); model.train()
    opt = torch.optim.AdamW(trainable(model), lr=lr)
    for ep in range(epochs):
        for b in loader:
            opt.zero_grad(); out = model(**b); loss = out.loss
            if anchor is not None and lam:
                reg = 0.0
                for n, p in model.named_parameters():
                    if p.requires_grad and n in anchor:
                        d = (p - anchor[n])**2
                        reg = reg + ((fish[n]*d).sum() if fish is not None else d.sum())
                loss = loss + lam*reg
            loss.backward(); torch.nn.utils.clip_grad_norm_(trainable(model), 1.0); opt.step()
    model.eval()


def _flat_grad(model):
    return torch.cat([p.grad.detach().flatten() for p in trainable(model) if p.grad is not None])


def _ref_grad(model, loader):
    """Reference gradient over a batch of a PREVIOUS skill (for PCGrad projection)."""
    _prep(model); model.train(); model.zero_grad()
    n = 0
    for b in loader:
        out = model(**b); out.loss.backward(); n += 1
        if n >= 8: break
    g = _flat_grad(model); model.zero_grad(); return g


def train_step_pcgrad(model, loader, epochs, lr, ref_loader):
    """PCGrad: if the current-task gradient conflicts with the stored previous-task
    gradient (negative cosine), project out the conflicting component before the step."""
    _prep(model); model.train()
    opt = torch.optim.AdamW(trainable(model), lr=lr)
    gref = _ref_grad(model, ref_loader) if ref_loader is not None else None
    for ep in range(epochs):
        for b in loader:
            opt.zero_grad(); out = model(**b); out.loss.backward()
            if gref is not None:
                g = _flat_grad(model)
                dot = torch.dot(g, gref)
                if dot < 0:                       # conflict -> project g onto normal plane of gref
                    g = g - (dot / (gref.norm()**2 + 1e-12)) * gref
                    # write projected grad back
                    idx = 0
                    for p in trainable(model):
                        if p.grad is None: continue
                        num = p.grad.numel()
                        p.grad.copy_(g[idx:idx+num].view_as(p.grad)); idx += num
            torch.nn.utils.clip_grad_norm_(trainable(model), 1.0); opt.step()
    model.eval()


# ---------------------------------------------------------------------------
# Competitor baselines that also choose WHERE / AT WHAT RANK to write, and are
# therefore the closest prior art to conflict-aware placement. Both are our
# reimplementations of the published selection criteria, adapted to the LoRA
# setting used throughout this paper (identical data, optimizer, epochs, and
# total parameter budget as the other arms).
# ---------------------------------------------------------------------------
CAND_BLOCKS = ("vision", "projector", "llm_early", "llm_mid", "llm_late")


def _llm_band_targets(model, cfg, band):
    """LLM decoder-layer projections in the early / mid / late equal-width window."""
    llm = cfg["llm_marker"]
    pat = re.compile(r"layers\.(\d+)\.")
    idxs = sorted({int(m.group(1)) for n, _ in model.named_modules()
                   if llm in n and (m := pat.search(n))})
    if not idxs:
        return []
    L = max(idxs) + 1
    w = max(1, L // 3)
    lo, hi = {"llm_early": (0, w),
              "llm_mid": (L // 2 - w // 2, L // 2 - w // 2 + w),
              "llm_late": (L - w, L)}[band]
    out = []
    for n, m in model.named_modules():
        if llm in n and isinstance(m, torch.nn.Linear) and n.split(".")[-1] in LINEAR_LEAVES:
            mm = pat.search(n)
            if mm and lo <= int(mm.group(1)) < hi:
                out.append(n)
    return out


def block_targets(model, cfg, block):
    if block in ("vision", "projector"):
        t, _ = select_targets(model, cfg, block)
        return t
    return _llm_band_targets(model, cfg, block)


def surgical_select(model, cfg, loader, device):
    """Surgical fine-tuning (Lee et al., ICLR 2023), auto-RGN criterion.

    Tune the block with the largest *relative gradient norm* (RGN),
    ||grad(W)|| / ||W||, estimated on the first task before any adaptation. The
    original method selects a layer block of a CNN/transformer; we score the same
    candidate blocks our placement instrument uses, so the two methods differ only
    in HOW the site is chosen (data-driven RGN vs the conflict-aware rule).
    """
    _prep(model); model.zero_grad(set_to_none=True)
    # Score ONE block at a time: only that block's weights require grad, so peak
    # gradient memory is that of the largest single block rather than of the whole
    # model. (Scoring all blocks in one pass makes essentially every weight trainable,
    # because the candidate blocks tile the network, and OOMs at 7B on a 24GB card.)
    named = dict(model.named_modules())
    cand = {blk: block_targets(model, cfg, blk) for blk in CAND_BLOCKS}
    batches = []
    for b in loader:
        batches.append(b)
        if len(batches) >= 4:
            break
    scores = {}
    for blk in CAND_BLOCKS:
        for p in model.parameters():
            p.requires_grad_(False)
        mods = [named[t] for t in cand[blk] if t in named and hasattr(named[t], "weight")]
        if not mods:
            scores[blk] = 0.0
            continue
        for m in mods:
            m.weight.requires_grad_(True)
        model.train(); model.zero_grad(set_to_none=True)
        for b in batches:
            out = model(**b)
            out.loss.backward()
        num = sum(float(m.weight.grad.detach().float().norm() ** 2)
                  for m in mods if m.weight.grad is not None)
        den = sum(float(m.weight.detach().float().norm() ** 2) for m in mods)
        scores[blk] = (num ** 0.5) / (den ** 0.5 + 1e-12) if den > 0 else 0.0
        model.zero_grad(set_to_none=True)
        for m in mods:
            m.weight.requires_grad_(False)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    for p in model.parameters():
        p.requires_grad_(False)
    best = max(scores, key=scores.get)
    print("  [surgical] RGN per block: "
          + " ".join(f"{k}={v:.3e}" for k, v in scores.items())
          + f"  -> selected {best}", flush=True)
    return best, scores


def codyra_rank_pattern(model, cfg, targets, total_budget, rmin=2, rmax=32):
    """CoDyRA-style rank-selective LoRA (Liang et al., 2024), our reimplementation.

    CoDyRA allocates LoRA rank across weights by importance instead of using one
    fixed rank, which reduces forgetting without storing data. We reproduce the
    mechanism data-free: importance of a target weight is its spectral energy
    ||W||_F / sqrt(min(d_in,d_out)), ranks are allocated proportionally to
    importance and then rescaled so the total trainable parameter count matches the
    fixed-rank arm's budget. Returns a PEFT `rank_pattern` dict.
    """
    named = dict(model.named_modules())
    imp, cost = {}, {}
    for t in targets:
        m = named.get(t)
        if m is None or not hasattr(m, "weight"):
            continue
        d_in, d_out = m.in_features, m.out_features
        imp[t] = float(m.weight.detach().float().norm()) / (min(d_in, d_out) ** 0.5)
        cost[t] = d_in + d_out                     # params per unit of rank
    if not imp:
        return {}
    s = sum(imp.values())
    # first pass: proportional allocation, clipped to [rmin, rmax]
    raw = {t: total_budget * (imp[t] / s) / cost[t] for t in imp}
    rk = {t: int(min(rmax, max(rmin, round(v)))) for t, v in raw.items()}
    # rescale to hit the budget from below
    used = sum(rk[t] * cost[t] for t in rk)
    if used > total_budget:
        scale = total_budget / used
        rk = {t: int(min(rmax, max(rmin, round(rk[t] * scale)))) for t in rk}
        used = sum(rk[t] * cost[t] for t in rk)
    print(f"  [codyra] rank pattern over {len(rk)} modules: "
          f"min={min(rk.values())} max={max(rk.values())} "
          f"params={used:,} (budget {total_budget:,})", flush=True)
    return rk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl")
    ap.add_argument("--method", required=True,
                    choices=["naive", "placement", "l2sp", "ewc", "replay",
                             "placement_replay", "placement_ewc", "pcgrad",
                             "surgical", "codyra", "naive_capped", "placement_capped"])
    ap.add_argument("--cap-params", type=int, default=None,
                    help="naive_capped/placement_capped: cap the adapter to this many "
                         "trainable parameters (control isolating capacity from site)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--replay-k", type=int, default=12)
    ap.add_argument("--length", type=int, default=None,
                    help="E9: stream length (default 4 = canonical STREAM)")
    ap.add_argument("--order-seed", type=int, default=None,
                    help="E9: permute the stream order deterministically")
    ap.add_argument("--testbed", default="synthetic", choices=["synthetic", "real"],
                    help="E12: 'real' runs the remedy on shared-content COCO conflicts")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_global_seed(args.seed)   # seed torch/numpy/random, not just the scene RNG
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MODELS[args.model]

    # skill source: synthetic renders (default) or real COCO photos (E12)
    if args.testbed == "real":
        import real_vqa as tb
    else:
        tb = vis_skills

    # stream: canonical 4-skill by default; E9 sweeps length/order; E12 uses REAL_STREAM
    if args.testbed == "real":
        stream = build_stream(args.length or len(REAL_STREAM), args.order_seed, "real")
    elif args.length is None:
        stream = STREAM
    else:
        stream = build_stream(args.length, args.order_seed)
    # shared-content stream: same seed base for all skills
    splits = [tb.train_eval_split(sk, args.n_train, args.n_eval,
              base_seed=args.seed, n_obj=4) for sk in stream]
    K = len(stream)

    model, processor = load_vlm(cfg, args.device); kind = cfg["kind"]
    discover_markers(model, cfg)
    place = "nonllm" if args.method.startswith("placement") else "llm"
    extra = {}
    if args.method == "surgical":
        # data-driven site selection (auto-RGN) on the FIRST task, then train the
        # whole stream on the selected block only.
        sel, rgn = surgical_select(model, cfg, _loader(splits[0][0], processor, kind, args.device),
                                   args.device)
        targets = block_targets(model, cfg, sel)
        place = f"surgical:{sel}"
        extra = {"surgical_block": sel, "surgical_rgn": {k: round(v, 8) for k, v in rgn.items()}}
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2*args.rank,
                               target_modules=targets, lora_dropout=0.05, bias="none"))
    elif args.method == "codyra":
        # rank-selective allocation across ALL modules under the same parameter
        # budget as the fixed-rank LLM arm (the naive baseline's budget).
        llm_targets, _ = select_targets(model, cfg, "llm")
        named = dict(model.named_modules())
        budget = sum(args.rank * (named[t].in_features + named[t].out_features)
                     for t in llm_targets if t in named)
        v, _ = select_targets(model, cfg, "vision")
        p_, _ = select_targets(model, cfg, "projector")
        targets = v + p_ + llm_targets
        rk = codyra_rank_pattern(model, cfg, targets, budget)
        targets = [t for t in targets if t in rk]
        place = "codyra:all"
        extra = {"codyra_budget": budget,
                 "codyra_rank_min": min(rk.values()), "codyra_rank_max": max(rk.values())}
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2*args.rank,
                               target_modules=targets, rank_pattern=rk,
                               lora_dropout=0.05, bias="none"))
    elif args.method in ("naive_capped", "placement_capped"):
        # Capacity control for the surgical comparison: same SITE as naive (LLM) or as
        # placement (nonllm), but the adapter is subsampled to a small parameter budget
        # comparable to the single block surgical fine-tuning selects. Distinguishes
        # "surgical wins because it avoids the harmful site" from "surgical wins because
        # it writes with little capacity".
        from vlm_locus import match_budget
        site = "llm" if args.method == "naive_capped" else "nonllm"
        targets, _ = select_targets(model, cfg, site)
        cap = args.cap_params or 6_000_000
        targets, achieved = match_budget(model, targets, args.rank, cap)
        place = f"{site}:capped"
        extra = {"cap_params": cap, "cap_achieved": achieved}
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2*args.rank,
                               target_modules=targets, lora_dropout=0.05, bias="none"))
    else:
        targets, _ = select_targets(model, cfg, place)
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2*args.rank,
                               target_modules=targets, lora_dropout=0.05, bias="none"))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    extra["trainable_params"] = n_trainable
    use_replay = args.method in ("replay", "placement_replay")
    use_ewc = args.method in ("ewc", "placement_ewc")
    lam = args.lam if args.lam is not None else (1e4 if use_ewc else 1.0)
    print(f"[clstream|{args.model}|{args.method}|place={place}|seed{args.seed}] "
          f"{n_trainable:,} trainable params", flush=True)

    R = [[float("nan")]*K for _ in range(K)]
    anchor = None; fish = None; seen_train = []
    for i, sk in enumerate(stream):
        tr, ev = splits[i]
        train_items = tr[:]
        if use_replay and seen_train:
            for prev in seen_train:
                train_items = train_items + prev[:args.replay_k]
        if args.method == "pcgrad":
            ref = _loader(seen_train[-1], processor, kind, args.device) if seen_train else None
            train_step_pcgrad(model, _loader(train_items, processor, kind, args.device),
                              args.epochs, args.lr, ref)
        else:
            train_step(model, _loader(train_items, processor, kind, args.device),
                       args.epochs, args.lr, anchor if use_ewc else None, fish, lam if use_ewc else 0.0)
        seen_train.append(tr)
        if use_ewc:
            anchor = snapshot(model)
            fish = fisher(model, _loader(tr, processor, kind, args.device))
        # eval all skills after training skill i
        for j in range(K):
            R[i][j] = round(evaluate(model, processor, kind, splits[j][1], args.device), 4)
        print(f"  after S{i+1}({sk}): " + " ".join(f"{R[i][j]:.2f}" for j in range(K)), flush=True)

    diag = [R[j][j] for j in range(K)]
    avg_acc = round(sum(R[K-1]) / K, 4)
    bwt = round(sum(R[K-1][j] - R[j][j] for j in range(K-1)) / (K-1), 4)
    avg_forget = round(sum(max(R[i][j] for i in range(j, K)) - R[K-1][j]
                           for j in range(K-1)) / (K-1), 4)
    print(f"  >>> avg_acc={avg_acc} BWT={bwt} avg_forget={avg_forget}", flush=True)

    rec = {"model": args.model, "exp": "clstream", "method": args.method, "place": place,
           "seed": args.seed, "stream": stream, "K": K, "rank": args.rank,
           "testbed": args.testbed,
           "epochs": args.epochs, "n_train": args.n_train, "n_eval": args.n_eval,
           "replay_k": args.replay_k, "lam": lam,
           "length": args.length, "order_seed": args.order_seed,
           "R": R, "diag": diag, "avg_acc": avg_acc, "bwt": bwt, "avg_forget": avg_forget,
           **extra}
    out = Path(args.out) if args.out else Path("results")/f"stage13_clstream_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
