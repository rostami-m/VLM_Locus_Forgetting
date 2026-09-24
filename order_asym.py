"""L3 — order asymmetry + forward transfer. New phenomenon beyond A->B forgetting.

For a conflict pair, on ONE module placement, measure:
  A->B: train A, acc_A0; train B, acc_A1 (forget_AB = A0-A1), acquiredB
  B->A: train B, acc_B0; train A, acc_B1 (forget_BA = B0-B1), acquiredA
  forward transfer: acquiredB_after_A  vs  acquiredB_fromScratch  (does A help/hurt B?)
Asymmetry = forget_AB - forget_BA. A large asymmetry at the locus is a new result:
forgetting depends on WHICH skill was learned first, not just that they conflict.

Usage:
  python3 order_asym.py --model qwen2vl --pair RDT --place llm --seed 42 \
      --device cuda --out results/stage23_order_qwen2vl.jsonl
"""
from __future__ import annotations
import argparse, json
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


def _loader(items, processor, kind, device):
    return DataLoader(VLMSkillDataset(items, processor, kind), batch_size=1, shuffle=True,
                      collate_fn=lambda b: collate_train(b, processor, kind, device))


def _prep(model):
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"): model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"): model.enable_input_require_grads()


def fresh_adapter(cfg, device, place, rank):
    model, processor = load_vlm(cfg, device); discover_markers(model, cfg)
    t,_ = select_targets(model, cfg, place)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2*rank, target_modules=t,
                                             lora_dropout=0.05, bias="none"))
    return model, processor


def train(model, loader, epochs, lr):
    _prep(model); model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(epochs):
        for b in loader:
            opt.zero_grad(); out = model(**b); out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0); opt.step()
    model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl"); ap.add_argument("--pair", default="RDT", choices=["DIR","RDT"])
    ap.add_argument("--place", default="llm", choices=["vision","projector","llm","nonllm"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=48); ap.add_argument("--n-eval", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_global_seed(args.seed)   # seed torch/numpy/random, not just the scene RNG
    if args.device == "auto": args.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MODELS[args.model]
    A, B = vis_skills.PAIR_BY_KEY[args.pair]
    Atr, Aev = vis_skills.train_eval_split(A, args.n_train, args.n_eval, base_seed=args.seed, n_obj=4)
    Btr, Bev = vis_skills.train_eval_split(B, args.n_train, args.n_eval, base_seed=args.seed, n_obj=4)
    kind = cfg["kind"]
    def L(items, m, p): return _loader(items, p, kind, args.device)

    # --- A -> B ---
    m1, proc = fresh_adapter(cfg, args.device, args.place, args.rank)
    train(m1, L(Atr,m1,proc), args.epochs, args.lr); accA0 = evaluate(m1, proc, kind, Aev, args.device)
    train(m1, L(Btr,m1,proc), args.epochs, args.lr); accA1 = evaluate(m1, proc, kind, Aev, args.device)
    acqB_afterA = evaluate(m1, proc, kind, Bev, args.device)
    forget_AB = round(accA0-accA1,4)
    del m1
    # --- B -> A ---
    m2, proc2 = fresh_adapter(cfg, args.device, args.place, args.rank)
    train(m2, L(Btr,m2,proc2), args.epochs, args.lr); accB0 = evaluate(m2, proc2, kind, Bev, args.device)
    train(m2, L(Atr,m2,proc2), args.epochs, args.lr); accB1 = evaluate(m2, proc2, kind, Bev, args.device)
    forget_BA = round(accB0-accB1,4)
    del m2
    # --- B from scratch (forward-transfer baseline) ---
    m3, proc3 = fresh_adapter(cfg, args.device, args.place, args.rank)
    train(m3, L(Btr,m3,proc3), args.epochs, args.lr); acqB_scratch = evaluate(m3, proc3, kind, Bev, args.device)
    del m3

    fwt = round(acqB_afterA - acqB_scratch, 4)
    asym = round(forget_AB - forget_BA, 4)
    print(f"[order|{args.model}|{args.pair}|{args.place}|s{args.seed}] "
          f"forget_AB={forget_AB} forget_BA={forget_BA} asym={asym} FWT(B)={fwt}", flush=True)
    rec = {"model": args.model, "exp": "order_asym", "pair": args.pair, "place": args.place,
           "seed": args.seed, "accA0": round(accA0,4), "accA1": round(accA1,4),
           "accB0": round(accB0,4), "accB1": round(accB1,4),
           "forget_AB": forget_AB, "forget_BA": forget_BA, "asymmetry": asym,
           "acqB_afterA": round(acqB_afterA,4), "acqB_scratch": round(acqB_scratch,4), "fwt": fwt}
    out = Path(args.out) if args.out else Path("results")/f"stage23_order_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f: f.write(json.dumps(rec)+"\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
