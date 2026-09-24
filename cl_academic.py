"""Academic-benchmark continual instruction-tuning stream.

Runs a stream of standard academic VQA tasks (academic_data.py) sequentially on one
adapter, recording the full accuracy matrix R[i,j] and the CL metric suite
(avg_acc, BWT, avg_forget). Two modes:

  (B) METHOD head-to-head  (--method M):  place adapter per method (nonllm for
      placement*, llm otherwise) and compare conflict-aware placement to the CL
      toolbox on the benchmarks the field uses.
  (A) LOCUS generalization (--place V|P|M with --method naive): force the naive
      adapter onto one locus and ask whether forgetting still concentrates at the
      LLM on a natural, uncontrolled stream.

Reuses the method machinery (EWC/replay/PCGrad/placement) from cl_stream.py and the
model load/train/eval from vlm_locus.py; the only new piece is the data (academic_data)
and VQA-soft-accuracy scoring.

Usage:
  python3 cl_academic.py --model qwen2vl --method placement --seed 42 --device cuda \
      --out results/stage26_academic_qwen2vl.jsonl
  python3 cl_academic.py --model qwen2vl --method naive --place llm --seed 42 ...   # locus mode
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

from vlm_locus import (set_global_seed, MODELS, load_vlm, select_targets, discover_markers,
                       VLMSkillDataset, collate_train, _chat_text)
import academic_data
from cl_stream import (_loader, train_step_pcgrad, _prep, trainable)


# ---- memory-lean EWC (CPU-offloaded) --------------------------------------
# The default fisher()/snapshot()/train_step() in cl_stream keep several full
# GPU-resident copies of the trainable params (fisher accumulator + anchor +
# live grads) and materialize the whole EWC penalty on-GPU each step. On the 7B
# qwen2vl over real academic images this OOMs. We keep the anchor and Fisher on
# CPU, cap the Fisher estimate to a few batches, and stream the penalty
# per-parameter (moving one tensor to GPU at a time), which fits in 24GB.
def snapshot_cpu(m):
    return {n: p.detach().float().cpu().clone()
            for n, p in m.named_parameters() if p.requires_grad}


def fisher_cpu(model, loader, max_batches=8):
    _prep(model)
    f = {n: torch.zeros_like(p, device="cpu", dtype=torch.float32)
         for n, p in model.named_parameters() if p.requires_grad}
    nb = 0
    for b in loader:
        model.zero_grad(); out = model(**b); out.loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                f[n] += (p.grad.detach().float() ** 2).cpu()
        nb += 1
        if nb >= max_batches:
            break
    for n in f:
        f[n] /= max(nb, 1)
    model.zero_grad(); model.eval()
    return f


def train_step_ewc_lean(model, loader, epochs, lr, anchor, fish, lam):
    """EWC step with CPU-resident anchor/fisher, streamed to GPU per parameter."""
    _prep(model); model.train()
    opt = torch.optim.AdamW(trainable(model), lr=lr)
    for ep in range(epochs):
        for b in loader:
            opt.zero_grad(); out = model(**b); loss = out.loss
            if anchor is not None and lam:
                reg = 0.0
                for n, p in model.named_parameters():
                    if p.requires_grad and n in anchor:
                        a = anchor[n].to(p.device, p.dtype)
                        d = (p - a) ** 2
                        if fish is not None:
                            d = fish[n].to(p.device, p.dtype) * d
                        reg = reg + d.sum()
                        del a
                loss = loss + lam * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable(model), 1.0); opt.step()
            del loss
    model.eval()
    opt.zero_grad(set_to_none=True); del opt
    import gc; gc.collect()
    if next(model.parameters()).is_cuda: torch.cuda.empty_cache()


def train_step(model, loader, epochs, lr, anchor=None, fish=None, lam=0.0):
    """Dispatch: plain SFT, or the lean EWC path when an anchor is supplied."""
    if anchor is not None and lam:
        return train_step_ewc_lean(model, loader, epochs, lr, anchor, fish, lam)
    _prep(model); model.train()
    opt = torch.optim.AdamW(trainable(model), lr=lr)
    for ep in range(epochs):
        for b in loader:
            opt.zero_grad(); out = model(**b); out.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable(model), 1.0); opt.step()
    model.eval()


snapshot = snapshot_cpu
fisher = fisher_cpu


@torch.no_grad()
def evaluate_soft(model, processor, kind, items, device):
    """Evaluate with VQA soft accuracy against the (possibly multi-)answer field."""
    model.eval()
    if hasattr(model, "config"): model.config.use_cache = True
    if device.startswith("cuda"):
        import gc; gc.collect(); torch.cuda.empty_cache()
    tot = 0.0
    for k, it in enumerate(items):
        prompt = _chat_text(processor, kind, it["question"])
        enc = processor(text=[prompt], images=[it["image"]], return_tensors="pt").to(device)
        gen = model.generate(**enc, max_new_tokens=12, do_sample=False)
        out = processor.tokenizer.decode(gen[0][enc["input_ids"].shape[1]:],
                                         skip_special_tokens=True).strip()
        tot += academic_data.vqa_soft_score(out, it.get("answers", it["answer"]))
        del enc, gen
        if device.startswith("cuda") and (k % 25 == 0):
            torch.cuda.empty_cache()
    if device.startswith("cuda"): torch.cuda.empty_cache()
    return tot / len(items) if items else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl")
    ap.add_argument("--method", required=True,
                    choices=["naive", "placement", "l2sp", "ewc", "replay",
                             "placement_replay", "placement_ewc", "pcgrad"])
    ap.add_argument("--place", default=None, choices=["vision", "projector", "llm", "nonllm"],
                    help="force a locus (locus-generalization mode); default: derived from method")
    ap.add_argument("--stream", default=",".join(academic_data.DEFAULT_STREAM))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--replay-k", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    set_global_seed(a.seed)   # seed torch/numpy/random, not just the scene RNG
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MODELS[a.model]
    STREAM = a.stream.split(",")
    K = len(STREAM)

    # load all tasks up front (fail fast if a dataset is unreachable)
    splits = []
    for sk in STREAM:
        tr, ev = academic_data.load_task(sk, a.n_train, a.n_eval, seed=a.seed)
        splits.append((tr, ev))
        print(f"[acad] loaded {sk}: {len(tr)} train / {len(ev)} eval", flush=True)

    model, processor = load_vlm(cfg, a.device); kind = cfg["kind"]
    discover_markers(model, cfg)
    place = a.place if a.place else ("nonllm" if a.method.startswith("placement") else "llm")
    targets, _ = select_targets(model, cfg, place)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2*a.rank,
                           target_modules=targets, lora_dropout=0.05, bias="none"))
    use_replay = a.method in ("replay", "placement_replay")
    use_ewc = a.method in ("ewc", "placement_ewc")
    lam = a.lam if a.lam is not None else (1e4 if use_ewc else 1.0)
    print(f"[acad|{a.model}|{a.method}|place={place}|seed{a.seed}] stream={STREAM}", flush=True)

    R = [[float("nan")]*K for _ in range(K)]
    anchor = None; fish = None; seen_train = []
    for i, sk in enumerate(STREAM):
        tr, ev = splits[i]
        train_items = tr[:]
        if use_replay and seen_train:
            for prev in seen_train:
                train_items = train_items + prev[:a.replay_k]
        if a.method == "pcgrad":
            ref = _loader(seen_train[-1], processor, kind, a.device) if seen_train else None
            train_step_pcgrad(model, _loader(train_items, processor, kind, a.device),
                              a.epochs, a.lr, ref)
        else:
            train_step(model, _loader(train_items, processor, kind, a.device),
                       a.epochs, a.lr, anchor if use_ewc else None, fish, lam if use_ewc else 0.0)
        seen_train.append(tr)
        if a.device.startswith("cuda"):
            import gc; gc.collect(); torch.cuda.empty_cache()
        if use_ewc:
            anchor = snapshot(model)
            fish = fisher(model, _loader(tr, processor, kind, a.device))
            if a.device.startswith("cuda"):
                import gc; gc.collect(); torch.cuda.empty_cache()
        for j in range(K):
            R[i][j] = round(evaluate_soft(model, processor, kind, splits[j][1], a.device), 4)
        print(f"  after T{i+1}({sk}): " + " ".join(f"{R[i][j]:.2f}" for j in range(K)), flush=True)

    diag = [R[j][j] for j in range(K)]
    avg_acc = round(sum(R[K-1]) / K, 4)
    bwt = round(sum(R[K-1][j] - R[j][j] for j in range(K-1)) / (K-1), 4)
    avg_forget = round(sum(max(R[i][j] for i in range(j, K)) - R[K-1][j]
                           for j in range(K-1)) / (K-1), 4)
    print(f"  >>> avg_acc={avg_acc} BWT={bwt} avg_forget={avg_forget}", flush=True)

    rec = {"model": a.model, "exp": "academic_stream", "method": a.method, "place": place,
           "seed": a.seed, "stream": STREAM, "K": K, "rank": a.rank, "n_train": a.n_train,
           "R": R, "diag": diag, "avg_acc": avg_acc, "bwt": bwt, "avg_forget": avg_forget}
    out = Path(a.out) if a.out else Path("results")/f"stage26_academic_{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
