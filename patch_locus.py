"""B2 — activation-patching localization (a second, independent causal method).

The placement/freeze/route instruments localize forgetting by WHERE learning writes.
Activation patching localizes it by WHERE the prior skill's computation was rewritten,
using the standard interpretability move (ROME-style restore patching; shown to transfer
to VLMs, Neo et al. 2024): cache the CLEAN (post-\skillA) per-layer hidden states on
\skillA's eval inputs, corrupt the model by training \skillB on the same adapter (which
forgets \skillA), then RESTORE one LLM layer's output to its clean value during the
corrupted forward and measure how much \skillA accuracy comes back. A layer whose restore
recovers \skillA is a layer where \skillB overwrote it.

Prediction (independent of the LoRA-band result): DIR recovers at earlier layers, RDT at
later layers (the depth dissociation), and MLP-output patches recover more than attention.

Usage:
  python3 patch_locus.py --model qwen2vl --pair RDT --seed 42 --device cuda \
      --out results/stage29_patch_qwen2vl.jsonl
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
                       VLMSkillDataset, collate_train, evaluate, _chat_text)
from intra_llm import llm_layer_indices


def _loader(items, processor, kind, device):
    return DataLoader(VLMSkillDataset(items, processor, kind), batch_size=1, shuffle=True,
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


def layer_module(model, cfg, li, sub="block"):
    """Return the module whose OUTPUT we cache/patch for decoder layer li.
    sub='block' patches the whole layer output; 'mlp'/'attn' patch the sub-block."""
    named = dict(model.named_modules())
    llm = cfg["llm_marker"]
    cands = [nm for nm in named if llm in nm and re.search(rf"layers\.{li}$", nm)]
    if not cands: return None
    base = cands[0]
    if sub == "block":
        return base, named[base]
    # find the attn / mlp submodule under this layer
    key = "mlp" if sub == "mlp" else ("self_attn" if any("self_attn" in n for n in named) else "attn")
    sub_cands = [nm for nm in named if nm.startswith(base + ".") and nm.endswith(key)]
    return (sub_cands[0], named[sub_cands[0]]) if sub_cands else (base, named[base])


@torch.no_grad()
def cache_outputs(model, processor, kind, items, device, mods):
    """Run clean model on items, cache each module's full output tensor per item."""
    model.eval()
    if hasattr(model, "config"): model.config.use_cache = False
    cache = {name: [] for name in mods}
    buf = {}
    def mk(name):
        def h(m, i, o):
            buf[name] = (o[0] if isinstance(o, tuple) else o).detach()
        return h
    hooks = [mod.register_forward_hook(mk(name)) for name, mod in mods.items()]
    for it in items:
        enc = processor(text=[_chat_text(processor, kind, it["question"])],
                        images=[it["image"]], return_tensors="pt").to(device)
        buf.clear(); model(**enc)
        for name in mods: cache[name].append(buf[name].clone() if name in buf else None)
    for h in hooks: h.remove()
    return cache


@torch.no_grad()
def eval_with_patch(model, processor, kind, items, device, patch_name=None, patch_mod=None, cached=None):
    """Score skill-A accuracy; if patch_mod given, overwrite that module's output with the
    cached clean tensor for each item (restore patch). patch_name keys into `cached`."""
    model.eval()
    if hasattr(model, "config"): model.config.use_cache = True
    from vlm_locus import score
    idx = {"i": 0}
    handle = None
    if patch_mod is not None:
        mod = patch_mod
        def h(m, inp, out):
            c = cached[patch_name][idx["i"]]
            if c is None: return out
            if isinstance(out, tuple):
                # only patch positions that exist in the (possibly longer, during-gen) tensor
                t = out[0]
                if c.shape[1] <= t.shape[1]:
                    t = t.clone(); t[:, :c.shape[1], :] = c.to(t.dtype)
                    return (t,) + tuple(out[1:])
                return out
            if c.shape[1] <= out.shape[1]:
                o = out.clone(); o[:, :c.shape[1], :] = c.to(out.dtype); return o
            return out
        handle = mod.register_forward_hook(h)
    correct = 0
    for it in items:
        enc = processor(text=[_chat_text(processor, kind, it["question"])],
                        images=[it["image"]], return_tensors="pt").to(device)
        gen = model.generate(**enc, max_new_tokens=8, do_sample=False)
        idx["i"] += 1
        outs = processor.tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        correct += int(score(outs, it["answer"]))
    if handle: handle.remove()
    return correct / len(items) if items else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl"); ap.add_argument("--pair", default="RDT", choices=["DIR", "RDT"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=48); ap.add_argument("--n-eval", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--device", default="auto")
    ap.add_argument("--sub", default="block", choices=["block", "mlp", "attn"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    set_global_seed(a.seed)   # seed torch/numpy/random, not just the scene RNG
    if a.device == "auto": a.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MODELS[a.model]
    A, B = vis_skills.PAIR_BY_KEY[a.pair]
    Atr, Aev = vis_skills.train_eval_split(A, a.n_train, a.n_eval, base_seed=a.seed, n_obj=4)
    Btr, _ = vis_skills.train_eval_split(B, a.n_train, a.n_eval, base_seed=a.seed, n_obj=4)
    model, processor = load_vlm(cfg, a.device); kind = cfg["kind"]
    discover_markers(model, cfg)
    tv, _ = select_targets(model, cfg, "vision"); tp, _ = select_targets(model, cfg, "projector")
    tl, _ = select_targets(model, cfg, "llm")
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank,
                           target_modules=tv + tp + tl, lora_dropout=0.05, bias="none"))
    # pick ~6 evenly spaced decoder layers to probe
    idxs = llm_layer_indices(model, cfg); n = len(idxs)
    picks = [idxs[int(k * (n - 1) / 5)] for k in range(6)]
    mods = {}
    for li in picks:
        lm = layer_module(model, cfg, li, a.sub)
        if lm: mods[f"L{li}"] = lm[1]   # store the module; key is the L{li} name

    # --- train A (clean), cache clean layer outputs on A's eval, record clean acc ---
    train(model, _loader(Atr, processor, kind, a.device), a.epochs, a.lr)
    accA_clean = evaluate(model, processor, kind, Aev, a.device)
    cached = cache_outputs(model, processor, kind, Aev, a.device, mods)
    # --- corrupt: train B on same adapter -> A forgotten ---
    train(model, _loader(Btr, processor, kind, a.device), a.epochs, a.lr)
    accA_corrupt = evaluate(model, processor, kind, Aev, a.device)
    # --- restore-patch each layer, measure A recovery ---
    recov = {}
    for name in mods:
        acc = eval_with_patch(model, processor, kind, Aev, a.device,
                              patch_name=name, patch_mod=mods[name], cached=cached)
        recov[name] = round(acc, 4)
    denom = max(accA_clean - accA_corrupt, 1e-6)
    frac = {k: round((v - accA_corrupt) / denom, 4) for k, v in recov.items()}
    print(f"[patch|{a.model}|{a.pair}|{a.sub}|s{a.seed}] clean={accA_clean:.2f} corrupt={accA_corrupt:.2f}", flush=True)
    print(f"  recovered acc per layer: {recov}", flush=True)
    print(f"  recovery fraction: {frac}", flush=True)
    rec = {"model": a.model, "exp": "patch", "pair": a.pair, "sub": a.sub, "seed": a.seed,
           "layers": picks, "acc_clean": round(accA_clean, 4), "acc_corrupt": round(accA_corrupt, 4),
           "recov_acc": recov, "recov_frac": frac}
    out = Path(a.out) if a.out else Path("results") / f"stage29_patch_{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f: f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
