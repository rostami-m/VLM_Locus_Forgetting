"""N3 — cross-modal dependency probes (mean-ablation). NO TRAINING.

The parent project's cleanest single experiment: show that two conflicting skills
share the same dependency profile (overlap held ~constant) yet forget differently
=> forgetting is driven by CONFLICT, not overlap. Here we lift it to the module
level in a VLM.

Method: mean-ablation. For a target module (vision-out, projector-out, or an LLM
layer band), we register a forward hook that REPLACES that module's output with its
batch-mean (computed over the eval set) — removing input-specific information while
preserving activation scale. The accuracy drop = how much the skill DEPENDS on that
module. We do this for a FEW-SHOT-adapted model (train the skill first so it's
performant), then profile it. Comparing the profiles of the two skills in a conflict
pair shows whether they recruit the same computation.

We run this per skill (not per pair-training), so a 'skill' here is a base skill
trained alone, then probed. The analysis compares profiles across the pair.

Usage:
  python3 dep_probe.py --model qwen2vl --skill left_color --seed 42 \
      --device cuda --out results/stage9_depprobe_qwen2vl.jsonl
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
                       select_targets, LINEAR_LEAVES)
from intra_llm import llm_layer_indices


def find_module(model, name):
    return dict(model.named_modules())[name]


class MeanAblator:
    """Forward hook that replaces a module's output with a running batch mean."""
    def __init__(self):
        self.enabled = False
        self.mean = None

    def hook(self, module, inp, out):
        if not self.enabled:
            return out
        t = out[0] if isinstance(out, tuple) else out
        if self.mean is None:
            return out
        rep = self.mean.to(t.dtype).to(t.device)
        # broadcast mean over batch/seq
        newt = rep.expand_as(t).clone()
        if isinstance(out, tuple):
            return (newt,) + tuple(out[1:])
        return newt


def collect_mean(model, module, loader, device):
    """Compute the mean output of `module` over the eval set (hook in record mode)."""
    acc = {"sum": None, "n": 0}
    def rec(m, i, o):
        t = o[0] if isinstance(o, tuple) else o
        v = t.detach().float().mean(dim=(0, 1))  # mean over batch,seq -> [hidden]
        acc["sum"] = v if acc["sum"] is None else acc["sum"] + v
        acc["n"] += 1
    h = module.register_forward_hook(rec)
    model.eval()
    with torch.no_grad():
        for b in loader:
            model(**{k: v for k, v in b.items() if k != "labels"})
    h.remove()
    return acc["sum"] / max(acc["n"], 1)


def probe_targets(model, cfg):
    """Return {probe_name: module_name} for vision-out, projector-out, LLM bands."""
    names = {}
    # projector output: the last Linear under the projector marker
    proj = [n for n, m in model.named_modules()
            if cfg["projector_marker"] in n and isinstance(m, torch.nn.Linear)]
    if proj:
        names["projector"] = proj[-1]
    # vision output: last Linear in the vision tower (not projector)
    vis = [n for n, m in model.named_modules()
           if cfg["vision_marker"] in n and cfg["projector_marker"] not in n
           and isinstance(m, torch.nn.Linear)]
    if vis:
        names["vision"] = vis[-1]
    # LLM bands: the last layer's output in early/mid/late thirds
    idxs = llm_layer_indices(model, cfg)
    if idxs:
        n = len(idxs)
        for band, li in (("llm_early", idxs[n // 6]),
                         ("llm_mid", idxs[n // 2]),
                         ("llm_late", idxs[-1 - n // 6])):
            # the decoder layer module itself (output = hidden states)
            cand = [nm for nm, m in model.named_modules()
                    if cfg["llm_marker"] in nm and re.search(rf"layers\.{li}$", nm)]
            if cand:
                names[band] = cand[0]
    return names


def _loader(items, processor, kind, device):
    return DataLoader(VLMSkillDataset(items, processor, kind), batch_size=1,
                      shuffle=False,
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
        for b in loader:
            opt.zero_grad(); out = model(**b); out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
    model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--skill", required=True,
                    help="skill to train+probe (e.g. left_color, right_color, left_shape)")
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
    tr, ev = vis_skills.train_eval_split(args.skill, args.n_train, args.n_eval,
                                         base_seed=args.seed, n_obj=args.n_obj)
    model, processor = load_vlm(cfg, args.device)
    kind = cfg["kind"]
    # light full-LLM adaptation so the skill is performant, then probe.
    targets, _ = select_targets(model, cfg, "llm")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank,
                                             target_modules=targets, lora_dropout=0.05, bias="none"))
    train_plain(model, _loader(tr, processor, kind, args.device), args.epochs, args.lr)
    base_acc = evaluate(model, processor, kind, ev, args.device)
    print(f"[dep|{args.model}|{args.skill}|seed{args.seed}] base acc={base_acc:.3f}", flush=True)

    probes = probe_targets(model, cfg)
    profile = {}
    for pname, mname in probes.items():
        module = find_module(model, mname)
        mean_out = collect_mean(model, module, _loader(ev, processor, kind, args.device), args.device)
        ablator = MeanAblator(); ablator.mean = mean_out; ablator.enabled = True
        h = module.register_forward_hook(ablator.hook)
        ablated_acc = evaluate(model, processor, kind, ev, args.device)
        h.remove()
        drop = round(base_acc - ablated_acc, 4)
        profile[pname] = drop
        print(f"    ablate {pname:10} ({mname.split(cfg['llm_marker'])[-1][:24]}): "
              f"acc={ablated_acc:.3f} drop={drop:+.3f}", flush=True)

    rec = {"model": args.model, "exp": "depprobe", "skill": args.skill,
           "seed": args.seed, "base_acc": round(base_acc, 4), "profile": profile}
    out = Path(args.out) if args.out else Path("results") / f"stage9_depprobe_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
