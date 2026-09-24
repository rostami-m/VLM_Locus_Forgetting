"""E8 — layer-wise linear probing of where skill A's answer is decodable
(adapter-independent depth readout, non-generative).

Complements the logit lens with a trained readout instead of the model's own
unembedding. At each LLM decoder layer we extract the last-position hidden state
for skill A's eval items and fit a cheap multinomial logistic-regression probe
(closed label vocab) to predict A's correct answer, BEFORE and AFTER skill B is
learned on a single full LLM adapter. The depth where probe accuracy drops the
most between the two states is where A's answer information was overwritten.

Because the probe is retrained per layer on frozen features (no VLM gradients),
this localizes depth WITHOUT placing an adapter on any band -- an independent
confirmation of the DIR-early / RDT-late dissociation.

Usage:
  python3 probe_depth.py --model qwen2vl --pair RDT --seed 42 --device cuda \
      --out results/stage31_probe_qwen2vl.jsonl
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    raise SystemExit("peft required")

import vis_skills
from vlm_locus import (set_global_seed, MODELS, load_vlm, select_targets, discover_markers,
                       train, evaluate, _chat_text)


@torch.no_grad()
def layer_features(model, processor, kind, items, device):
    """Return X[layer] = (n_items, d) last-position hidden states per layer, and
    the label list (answer strings)."""
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    feats = None
    labels = []
    for it in items:
        enc = processor(text=[_chat_text(processor, kind, it["question"])],
                        images=[it["image"]], return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states
        if feats is None:
            feats = [[] for _ in hs]
        for li, h in enumerate(hs):
            feats[li].append(h[:, -1, :].float().cpu().numpy()[0])
        labels.append(it["answer"].strip().lower())
    return [np.stack(f) for f in feats], labels


def _probe_acc(X, y, seed):
    """5-fold-ish cheap probe: fit logistic regression on half, eval on the other
    half (deterministic split by seed). Returns held-out accuracy."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.RandomState(seed)
    n = len(y)
    idx = rng.permutation(n)
    cut = n // 2
    tr, te = idx[:cut], idx[cut:]
    ys = np.array(y)
    if len(set(ys[tr])) < 2 or len(te) == 0:
        return float("nan")
    # standardize (probe is scale-sensitive); fit on train stats
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    clf = LogisticRegression(max_iter=200, C=1.0, multi_class="auto")
    clf.fit((X[tr] - mu) / sd, ys[tr])
    return float((clf.predict((X[te] - mu) / sd) == ys[te]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--pair", default="RDT", choices=["DIR", "RDT"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-eval", type=int, default=64)  # more eval items -> stabler probe
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    set_global_seed(a.seed)   # seed torch/numpy/random, not just the scene RNG
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MODELS[a.model]
    base_skill, conf_skill = vis_skills.PAIR_BY_KEY[a.pair]
    base_tr, base_ev = vis_skills.train_eval_split(base_skill, a.n_train, a.n_eval,
                                                   base_seed=a.seed, n_obj=4)
    conf_tr, _ = vis_skills.train_eval_split(conf_skill, a.n_train, a.n_eval,
                                             base_seed=a.seed, n_obj=4)
    model, processor = load_vlm(cfg, a.device)
    kind = cfg["kind"]
    discover_markers(model, cfg)
    tl, _ = select_targets(model, cfg, "llm")
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank,
                           target_modules=tl, lora_dropout=0.05, bias="none"))
    print(f"[probe|{a.model}|{a.pair}|s{a.seed}]", flush=True)

    train(model, processor, kind, base_tr, a.device, epochs=a.epochs, lr=a.lr)
    accA = evaluate(model, processor, kind, base_ev, a.device)
    Xclean, ylab = layer_features(model, processor, kind, base_ev, a.device)
    probe_clean = [round(_probe_acc(X, ylab, a.seed), 4) for X in Xclean]

    train(model, processor, kind, conf_tr, a.device, epochs=a.epochs, lr=a.lr)
    accA_after = evaluate(model, processor, kind, base_ev, a.device)
    Xcorr, _ = layer_features(model, processor, kind, base_ev, a.device)
    probe_corr = [round(_probe_acc(X, ylab, a.seed), 4) for X in Xcorr]

    drop = [round((c - k), 5) if not (np.isnan(c) or np.isnan(k)) else 0.0
            for c, k in zip(probe_clean, probe_corr)]
    L = len(drop) - 1
    collapse_layer = int(max(range(len(drop)), key=lambda i: drop[i]))
    print(f"  accA {accA:.2f}->{accA_after:.2f} | probe collapse@layer "
          f"{collapse_layer}/{L} (depth {collapse_layer / max(L,1):.2f}) "
          f"drop={drop[collapse_layer]:.3f}", flush=True)
    rec = {"model": a.model, "exp": "probe", "pair": a.pair, "seed": a.seed,
           "n_layers": len(probe_clean), "n_classes": len(set(ylab)),
           "acc_before": round(accA, 4), "acc_after": round(accA_after, 4),
           "probe_clean": probe_clean, "probe_corrupt": probe_corr, "drop": drop,
           "collapse_layer": collapse_layer,
           "collapse_depth_frac": round(collapse_layer / max(L, 1), 4)}
    out = Path(a.out) if a.out else Path("results") / f"stage31_probe_{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
