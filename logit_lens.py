r"""E7 — logit-lens depth trajectory of forgetting (adapter-independent).

The intra-LLM depth dissociation (\S mechanism) is currently read out ONLY by
placing an adapter on a layer band. This gives an INDEPENDENT readout of the same
depth, with no per-band adapter: we train ONE full LLM adapter on skill A, cache
the per-layer probability of skill A's correct answer token at the read-out
position via the logit lens (final-norm + unembedding applied to each decoder
layer's residual), then continue-train skill B on the SAME adapter and recompute
the trajectory. The depth at which p(correct-A) collapses between the two states
is where B overwrote A -- with no adapter placed on that layer.

Prediction (matching the placement result): the collapse depth tracks conflict
type -- earlier for DIR, later for RDT -- reproducing Table (intra-LLM) without
the band-placement instrument.

Usage:
  python3 logit_lens.py --model qwen2vl --pair RDT --seed 42 --device cuda \
      --out results/stage30_logitlens_qwen2vl.jsonl
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import torch

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    raise SystemExit("peft required")

import vis_skills
from vlm_locus import (set_global_seed, MODELS, load_vlm, select_targets, discover_markers,
                       train, evaluate, _chat_text, score, LINEAR_LEAVES)


def _first_answer_token_id(processor, answer):
    """Token id the model must emit first for `answer`, skipping meta tokens.

    Previously this returned `encode(" " + answer)[0]`, which for SentencePiece
    tokenizers (LLaMA, hence LLaVA) is the bare word-separator token '\u2581'
    (id ~29871), not the answer word-piece. The lens then tracked the probability of
    a whitespace marker, which is ~0 at every layer, so every LLaVA trajectory was
    flat noise. We now take the first token that carries actual characters.
    """
    tok = processor.tokenizer
    ans = answer.strip()

    def informative(ids):
        for i in ids:
            piece = tok.convert_ids_to_tokens(i)
            if piece is None:
                continue
            # strip SentencePiece / BPE word-boundary markers
            core = piece.replace("\u2581", "").replace("\u0120", "").replace("##", "").strip()
            if core:
                return i
        return None

    for cand in (" " + ans, ans):
        ids = tok.encode(cand, add_special_tokens=False)
        i = informative(ids)
        if i is not None:
            return i
    return None


def _find_final_norm(model, cfg):
    """Locate the LLM's final RMS/LayerNorm (applied before unembedding), i.e. a
    norm module under the LLM marker that is NOT inside a decoder layer."""
    llm = cfg["llm_marker"]
    best = None
    for name, mod in model.named_modules():
        if llm.split(".")[-1] not in name and llm not in name:
            continue
        if "layers." in name:
            continue
        if name.rsplit(".", 1)[-1] == "norm" or name.endswith("final_layernorm"):
            best = mod
    return best  # may be None -> identity lens


@torch.no_grad()
def lens_trajectory(model, processor, kind, items, device, final_norm, lm_head, ans_ids):
    """For each item, forward the prompt, then for every LLM hidden-state layer
    apply the lens and record p(correct-A first token) at the last position.
    Returns list over layers of mean probability across items (acquisition-gated
    to items the model currently answers, plus overall)."""
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    n_layers = None
    sums = None
    count = 0
    for it, aid in zip(items, ans_ids):
        if aid is None:
            continue
        enc = processor(text=[_chat_text(processor, kind, it["question"])],
                        images=[it["image"]], return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states  # tuple: (embed, layer1, ..., layerN)
        if n_layers is None:
            n_layers = len(hs)
            sums = [0.0] * n_layers
        for li, h in enumerate(hs):
            v = h[:, -1, :]                       # last position
            if final_norm is not None:
                v = final_norm(v)
            logits = lm_head(v.to(lm_head.weight.dtype))
            p = torch.softmax(logits.float(), dim=-1)[0, aid].item()
            sums[li] += p
        count += 1
    if not count:
        return None, 0
    return [s / count for s in sums], count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--pair", default="RDT", choices=["DIR", "RDT"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-eval", type=int, default=48)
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
    tl, marker = select_targets(model, cfg, "llm")
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank,
                           target_modules=tl, lora_dropout=0.05, bias="none"))
    final_norm = _find_final_norm(model, cfg)
    lm_head = model.get_output_embeddings()
    print(f"[lens|{a.model}|{a.pair}|s{a.seed}] final_norm={'yes' if final_norm else 'IDENTITY'} "
          f"lm_head={type(lm_head).__name__}", flush=True)

    ans_ids = [_first_answer_token_id(processor, it["answer"]) for it in base_ev]

    # --- train A, cache clean lens trajectory + acc ---
    train(model, processor, kind, base_tr, a.device, epochs=a.epochs, lr=a.lr)
    accA = evaluate(model, processor, kind, base_ev, a.device)
    traj_clean, n = lens_trajectory(model, processor, kind, base_ev, a.device,
                                    final_norm, lm_head, ans_ids)
    # --- corrupt: continue-train B on same adapter, recompute trajectory + acc ---
    train(model, processor, kind, conf_tr, a.device, epochs=a.epochs, lr=a.lr)
    accA_after = evaluate(model, processor, kind, base_ev, a.device)
    traj_corrupt, _ = lens_trajectory(model, processor, kind, base_ev, a.device,
                                      final_norm, lm_head, ans_ids)
    # per-layer drop in p(correct-A); the collapse depth is argmax of the drop
    drop = [round(c - k, 5) for c, k in zip(traj_clean, traj_corrupt)]
    # report as fraction of depth (0=embed, 1=final) so families are comparable
    L = len(drop) - 1
    collapse_layer = max(range(len(drop)), key=lambda i: drop[i])
    print(f"  accA {accA:.2f}->{accA_after:.2f} | collapse@layer {collapse_layer}/{L} "
          f"(depth {collapse_layer / max(L,1):.2f}) drop={drop[collapse_layer]:.3f}", flush=True)
    rec = {"model": a.model, "exp": "logitlens", "pair": a.pair, "seed": a.seed,
           "n_items": n, "n_layers": len(traj_clean),
           "acc_before": round(accA, 4), "acc_after": round(accA_after, 4),
           "traj_clean": [round(x, 5) for x in traj_clean],
           "traj_corrupt": [round(x, 5) for x in traj_corrupt],
           "drop": drop, "collapse_layer": collapse_layer,
           "collapse_depth_frac": round(collapse_layer / max(L, 1), 4)}
    out = Path(a.out) if a.out else Path("results") / f"stage30_logitlens_{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
