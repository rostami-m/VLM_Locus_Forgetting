"""3-skill sequence experiment — does the locus lever COMPOUND over a stream?

A pair is the smallest unit of interference; continual learning is a stream. This
trains a sequence of THREE direction-conflict skills (S1,S2,S3), each the same
'right_color' spatial computation but on a DISJOINT set of scenes (different seed
offsets, so they share the COMPUTATION, not the content). All three are learned on
ONE adapter placed on a single module, and we repeat for place in
{vision, projector, llm}. After S3 we re-evaluate S1,S2,S3 and report the average
drop of the earlier skills from their just-trained accuracy.

Prediction (from the pair result + parent LLM project): mid/LLM placement accrues
far more accumulated forgetting than off-locus placement, and the loss concentrates
on the MIDDLE skill S2 (written at the locus AND later overwritten by S3).

Reuses load_vlm / apply_lora / train / evaluate / score from vlm_locus, so the
model/targeting/OOM handling stays identical.
Usage:
  python3 seq_vlm.py --model qwen2vl --place llm --seed 42 --out results/seq.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import vis_skills
from vlm_locus import set_global_seed, MODELS, load_vlm, apply_lora, train, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--place", default="llm",
                    choices=["vision", "projector", "llm", "nonllm"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skill", default="right_color",
                    help="the shared computation each stream skill performs")
    ap.add_argument("--shared-content", action="store_true",
                    help="N4: all 3 skills on the SAME scenes (stacked conflict) instead of disjoint")
    ap.add_argument("--stream-skills", default=None,
                    help="comma list of 3 skills for a CONFLICTING stream, e.g. left_color,right_color,left_shape")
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
    # Two stream modes:
    #  (default) DISJOINT content, SAME computation: distinct seed bases per skill.
    #  (N4) shared-content and/or CONFLICTING skills: same scenes so conflicts stack
    #       on the same content -> the forgetting-prone regime that can compound.
    if args.stream_skills:
        stream = [s.strip() for s in args.stream_skills.split(",")]
        assert len(stream) == 3, "--stream-skills needs exactly 3 comma-separated skills"
    else:
        stream = [args.skill, args.skill, args.skill]
    if args.shared_content:
        seed_bases = [args.seed, args.seed, args.seed]   # SAME scenes across skills
    else:
        seed_bases = [args.seed, args.seed + 20_000, args.seed + 40_000]
    splits = []
    for sk, sb in zip(stream, seed_bases):
        tr, ev = vis_skills.train_eval_split(sk, args.n_train, args.n_eval,
                                             base_seed=sb, n_obj=args.n_obj)
        splits.append((tr, ev))

    print(f"[seq|{args.model}|place={args.place}|seed{args.seed}] dev={args.device}",
          flush=True)
    model, processor = load_vlm(cfg, args.device)
    model, n_targets, _ = apply_lora(model, cfg, args.place, rank=args.rank)
    kind = cfg["kind"]

    just_trained = []   # accuracy of each skill right after it was trained
    for i, (tr, ev) in enumerate(splits):
        train(model, processor, kind, tr, args.device, epochs=args.epochs, lr=args.lr)
        acc = evaluate(model, processor, kind, ev, args.device)
        just_trained.append(acc)
        print(f"  S{i+1} just-trained acc = {acc:.3f}", flush=True)

    # after the whole stream, re-evaluate every skill
    final = [evaluate(model, processor, kind, ev, args.device) for _, ev in splits]
    for i, (jt, fn) in enumerate(zip(just_trained, final)):
        print(f"  S{i+1}: just={jt:.3f} final={fn:.3f} drop={jt-fn:+.3f}", flush=True)

    # forgetting of EARLIER skills (S1,S2) from their just-trained accuracy
    drops = [just_trained[i] - final[i] for i in range(2)]   # S1, S2
    avg_forgetting = round(sum(drops) / len(drops), 4)
    print(f"  >>> AVG stream forgetting (S1,S2) @ {args.place} = {avg_forgetting:+.3f} "
          f"| S2 final={final[1]:.3f}", flush=True)

    rec = {"model": args.model, "exp": "sequence", "place": args.place,
           "seed": args.seed, "skill": args.skill, "n_skills": 3,
           "stream": stream, "shared_content": args.shared_content,
           "rank": args.rank, "epochs": args.epochs, "lr": args.lr,
           "just_trained": [round(a, 4) for a in just_trained],
           "final": [round(a, 4) for a in final],
           "s2_final": round(final[1], 4),
           "avg_forgetting": avg_forgetting}
    out = Path(args.out) if args.out else Path("results") / f"seq_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
