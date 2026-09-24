"""Aggregate Stage 1 results into the conflict x module locus table, with
bootstrap 95% CIs (mirrors the LLM project's analyze_commit.py rigor).

Reads results/stage1_*.jsonl (+ optionally the pilot files for DIR/RDT seeds
42-44) and prints, per model and conflict type, forgetting by placement with
acquired and base accuracy, flagging the argmax-forgetting module (the locus).
The headline check: does the locus MOVE to vision for PERC vs the LLM for DIR/RDT?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

try:
    import random as _r
    def boot_ci(vals, iters=2000, seed=0):
        if len(vals) < 2:
            return (float("nan"), float("nan"))
        rng = _r.Random(seed)
        means = []
        n = len(vals)
        for _ in range(iters):
            s = [vals[rng.randrange(n)] for _ in range(n)]
            means.append(sum(s) / n)
        means.sort()
        return (means[int(0.025 * iters)], means[int(0.975 * iters)])
except Exception:
    def boot_ci(vals, **k): return (float("nan"), float("nan"))


def load(paths):
    rows = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        is_1b = p.name.startswith("stage1b_")
        for line in p.read_text().splitlines():
            line = line.strip()
            if line.startswith("{"):
                r = json.loads(line)
                if is_1b:
                    r["_stage1b"] = True
                rows.append(r)
    return rows


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    paths = (list(base.glob("stage1_*.jsonl")) + list(base.glob("pilot_*.jsonl"))
             + list(base.glob("stage1b_*.jsonl")))
    rows = load(paths)
    if not rows:
        print("no results yet")
        return
    print(f"loaded {len(rows)} rows from {len(paths)} files\n")

    # Stage 1b re-runs PERC with the acquisition-fixed design. Where 1b PERC rows
    # exist for a model, they SUPERSEDE the old confounded PERC rows entirely.
    fixed_perc_models = {r["model"] for r in rows
                         if r["pair"] == "PERC" and r.get("_stage1b")}
    by = defaultdict(list)
    for r in rows:
        if (r["pair"] == "PERC" and r["model"] in fixed_perc_models
                and not r.get("_stage1b")):
            continue  # drop superseded confounded PERC rows
        by[(r["model"], r["pair"], r["arm"], r["place"])].append(r)

    for model in sorted({r["model"] for r in rows}):
        print(f"\n================ {model} ================")
        for pair in ["DIR", "RDT", "PERC"]:
            arms = [a for a in ("conflict", "compatible")
                    if any(k[:3] == (model, pair, a) for k in by)]
            if not arms:
                continue
            print(f"\n  --- {pair} ---")
            locus_means = {}
            for arm in arms:
                for place in ("vision", "projector", "llm"):
                    rs = by.get((model, pair, arm, place), [])
                    if not rs:
                        continue
                    f = [x["forgetting"] for x in rs]
                    lo, hi = boot_ci(f)
                    acq = mean(x["acquired"] for x in rs)
                    bs = mean(x["acc_before"] for x in rs)
                    if arm == "conflict":
                        locus_means[place] = mean(f)
                    print(f"    {arm:11} {place:10} F={mean(f):+.3f} "
                          f"[{lo:+.2f},{hi:+.2f}] acq={acq:.2f} base={bs:.2f} n={len(rs)}")
            if locus_means:
                locus = max(locus_means, key=locus_means.get)
                print(f"    >>> LOCUS (argmax forgetting): {locus.upper()} "
                      f"({locus_means[locus]:+.3f})")
    print("\n[expectation] DIR/RDT locus = LLM; PERC locus should MOVE toward VISION.")


if __name__ == "__main__":
    main()
