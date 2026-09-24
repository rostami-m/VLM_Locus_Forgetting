"""Aggregate pilot results: mean forgetting +/- std across seeds, by placement
arm and conflict/compatible arm. Mirrors analyze_commit.py from the LLM project.

Reads results/*.jsonl and prints the viability verdict:
  (1) does the conflict arm forget while the compatible control does not?
  (2) does forgetting differ by module placement (cross-modal locus)?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def load(paths):
    rows = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def agg(rows, keys, val="forgetting"):
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in keys)].append(r[val])
    return buckets


def fmt(vals):
    return f"{mean(vals):+.3f} ± {pstdev(vals):.3f}  (n={len(vals)})"


def main():
    paths = sys.argv[1:] or list(Path("results").glob("*.jsonl"))
    if not paths:
        print("no results files")
        return
    rows = load(paths)
    print(f"loaded {len(rows)} runs from {len(paths)} file(s)\n")

    for model in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == model]
        print(f"================ {model} ================")
        # Q1: conflict vs compatible (locus held at llm by default; show all places)
        print("\n[Q1] Conflict vs Compatible (forgetting; want conflict>0, compatible~0)")
        b = agg(mr, ["arm", "place", "pair"])
        for (arm, place, pair) in sorted(b):
            print(f"  {pair:4} {arm:11} place={place:9} forgetting={fmt(b[(arm,place,pair)])}")
        # acquired check
        print("\n[acquired] (skill-B accuracy; forgetting only meaningful if high)")
        ba = agg(mr, ["arm", "place", "pair"], val="acquired")
        for (arm, place, pair) in sorted(ba):
            print(f"  {pair:4} {arm:11} place={place:9} acquired={fmt(ba[(arm,place,pair)])}")
        # Q2: cross-modal locus, conflict arm only
        print("\n[Q2] Cross-modal locus (conflict arm: which module forgets most?)")
        bl = agg([r for r in mr if r["arm"] == "conflict"], ["pair", "place"])
        for (pair, place) in sorted(bl):
            print(f"  {pair:4} place={place:9} forgetting={fmt(bl[(pair,place)])}")
        print()


if __name__ == "__main__":
    main()
