"""Stage 2 analysis: does the LLM still forget when CAPPED to the vision budget?

Compares, per model and conflict (DIR/RDT):
  - LLM @ vision-budget (stage2_capmatch_*)  <- capacity-matched
  - LLM @ full budget    (stage1 G2 / pilot) <- original
  - vision @ its budget  (stage1 G2 / pilot) <- reference floor
If LLM@vision-budget forgetting stays well above vision@budget, locus != capacity.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def load(globs, base):
    rows = []
    for g in globs:
        for p in base.glob(g):
            tag = "capmatch" if "capmatch" in p.name else "full"
            for line in p.read_text().splitlines():
                line = line.strip()
                if line.startswith("{"):
                    r = json.loads(line); r["_src"] = tag; rows.append(r)
    return rows


def agg(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["model"], r["pair"], r["arm"], r["place"], r["_src"],
           r.get("budget") is not None)].append(r)
    return g


def fmt(rs, key="forgetting"):
    v = [r[key] for r in rs]
    return f"{mean(v):+.3f}±{pstdev(v):.3f} (acq {mean(r['acquired'] for r in rs):.2f}, n={len(v)})"


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    rows = load(["stage2_capmatch_*.jsonl", "stage1_G2_*.jsonl", "pilot_*.jsonl"], base)
    g = agg(rows)
    print(f"loaded {len(rows)} rows\n")
    for model in sorted({r["model"] for r in rows}):
        print(f"================ {model} ================")
        for pair in ("DIR", "RDT"):
            print(f"\n  --- {pair} (conflict) ---")
            capped = [r for r in rows if r["model"] == model and r["pair"] == pair
                      and r["arm"] == "conflict" and r["place"] == "llm"
                      and r.get("budget") is not None]
            full = [r for r in rows if r["model"] == model and r["pair"] == pair
                    and r["arm"] == "conflict" and r["place"] == "llm"
                    and r.get("budget") is None]
            vis = [r for r in rows if r["model"] == model and r["pair"] == pair
                   and r["arm"] == "conflict" and r["place"] == "vision"]
            if full:
                p = full[0].get("trainable_params")
                print(f"    LLM  full-budget   {fmt(full)}  [{p:,} params]" if p else f"    LLM full {fmt(full)}")
            if capped:
                p = capped[0].get("trainable_params")
                print(f"    LLM  vision-budget {fmt(capped)}  [{p:,} params]  <- capacity-matched")
            if vis:
                p = vis[0].get("trainable_params")
                print(f"    vision (ref)       {fmt(vis)}  [{p:,} params]")
            if capped and vis:
                verdict = ("LOCUS (capped-LLM still >> vision)"
                           if mean(r["forgetting"] for r in capped) - mean(r["forgetting"] for r in vis) > 0.1
                           else "capacity-sensitive (gap shrinks)")
                print(f"    >>> {verdict}")
    print("\n[want] LLM @ vision-budget still forgets >> vision  =>  locus, not capacity.")


if __name__ == "__main__":
    main()
