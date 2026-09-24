"""Analyze the v2 expansion results into paper-ready numbers.
Reads results/*.jsonl for the new blocks, computes acquisition-gated means and
95% bootstrap CIs, and prints per-model summaries for each table/figure.
"""
import json, glob, os
from collections import defaultdict

def load(pat):
    rows = []
    for f in glob.glob("results/" + pat):
        for l in open(f):
            l = l.strip()
            if l.startswith("{"):
                try: rows.append(json.loads(l))
                except: pass
    return rows

def boot_ci(xs, n=2000, seed=0):
    import random
    if not xs: return (float("nan"),)*3
    r = random.Random(seed); m = sum(xs)/len(xs)
    means = []
    for _ in range(n):
        s = [xs[r.randrange(len(xs))] for _ in xs]
        means.append(sum(s)/len(s))
    means.sort()
    return m, means[int(0.025*n)], means[int(0.975*n)]

GATE = 0.5
MODELS = ["qwen2vl","llava","qwen25vl7b","llavanext7b","smolvlm","idefics2"]
PRETTY = {"qwen2vl":"Qwen2-VL-2B","llava":"LLaVA-1.5-7B","qwen25vl7b":"Qwen2.5-VL-7B",
          "llavanext7b":"LLaVA-Next-7B","smolvlm":"SmolVLM-2B","idefics2":"Idefics2-8B"}

def hdr(t): print("\n" + "="*74 + f"\n{t}\n" + "="*74)

# ---------- E1: mitigation stream (Table 2, now multi-model) ----------
hdr("E1  MITIGATION STREAM  (avg_forget / BWT / avg_acc), 4-skill shared-content")
rows = load("stage13_clstream_*.jsonl")
by = defaultdict(lambda: defaultdict(list))
for r in rows:
    if r.get("length") not in (None, 4): continue  # only the canonical 4-skill stream
    by[r["model"]][r["method"]].append(r)
methods = ["naive","l2sp","pcgrad","ewc","replay","placement","placement_replay","placement_ewc"]
for m in MODELS:
    if m not in by: continue
    print(f"\n{PRETTY[m]}:")
    print(f"  {'method':18} {'avg_forget':>11} {'BWT':>8} {'avg_acc':>8}  n")
    for meth in methods:
        rs = by[m].get(meth, [])
        if not rs: continue
        af = sum(x["avg_forget"] for x in rs)/len(rs)
        bwt = sum(x["bwt"] for x in rs)/len(rs)
        aa = sum(x["avg_acc"] for x in rs)/len(rs)
        print(f"  {meth:18} {af:>11.3f} {bwt:>8.3f} {aa:>8.3f}  {len(rs)}")

# ---------- E2: freeze + route (Table 3, now multi-model) ----------
hdr("E2  INTERVENTIONS: freeze (none/llm/vision) + route (llm vs nonllm), gated")
fr = load("stage11_freeze_*.jsonl")
byf = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in fr:
    if r.get("acquired",0) >= GATE or r["freeze"]=="none":
        byf[r["model"]][r["pair"]][r["freeze"]].append(r["forgetting"])
for m in MODELS:
    if m not in byf: continue
    print(f"\n{PRETTY[m]}  (freeze arm):")
    for pair in ("DIR","RDT"):
        d = byf[m][pair]
        def mean(k): return sum(d[k])/len(d[k]) if d.get(k) else float('nan')
        print(f"  {pair}: none={mean('none'):+.3f}  freeze-LLM={mean('llm'):+.3f}  "
              f"freeze-vision(ctrl)={mean('vision'):+.3f}  "
              f"n=({len(d.get('none',[]))},{len(d.get('llm',[]))},{len(d.get('vision',[]))})")
rt = load("stage33_route_*.jsonl")
byr = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in rt:
    if r.get("acquired",0) >= GATE:
        byr[r["model"]][r["pair"]][r["place"]].append(r["forgetting"])
for m in MODELS:
    if m not in byr: continue
    print(f"\n{PRETTY[m]}  (route arm):")
    for pair in ("DIR","RDT"):
        d = byr[m][pair]
        def mean(k): return sum(d[k])/len(d[k]) if d.get(k) else float('nan')
        print(f"  {pair}: LLM-placed={mean('llm'):+.3f}  route-off-LLM(nonllm)={mean('nonllm'):+.3f}  "
              f"n=({len(d.get('llm',[]))},{len(d.get('nonllm',[]))})")

# ---------- E3: capacity-matched (now multi-model) ----------
hdr("E3  CAPACITY-MATCHED: LLM@vision-budget vs vision, gated")
cap = load("stage2_capacity_*.jsonl")
byc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in cap:
    if r.get("acquired",0) >= GATE:
        byc[r["model"]][r["pair"]][r["place"]].append(r["forgetting"])
for m in MODELS:
    if m not in byc: continue
    print(f"\n{PRETTY[m]}:")
    for pair in ("DIR","RDT"):
        d = byc[m][pair]
        def mean(k): return sum(d[k])/len(d[k]) if d.get(k) else float('nan')
        print(f"  {pair}: LLM(capped)={mean('llm'):+.3f}  vision={mean('vision'):+.3f}  "
              f"gap={mean('llm')-mean('vision'):+.3f}  n=({len(d.get('llm',[]))},{len(d.get('vision',[]))})")

# ---------- E7: logit lens (adapter-independent depth) ----------
hdr("E7  LOGIT-LENS depth: threshold-crossing depth (earliest layer >=50% of final-layer drop)")
ll = load("stage30_logitlens_*.jsonl")
byl = defaultdict(lambda: defaultdict(list))
for r in ll:
    drop = r["drop"]; L = len(drop)-1
    final = drop[-1]
    if final <= 0.02:  # negligible forgetting signal; skip
        continue
    thresh = 0.5*final
    cross = next((i for i,d in enumerate(drop) if d >= thresh), L)
    byl[r["model"]][r["pair"]].append(cross/max(L,1))
for m in MODELS:
    if m not in byl: continue
    print(f"\n{PRETTY[m]}:")
    for pair in ("DIR","RDT"):
        xs = byl[m][pair]
        if xs:
            mm,lo,hi = boot_ci(xs)
            print(f"  {pair}: collapse depth-frac = {mm:.2f} [{lo:.2f},{hi:.2f}]  n={len(xs)}")

# ---------- E8: linear probe (adapter-independent depth) ----------
hdr("E8  LINEAR-PROBE depth: layer of max probe-accuracy drop (depth-frac)")
pb = load("stage31_probe_*.jsonl")
byp = defaultdict(lambda: defaultdict(list))
for r in pb:
    drop = r["drop"]; L = len(drop)-1
    peak = max(range(len(drop)), key=lambda i: drop[i])
    byp[r["model"]][r["pair"]].append(peak/max(L,1))
for m in MODELS:
    if m not in byp: continue
    print(f"\n{PRETTY[m]}:")
    for pair in ("DIR","RDT"):
        xs = byp[m][pair]
        if xs:
            mm,lo,hi = boot_ci(xs)
            print(f"  {pair}: probe-drop depth-frac = {mm:.2f} [{lo:.2f},{hi:.2f}]  n={len(xs)}")

# ---------- E5: intra-LLM bands (now 5 models) ----------
hdr("E5  INTRA-LLM BANDS (early/mid/late forgetting), gated")
bd = load("stage8_intrallm_*.jsonl")
byb = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in bd:
    if r.get("acquired",0) >= GATE:
        byb[r["model"]][r["pair"]][r["band"]].append(r["forgetting"])
for m in MODELS:
    if m not in byb: continue
    print(f"\n{PRETTY[m]}:")
    for pair in ("DIR","RDT"):
        d = byb[m][pair]
        def mean(k): return sum(d[k])/len(d[k]) if d.get(k) else float('nan')
        worst = max(("early","mid","late"), key=lambda k: mean(k) if d.get(k) else -9)
        print(f"  {pair}: early={mean('early'):+.3f} mid={mean('mid'):+.3f} late={mean('late'):+.3f}  -> worst={worst}")

# ---------- E9: stream-length curve ----------
hdr("E9  STREAM-LENGTH: avg_forget vs length, naive vs placement")
sl = load("stage32_streamlen_*.jsonl")
bys = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in sl:
    if r.get("order_seed") is not None: continue  # canonical order only for the curve
    bys[r["model"]][r["method"]][r.get("length")].append(r["avg_forget"])
for m in MODELS:
    if m not in bys: continue
    print(f"\n{PRETTY[m]}:")
    for meth in ("naive","placement","placement_replay"):
        d = bys[m][meth]
        if not d: continue
        cells = " ".join(f"L{L}={sum(v)/len(v):.3f}(n{len(v)})" for L,v in sorted(d.items()))
        print(f"  {meth:18} {cells}")
    # order robustness at L=6
    ords = defaultdict(list)
    for r in sl:
        if r["model"]==m and r.get("order_seed") is not None and r.get("length")==6:
            ords[r["method"]].append(r["avg_forget"])
    for meth,v in ords.items():
        mm,lo,hi = boot_ci(v)
        print(f"  [order-perm L6] {meth}: {mm:.3f} [{lo:.3f},{hi:.3f}] n={len(v)}")

print("\n" + "="*74 + "\nDONE\n" + "="*74)
