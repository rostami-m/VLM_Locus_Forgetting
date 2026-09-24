"""Build /tmp/figdata.json for make_figures.py from the CURRENT results/.
- methods: Qwen2-VL-2B 4-skill mitigation stream (Table 2) with bootstrap 95% CIs.
- bands:   intra-LLM early/mid/late (Table 4) for the 3 fig-3 families.
- heat:    locus table (Table 1) — NOT re-run this campaign, so preserved verbatim
           from Main.tex so fig1 stays consistent with the (unchanged) Table 1.
"""
import json, glob, random
from collections import defaultdict

def load(pat):
    rows=[]
    for f in glob.glob("results/"+pat):
        for l in open(f, encoding="utf-8", errors="ignore"):
            l=l.strip()
            if l.startswith("{"):
                try: rows.append(json.loads(l))
                except: pass
    return rows

def boot_ci(xs, n=2000, seed=0):
    if not xs: return (0.0,0.0,0.0)
    r=random.Random(seed); m=sum(xs)/len(xs); ms=[]
    for _ in range(n):
        s=[xs[r.randrange(len(xs))] for _ in xs]; ms.append(sum(s)/len(s))
    ms.sort(); return m, ms[int(0.025*n)], ms[int(0.975*n)]

GATE=0.5
# ---- methods (Qwen2-VL-2B E1) ----
rows=[r for r in load("stage13_clstream_qwen2vl.jsonl") if r.get("length") in (None,4)]
bym=defaultdict(list)
for r in rows: bym[r["method"]].append(r)
methods={}
for m,rs in bym.items():
    fg=[x["avg_forget"] for x in rs]; acc=[x["avg_acc"] for x in rs]
    mean,lo,hi=boot_ci(fg)
    methods[m]={"forget":round(mean,4),"forget_ci":[round(lo,4),round(hi,4)],
                "acc":round(sum(acc)/len(acc),4)}

# ---- bands (intra-LLM), fig-3 families ----
FAM={"qwen2vl":"Qwen2-VL-2B","qwen25vl7b":"Qwen2.5-VL-7B","llava":"LLaVA-1.5-7B"}
bands={}
for key,lab in FAM.items():
    br=load(f"stage8_intrallm_{key}.jsonl")
    d=defaultdict(list)
    for r in br:
        if r.get("acquired",0)>=GATE:
            d[f'{r["pair"]}_{r["band"]}'].append(r["forgetting"])
    bands[lab]={k:{"mean":round(sum(v)/len(v),4)} for k,v in d.items() if v}

# ---- heat (Table 1 locus) — derived from results/, per the same per-family sources
#      the number audit uses (audit/final_audit.py), so Fig. 1 can never drift from
#      Table 1. Previously these six rows were hard-coded here.
LOCUS_SRC = {
    "Qwen2-VL-2B":   ["pilot_qwen2vl.jsonl", "stage1_G2_qwen2vl.jsonl"],
    "LLaVA-1.5-7B":  ["pilot_llava.jsonl", "stage1_topup_llava.jsonl"],
    "Qwen2.5-VL-7B": ["stage12_sweep_qwen25vl7b.jsonl"],
    "SmolVLM-2B":    ["stage6_thirdmodel_smolvlm.jsonl"],
    "Idefics2-8B":   ["stage25_locus_idefics2.jsonl"],
    "LLaVA-Next-7B": ["stage25_locus_llavanext7b.jsonl"],
}
heat = {}
for fam, files in LOCUS_SRC.items():
    rows = []
    for fn in files:
        rows += load(fn)
    cells = {}
    for pair in ("DIR", "RDT"):
        for place in ("vision", "projector", "llm"):
            xs = [r["forgetting"] for r in rows
                  if r.get("pair") == pair and r.get("arm") == "conflict"
                  and r.get("place") == place and r.get("acquired", 1.0) >= GATE]
            if xs:
                cells[f"{pair}_{place}"] = round(sum(xs) / len(xs), 4)
    heat[fam] = cells
heat = {f: {k: {"mean": v} for k, v in cols.items()} for f, cols in heat.items()}

json.dump({"methods":methods,"bands":bands,"heat":heat}, open("/tmp/figdata.json","w"), indent=1)
print("methods:", {m:methods[m]["forget"] for m in methods})
print("bands families:", list(bands))
for lab in bands: print(" ", lab, bands[lab])
print("wrote /tmp/figdata.json")
