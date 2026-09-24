"""Comprehensive from-scratch analysis of ALL result files (pilot through J5)."""
import glob, json
from collections import defaultdict
from statistics import mean, pstdev

def load(f):
    try: return [json.loads(l) for l in open(f) if l.strip().startswith('{')]
    except: return []

def allrows(pat):
    r=[]
    for f in glob.glob(pat): r+=load(f)
    return r

def ms(v): return f"{mean(v):+.3f}±{pstdev(v):.3f}(n{len(v)})" if len(v)>1 else (f"{v[0]:+.3f}(n1)" if v else "NA")

def cell(rows, **filt):
    return [r['forgetting'] for r in rows if all(r.get(k)==v for k,v in filt.items()) and 'forgetting' in r]
def acqcell(rows, **filt):
    return [r['acquired'] for r in rows if all(r.get(k)==v for k,v in filt.items()) and 'acquired' in r]

print("="*72); print("CORE LOCUS (all models, conflict arm) — forgetting @ module"); print("="*72)
# gather every locus-style file
locus = allrows("results/pilot_*.jsonl")+allrows("results/stage1_G*.jsonl")+allrows("results/stage1b_*.jsonl")+allrows("results/stage12_sweep_*.jsonl")
models=sorted(set(r['model'] for r in locus if 'place' in r))
for m in models:
    line=f"  {m:14}"
    for pair in ['DIR','RDT']:
        c={pl:cell(locus,model=m,pair=pair,arm='conflict',place=pl) for pl in ['vision','projector','llm']}
        a={pl:acqcell(locus,model=m,pair=pair,arm='conflict',place=pl) for pl in ['vision','projector','llm']}
        if c['llm']:
            line+=f" | {pair}: v={mean(c['vision']):+.2f} p={mean(c['projector']):+.2f} L={mean(c['llm']):+.2f}(acq{mean(a['llm']):.2f})" if c['vision'] and c['projector'] else f" | {pair} L={mean(c['llm']):+.2f}"
    print(line)

print("\n"+"="*72); print("J2 — METHOD vs BASELINES (streams: avg_forget / BWT / avg_acc)"); print("="*72)
for m in ['qwen2vl','llava']:
    rows=load(f"results/stage13_clstream_{m}.jsonl")
    if not rows: continue
    print(f"  {m}:")
    for meth in ['naive','l2sp','ewc','replay','placement','placement_replay','placement_ewc']:
        af=[r['avg_forget'] for r in rows if r.get('method')==meth]
        bw=[r['bwt'] for r in rows if r.get('method')==meth]
        aa=[r['avg_acc'] for r in rows if r.get('method')==meth]
        if af: print(f"    {meth:17} forget={ms(af):18} BWT={mean(bw):+.2f}  acc={mean(aa):.2f}")

print("\n"+"="*72); print("J3 — ROBUSTNESS (llm vs nonllm forgetting across knobs, qwen2vl)"); print("="*72)
rows=load("results/stage14_robust_qwen2vl.jsonl")
by=defaultdict(list)
for r in rows:
    k=f"r{r['rank']}/lr{r['lr']}/ep{r['epochs']}"+("/REV" if r.get('reverse') else "")
    by[k].append(r)
for k in sorted(by):
    parts=[]
    for pair in ['DIR','RDT']:
        for pl in ['llm','nonllm']:
            v=[r['forgetting'] for r in by[k] if r['pair']==pair and r['place']==pl]
            if v: parts.append(f"{pair[0]}{pl[0]}={mean(v):+.2f}")
    print(f"  {k:20} "+" ".join(parts))

print("\n"+"="*72); print("J4 — REAL RPRES conflict (COCO)"); print("="*72)
for m in ['qwen2vl','llava']:
    rows=load(f"results/stage15_realbreadth_{m}.jsonl")
    if not rows: continue
    for arm in ['conflict','compatible']:
        c={pl:cell(rows,arm=arm,place=pl) for pl in ['vision','projector','llm']}
        a={pl:acqcell(rows,arm=arm,place=pl) for pl in ['vision','projector','llm']}
        if any(c.values()): print(f"  {m} {arm:11}: "+" | ".join(f"{pl}={mean(c[pl]):+.2f}(a{mean(a[pl]):.2f})" for pl in c if c[pl]))

print("\n"+"="*72); print("J5 — PREDICTOR (per-module grad-cosine)"); print("="*72)
for m in ['qwen2vl','llava']:
    rows=load(f"results/stage16_predictor_{m}.jsonl")
    for pair in ['DIR','RDT','PERC']:
        gc=defaultdict(list)
        for r in rows:
            if r.get('pair')==pair:
                for mod,v in (r.get('grad_cosine') or {}).items():
                    if v is not None: gc[mod].append(v)
        if gc: print(f"  {m} {pair}: "+" | ".join(f"{mod}={mean(gc[mod]):+.3f}" for mod in ['vision','projector','llm'] if mod in gc))
