"""Fig 2 — mitigation on the 4-skill conflicting stream, regenerated from raw results.

Grouped by what each method acts on: location-blind (loss/data shaped, full-capacity
backbone adapter) vs location-/capacity-aware (constrains where or how much is written)
vs composed. Left: average forgetting with 95% bootstrap CIs. Right: final average accuracy.
"""
import glob
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif",
                     "axes.spines.top": False, "axes.spines.right": False})

MODEL = "qwen2vl"
SRC = [f"results/stage13_clstream_{MODEL}.jsonl",
       f"results/stage36_baselines_{MODEL}.jsonl",
       f"results/stage37_capstream_{MODEL}.jsonl"]

rows = []
for p in SRC:
    for f in glob.glob(p):
        for l in open(f):
            if l.strip().startswith("{"):
                rows.append(json.loads(l))
ded = {}
for r in rows:
    ded[(r["method"], r["seed"])] = r
rows = list(ded.values())


def boot(xs, n=4000, seed=0):
    r = random.Random(seed)
    ms = sorted(sum(s) / len(s) for s in
                ([xs[r.randrange(len(xs))] for _ in xs] for _ in range(n)))
    return sum(xs) / len(xs), ms[int(0.025 * n)], ms[int(0.975 * n)]


# (key, label, group, stores_data)
SPEC = [
    ("naive",            "naive (LLM)",        "blind", False),
    ("l2sp",             "L2-SP",              "blind", False),
    ("pcgrad",           "PCGrad",             "blind", False),
    ("ewc",              "EWC",                "blind", False),
    ("replay",           "replay$^\\dagger$",  "blind", True),
    ("codyra",           "CoDyRA-style",       "blind", False),
    ("surgical",         "surgical FT",        "aware", False),
    ("placement",        "placement",          "aware", False),
    ("placement_capped", "placement, capped",  "aware", False),
    ("naive_capped",     "LLM-capped",         "aware", False),
    ("placement_replay", "place$+$replay$^\\dagger$", "comp", True),
    ("placement_ewc",    "place$+$EWC",        "comp", False),
]
COL = {"blind": "#9aa0a6", "aware": "#1b7f79", "comp": "#c0392b"}

labels, means, los, his, accs, cols, hatches = [], [], [], [], [], [], []
for key, lab, grp, stores in SPEC:
    rs = [r for r in rows if r["method"] == key]
    if not rs:
        continue
    m, lo, hi = boot([r["avg_forget"] for r in rs])
    labels.append(f"{lab}\n(n={len(rs)})")
    means.append(m); los.append(m - lo); his.append(hi - m)
    accs.append(sum(r["avg_acc"] for r in rs) / len(rs))
    cols.append(COL[grp]); hatches.append("//" if stores else "")

x = np.arange(len(labels))
fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.4, 3.4))
b1 = axL.bar(x, means, yerr=[los, his], color=cols, capsize=2.5, error_kw={"lw": 0.8})
for bar, h in zip(b1, hatches):
    if h: bar.set_hatch(h)
axL.set_ylabel("average forgetting $\\downarrow$")
axL.set_xticks(x); axL.set_xticklabels(labels, rotation=55, ha="right", fontsize=6.6)
axL.set_title("forgetting (95\\% bootstrap CI)", fontsize=9.5)
b2 = axR.bar(x, accs, color=cols)
for bar, h in zip(b2, hatches):
    if h: bar.set_hatch(h)
axR.set_ylabel("final average accuracy $\\uparrow$")
axR.set_xticks(x); axR.set_xticklabels(labels, rotation=55, ha="right", fontsize=6.6)
axR.set_title("accuracy", fontsize=9.5)
handles = [plt.Rectangle((0, 0), 1, 1, color=COL[g]) for g in ("blind", "aware", "comp")]
axL.legend(handles, ["location-blind", "location/capacity-aware", "composed"],
           frameon=False, fontsize=7, loc="upper right")
fig.suptitle("Constraining where and how much is written beats shaping the loss "
             "(Qwen2-VL-2B, 4-skill conflicting stream)", fontsize=9.5)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("paper/figures/fig2_method_bars.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig2_method_bars.png", bbox_inches="tight", dpi=170)
print("wrote fig2_method_bars from", SRC)
for lab, m, a in zip(labels, means, accs):
    print(f"  {lab.splitlines()[0]:22} forget={m:.4f} acc={a:.4f}")
