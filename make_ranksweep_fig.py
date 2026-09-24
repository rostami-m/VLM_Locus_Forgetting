"""Fig — rank sweep at alpha=2r: forgetting vs LoRA rank at the LLM vs the vision locus,
DIR and RDT, with 95% bootstrap CI bands, computed directly from
results/stage27_ranksweep_alpha2r_qwen2vl.jsonl (acquisition-gated).

Replaces the earlier version, which read a cached stats file produced from a sweep
in which alpha was held at 32 for every rank (so alpha/r varied 8x across the sweep).
Cells whose acquisition mean falls below the gate are drawn hollow and annotated,
since forgetting is not interpretable there.
"""
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif",
                     "axes.spines.top": False, "axes.spines.right": False})

GATE = 0.5
RANKS = [4, 8, 16, 32, 64]
LLM = "#c0392b"; VIS = "#5a8fbf"
SRC = "results/stage27_ranksweep_alpha2r_qwen2vl.jsonl"

rows = [json.loads(l) for l in open(SRC) if l.startswith("{")]


def boot(xs, n=4000, seed=0):
    r = random.Random(seed)
    ms = sorted(sum(s) / len(s) for s in
                ([xs[r.randrange(len(xs))] for _ in xs] for _ in range(n)))
    return sum(xs) / len(xs), ms[int(0.025 * n)], ms[int(0.975 * n)]


def cell(pair, rank, place):
    sub = [r for r in rows if r["pair"] == pair and r["rank"] == rank and r["place"] == place]
    gated = [r["forgetting"] for r in sub if r["acquired"] >= GATE]
    if not gated:
        return None
    m, lo, hi = boot(gated)
    return dict(m=m, lo=lo, hi=hi, n=len(gated), n_all=len(sub),
                params=sub[0]["trainable_params"])


fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for ax, pair in zip(axes, ["DIR", "RDT"]):
    for pl, col, lab in [("llm", LLM, "LLM"), ("vision", VIS, "vision")]:
        st = [cell(pair, r, pl) for r in RANKS]
        x = np.arange(len(RANKS))
        m = [s["m"] if s else np.nan for s in st]
        lo = [s["lo"] if s else np.nan for s in st]
        hi = [s["hi"] if s else np.nan for s in st]
        ax.plot(x, m, "-", color=col, label=lab, lw=2)
        ax.fill_between(x, lo, hi, color=col, alpha=0.15)
        # solid marker = all seeds cleared the gate; hollow = partially gated
        for xi, s in zip(x, st):
            if not s:
                continue
            full = s["n"] == s["n_all"]
            ax.plot([xi], [s["m"]], "o", color=col, markersize=5,
                    markerfacecolor=(col if full else "white"),
                    markeredgecolor=col, zorder=3)
            if not full:
                ax.annotate(f"{s['n']}/{s['n_all']}", (xi, s["m"]),
                            textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=7, color=col)
    ax.set_xticks(range(len(RANKS))); ax.set_xticklabels(RANKS)
    ax.set_xlabel("LoRA rank ($\\alpha=2r$)")
    ax.set_title(f"{pair} conflict", fontsize=9.5)
    ax.axhline(0, color="#999", lw=0.5)
axes[0].set_ylabel("Forgetting")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Rank buys forgetting only at the backbone (Qwen2-VL-2B, 6 seeds)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("paper/figures/fig_ranksweep.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_ranksweep.png", bbox_inches="tight", dpi=170)

print("wrote fig_ranksweep from", SRC)
for pair in ["DIR", "RDT"]:
    for r in RANKS:
        a, b = cell(pair, r, "llm"), cell(pair, r, "vision")
        f = lambda s: f"{s['m']:+.3f}[{s['lo']:+.2f},{s['hi']:+.2f}]n{s['n']}/{s['n_all']}({s['params']/1e6:.1f}M)" if s else "--"
        print(f"  {pair} r{r:<2} llm={f(a)}  vision={f(b)}")
