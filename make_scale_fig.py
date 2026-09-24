"""Fig (E13) — data-scale / training-budget robustness: the LLM-vs-vision forgetting
gap holds (and widens) across n_train x epochs. Reads results/stage35_scale_<model>.jsonl,
plots acq-gated mean forgetting at the LLM (red) and vision (blue) loci vs training budget,
for DIR and RDT, on the two swept models. Matches the paper color motif."""
import json, os, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
LLM = "#c0392b"; VIS = "#5a8fbf"; INK = "#222"

def load(model):
    p = f"results/stage35_scale_{model}.jsonl"
    return [json.loads(l) for l in open(p) if l.startswith("{")]

def gated(rows): return [r for r in rows if r.get("acquired", 0) >= 0.5]
def mean(xs): return statistics.mean(xs) if xs else float("nan")

# training-budget axis, ordered by total optimizer steps (n_train * epochs)
BUDGETS = [(48, 6), (128, 3), (256, 3), (128, 6), (256, 6)]
XLAB = [f"{n}×{e}" for n, e in BUDGETS]

MODELS = [("qwen2vl", "Qwen2-VL-2B"), ("qwen25vl7b", "Qwen2.5-VL-7B")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)

for ax, (mk, mtitle) in zip(axes, MODELS):
    rows = gated(load(mk))
    x = list(range(len(BUDGETS)))
    for pair, ls, mk_ in [("DIR", "-", "o"), ("RDT", "--", "s")]:
        yM = [mean([r["forgetting"] for r in rows if r["pair"] == pair and r["place"] == "llm"
                    and r["n_train"] == n and r["epochs"] == e]) for n, e in BUDGETS]
        yV = [mean([r["forgetting"] for r in rows if r["pair"] == pair and r["place"] == "vision"
                    and r["n_train"] == n and r["epochs"] == e]) for n, e in BUDGETS]
        ax.plot(x, yM, ls=ls, marker=mk_, color=LLM, lw=1.8, ms=5,
                label=f"LLM ({pair})")
        ax.plot(x, yV, ls=ls, marker=mk_, color=VIS, lw=1.8, ms=5,
                label=f"vision ({pair})", alpha=0.9)
    ax.set_title(mtitle, fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(XLAB, fontsize=7.2, rotation=0)
    ax.set_xlabel(r"training budget  ($n_{\mathrm{train}}\times$epochs)", fontsize=8)
    ax.axhline(0, color="#ccc", lw=0.8, zorder=0)
    ax.grid(axis="y", color="#eee", lw=0.6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

axes[0].set_ylabel("forgetting $F$ (prior skill)", fontsize=8.5)
axes[0].legend(fontsize=6.6, ncol=2, frameon=False, loc="center left",
               columnspacing=1.0, handletextpad=0.5)
fig.suptitle("The LLM-vs-vision forgetting gap holds, and widens, across the training budget",
             fontsize=9.2, y=1.02)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("paper/figures/fig_scale.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_scale.png", bbox_inches="tight", dpi=180)
print("wrote fig_scale")
