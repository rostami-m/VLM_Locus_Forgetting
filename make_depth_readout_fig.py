"""Fig — adapter-independent depth readouts (E7 logit lens + E8 probe).
(left) logit-lens: per-layer p(correct prior-skill answer) before vs after the
conflicting skill, on Qwen2-VL, showing the readout is rewritten LATE, with no
band adapter. (right) collapse depth-fraction (earliest layer reaching >=50% of
the final-layer p-drop) for DIR vs RDT across models, corroborating the
DIR-not-later-than-RDT intra-LLM dissociation without placement."""
import json, glob
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif",
                     "axes.spines.top": False, "axes.spines.right": False})
CLEAN = "#1b7f79"; CORR = "#c0392b"; DIRc = "#c0392b"; RDTc = "#5a8fbf"
PRETTY = {"qwen2vl": "Qwen2-VL-2B", "qwen25vl7b": "Qwen2.5-VL-7B", "llava": "LLaVA-1.5-7B"}


def load(pat):
    rows = []
    for f in glob.glob(pat):
        for l in open(f):
            if l.startswith("{"):
                rows.append(json.loads(l))
    return rows


fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.2, 3.0))

# ---- left: logit-lens trajectory, qwen2vl RDT (mean over seeds) ----
ll = [r for r in load("results/stage30_logitlens_qwen2vl.jsonl") if r["pair"] == "RDT"]
if ll:
    n = len(ll[0]["traj_clean"])
    x = np.linspace(0, 1, n)
    clean = np.mean([r["traj_clean"] for r in ll], axis=0)
    corr = np.mean([r["traj_corrupt"] for r in ll], axis=0)
    axL.plot(x, clean, "-o", color=CLEAN, lw=2, ms=3, label="before skill $\\mathcal{B}$")
    axL.plot(x, corr, "-o", color=CORR, lw=2, ms=3, label="after skill $\\mathcal{B}$")
    axL.fill_between(x, corr, clean, color="#ccc", alpha=0.4)
    axL.set_xlabel("relative depth in LLM (0=embed, 1=final)")
    axL.set_ylabel("$p$(correct prior answer)")
    axL.set_title("Logit lens (Qwen2-VL, \\textsc{rdt})", fontsize=9.5)
    axL.legend(frameon=False, fontsize=8, loc="upper left")

# ---- right: collapse depth-fraction DIR vs RDT per model ----
def thresh_depth(r):
    drop = r["drop"]; L = len(drop) - 1; final = drop[-1]
    if final <= 0.02:
        return None
    cross = next((i for i, d in enumerate(drop) if d >= 0.5 * final), L)
    return cross / max(L, 1)

by = defaultdict(lambda: defaultdict(list))
for r in load("results/stage30_logitlens_qwen2vl.jsonl") \
       + load("results/stage30_logitlens_qwen25vl7b.jsonl") \
       + load("results/stage30_logitlens_fixed_llava.jsonl"):
    # NB: the pre-fix LLaVA file (stage30_logitlens_llava.jsonl) is deliberately
    # excluded -- its trajectories are all ~0 because the answer-token selection bug
    # tracked a SentencePiece word-boundary token. See logit_lens._first_answer_token_id.
    d = thresh_depth(r)
    if d is not None:
        by[r["model"]][r["pair"]].append(d)

models = [m for m in ["qwen2vl", "qwen25vl7b", "llava"] if m in by]
xpos = np.arange(len(models)); w = 0.36
for k, (pair, col) in enumerate([("DIR", DIRc), ("RDT", RDTc)]):
    means = [np.mean(by[m][pair]) for m in models]
    err = [np.std(by[m][pair]) / max(len(by[m][pair]), 1) ** 0.5 for m in models]
    axR.bar(xpos + (k - 0.5) * w, means, w, yerr=err, capsize=3, color=col,
            label=f"\\textsc{{{pair.lower()}}}")
axR.set_xticks(xpos); axR.set_xticklabels([PRETTY[m] for m in models], fontsize=7.5, rotation=8)
axR.set_ylabel("collapse depth (fraction)"); axR.set_ylim(0, 1.0)
axR.axhline(0.5, color="#bbb", lw=0.6, ls="--")
axR.set_title("Where the answer collapses", fontsize=9.5)
axR.legend(frameon=False, fontsize=8, loc="lower right")

fig.suptitle("Adapter-independent depth localization: the prior skill's readout is rewritten late in the LLM",
             fontsize=9.5, y=1.02)
fig.tight_layout()
fig.savefig("paper/figures/fig_depth_readout.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_depth_readout.png", bbox_inches="tight", dpi=170)
print("wrote fig_depth_readout")
