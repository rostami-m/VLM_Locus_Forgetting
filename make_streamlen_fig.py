"""Fig — E9 stream-length: average forgetting vs number of sequential conflicting
skills, naive (write to LLM) vs conflict-aware placement vs placement+replay, on
Qwen2-VL (shared-content stream). Naive forgetting compounds with length while
placement (esp. composed with replay) stays flat/low."""
import json, glob
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif",
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"naive": "#c0392b", "placement": "#1b7f79", "placement_replay": "#2c6fbb"}
LAB = {"naive": "naive (write to LLM)", "placement": "placement (ours)",
       "placement_replay": "placement + replay"}


def load(pat):
    rows = []
    for f in glob.glob(pat):
        for l in open(f):
            if l.startswith("{"):
                rows.append(json.loads(l))
    return rows

rows = [r for r in load("results/stage32_streamlen_qwen2vl.jsonl") if r.get("order_seed") is None]
by = defaultdict(lambda: defaultdict(list))
for r in rows:
    by[r["method"]][r.get("length")].append(r["avg_forget"])

fig, ax = plt.subplots(figsize=(4.4, 3.1))
lengths = [2, 4, 6]
for meth in ("naive", "placement", "placement_replay"):
    if meth not in by:
        continue
    m = [np.mean(by[meth][L]) if by[meth].get(L) else np.nan for L in lengths]
    e = [np.std(by[meth][L]) / max(len(by[meth][L]), 1) ** 0.5 if by[meth].get(L) else 0 for L in lengths]
    ax.errorbar(lengths, m, yerr=e, fmt="-o", color=COL[meth], lw=2, ms=5,
                capsize=3, label=LAB[meth])
ax.set_xticks(lengths)
ax.set_xlabel("stream length (\\# sequential conflicting skills)")
ax.set_ylabel("average forgetting $\\downarrow$")
ax.set_title("Forgetting compounds with stream length\nonly when writing to the LLM", fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_ylim(bottom=-0.03)
fig.tight_layout()
fig.savefig("paper/figures/fig_streamlen.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_streamlen.png", bbox_inches="tight", dpi=170)
print("wrote fig_streamlen")
