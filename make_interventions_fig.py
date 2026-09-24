"""Fig — the three converging interventions on the locus (schematic, no data).
Each panel shows the V -> P -> M stack; a trainable adapter (filled) vs frozen
(hollow) marks WHERE learning may write. Placement adds capacity AT the LLM and
forgetting APPEARS; freezing removes the LLM's trainable params and it DISAPPEARS;
routing sends the update to V u P and it DISAPPEARS. Opposite constructions,
same conclusion: the LLM is the locus."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
LLM = "#c0392b"; OFF = "#3b74b9"; INK = "#222"; GREY = "#8a8a8a"
FILL_ON = {"llm": "#f4d4cf", "off": "#d6e4f2"}   # tinted = trainable
HOLLOW = "#fbfbfa"                                 # near-white = frozen

fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.3))
titles = ["Placement", "Freezing", "Routing"]
# per panel: which modules are trainable (filled) — V, P, M
# placement: only M trainable; freezing: V,P trainable (M frozen); routing: V,P trainable
train = [
    {"V": False, "P": False, "M": True},    # placement onto LLM
    {"V": True,  "P": True,  "M": False},   # freeze the LLM
    {"V": True,  "P": True,  "M": False},   # route off the LLM
]
verdict = [("forgetting appears", LLM), ("forgetting disappears", OFF),
           ("forgetting disappears", OFF)]
sub = ["add trainable capacity\nAT the LLM",
       "remove the LLM's params\nfrom a full adapter",
       "send the whole update\nto $\\mathcal{V}\\cup\\mathcal{P}$"]
mod_order = [("M", "LLM  $\\mathcal{M}$", LLM),
             ("P", "projector  $\\mathcal{P}$", OFF),
             ("V", "vision  $\\mathcal{V}$", OFF)]

for j, ax in enumerate(axes):
    ax.set_xlim(0, 4); ax.set_ylim(0, 6); ax.axis("off")
    ax.text(2.0, 5.75, titles[j], ha="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(2.0, 5.2, sub[j], ha="center", va="top", fontsize=7.0, color=GREY)
    # draw the stack top=LLM ... bottom=vision (data flows up; readout at top)
    ys = [3.7, 2.55, 1.4]
    for (key, lab, col), y in zip(mod_order, ys):
        on = train[j][key]
        face = FILL_ON["llm" if key == "M" else "off"] if on else HOLLOW
        ec = col if key == "M" else col
        lw = 2.0 if on else 1.1
        ls = "-" if on else (0, (3, 2))
        ax.add_patch(FancyBboxPatch((0.7, y), 2.6, 0.85,
                     boxstyle="round,pad=0.02,rounding_size=0.1",
                     linewidth=lw, edgecolor=ec, facecolor=face, linestyle=ls))
        ax.text(2.0, y + 0.42, lab, ha="center", va="center", fontsize=8.2,
                color=INK, fontweight=("bold" if on else "normal"))
        # trainable/frozen tag
        ax.text(3.45, y + 0.42, ("train" if on else "frozen"), ha="left", va="center",
                fontsize=6.3, color=(col if on else GREY),
                rotation=90)
    # flow arrows between modules (vision -> projector -> LLM)
    for y0, y1 in [(1.4, 2.55), (2.55, 3.7)]:
        ax.add_patch(FancyArrowPatch((0.55, y0 + 0.42), (0.55, y1 + 0.42),
                     arrowstyle="-|>", mutation_scale=9, color=GREY, lw=1.0))
    # verdict bar at the bottom
    vt, vc = verdict[j]
    ax.add_patch(FancyBboxPatch((0.7, 0.35), 2.6, 0.62,
                 boxstyle="round,pad=0.02,rounding_size=0.1",
                 linewidth=1.4, edgecolor=vc, facecolor="none"))
    ax.text(2.0, 0.66, vt, ha="center", va="center", fontsize=8.0, color=vc, fontweight="bold")

fig.suptitle("Three interventions, opposite in construction, converge on the LLM as the locus",
             fontsize=9.8, y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("paper/figures/fig_interventions.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_interventions.png", bbox_inches="tight", dpi=170)
print("wrote fig_interventions")
