"""Fig 0 — conceptual pipeline schematic: VLM as vision->projector->LLM, with the
locus color motif (vision/projector neutral, LLM = the forgetting site) and the three
causal interventions (placement / freeze / route). Vector PDF for the paper."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
# color motif shared with the other figures: LLM = warm (forgetting site), off-LLM = cool/neutral
LLM="#c0392b"; LLM_F="#f5d5d0"; OFF="#5a8fbf"; OFF_F="#dce8f2"; INK="#222222"; GOOD="#1b7f79"
fig, ax = plt.subplots(figsize=(7.2, 2.7)); ax.set_xlim(0,10); ax.set_ylim(0.55,4.2); ax.axis("off")

def block(x, w, label, sub, ec, fc, y=2.3, h=1.25):
    ax.add_patch(FancyBboxPatch((x,y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                 ec=ec, fc=fc, lw=1.6))
    ax.text(x+w/2, y+h*0.62, label, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(x+w/2, y+h*0.24, sub, ha="center", va="center", fontsize=7.2, color="#555", style="italic")

# input image
ax.add_patch(FancyBboxPatch((0.15,2.55),0.9,0.9, boxstyle="round,pad=0.02,rounding_size=0.06",
             ec="#888", fc="#eee", lw=1.2))
ax.text(0.6,3.0,"image",ha="center",va="center",fontsize=7,color="#555")
# three sub-networks
block(1.5, 2.0, "Vision encoder", r"$g_\phi$",  OFF, OFF_F)
block(3.9, 1.7, "Projector",      r"$c_\psi$",  OFF, OFF_F)
block(6.1, 3.5, "LLM backbone",   r"$\theta_{1:L}$ : reason + read out", LLM, LLM_F)
ax.text(1.05,2.3,"", )
# arrows between blocks
for (x0,x1) in [(1.05,1.5),(3.5,3.9),(5.6,6.1)]:
    ax.add_patch(FancyArrowPatch((x0,2.925),(x1,2.925),arrowstyle="-|>",mutation_scale=12,lw=1.4,color="#555"))
ax.add_patch(FancyArrowPatch((9.6,2.925),(9.95,2.925),arrowstyle="-|>",mutation_scale=12,lw=1.4,color="#555"))
ax.text(9.9,3.25,"answer",ha="right",fontsize=7,color="#555")

# locus labels under each block
ax.text(2.5,2.05,r"locus $\mathcal{V}$",ha="center",fontsize=7.5,color=OFF)
ax.text(4.75,2.05,r"locus $\mathcal{P}$",ha="center",fontsize=7.5,color=OFF)
ax.text(7.85,2.05,r"locus $\mathcal{M}$  (forgetting site)",ha="center",fontsize=7.5,color=LLM,fontweight="bold")
# nonllm brace
ax.plot([1.5,5.6],[1.75,1.75],color=OFF,lw=1.0)
ax.text(3.55,1.5,r"NONLLM $=\mathcal{V}\cup\mathcal{P}$  (route here to avoid forgetting)",
        ha="center",fontsize=6.8,color=OFF)

# top: the finding banner
ax.text(5.0,4.0,"The conflicting update erases the prior skill only when it writes to the LLM",
        ha="center",fontsize=9.5,fontweight="bold",color=INK)

# three interventions (small legend row at bottom)
handles=[Line2D([0],[0],marker='s',color='w',markerfacecolor=LLM_F,markeredgecolor=LLM,markersize=11,
                label=r"place / write $toward$ LLM $\Rightarrow$ forgetting (max)"),
         Line2D([0],[0],marker='s',color='w',markerfacecolor='#eaf6f4',markeredgecolor=GOOD,markersize=11,
                label=r"$freeze$ LLM  /  $route$ off-LLM $\Rightarrow$ forgetting $\approx 0$")]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5,-0.06), ncol=2,
          frameon=False, fontsize=7.3, handletextpad=0.4, columnspacing=1.5)
fig.savefig("paper/figures/fig0_concept.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig0_concept.png", bbox_inches="tight", dpi=180)
print("wrote fig0_concept.pdf/.png")
