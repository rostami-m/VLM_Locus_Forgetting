"""Fig — the measurement protocol (schematic, no data). Visualizes Eq. (forget):
learn skill A on one shared adapter (eval A high), then continue-train skill B on
the SAME adapter; B's score is ACQUISITION, and the drop in A is FORGETTING. The
acquisition gate (acq>=0.5) keeps a no-learn from masquerading as no-forget."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
A = "#1b7f79"; B = "#c0392b"; INK = "#222"; GREY = "#8a8a8a"; BOX = "#f4f4f2"

fig, ax = plt.subplots(figsize=(7.2, 2.9))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")

def box(x, y, w, h, label, ec, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                 linewidth=1.4, edgecolor=ec, facecolor=BOX))
    ax.text(x + w/2, y + h/2 + (0.12 if sub else 0), label, ha="center", va="center",
            fontsize=9, color=INK, fontweight="bold")
    if sub:
        ax.text(x + w/2, y + h/2 - 0.28, sub, ha="center", va="center", fontsize=7.2, color=GREY)

def arrow(x0, y0, x1, y1, col=INK, style="-|>", lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=13,
                 linewidth=lw, color=col, linestyle=ls))

# ---- top lane: the training timeline on ONE shared adapter ----
ax.text(0.15, 3.95, "one shared adapter $\\Delta_{\\mathcal{G}}$ on locus $\\mathcal{G}$",
        fontsize=8.2, style="italic", color=GREY)
box(0.3, 2.9, 2.5, 0.9, "train skill $\\mathcal{A}$", A)
box(4.0, 2.9, 2.5, 0.9, "train skill $\\mathcal{B}$", B, sub="continue on same $\\Delta$")
arrow(2.8, 3.35, 4.0, 3.35)
ax.text(3.4, 3.55, "then", ha="center", fontsize=7.5, color=GREY)

# state labels under each stage
ax.text(1.55, 2.72, "state $\\pi_A$", ha="center", va="top", fontsize=7.5, color=INK)
ax.text(5.25, 2.72, "state $\\pi_{AB}$", ha="center", va="top", fontsize=7.5, color=INK)

# ---- evaluations ----
# eval A after A (high), eval A after B (dropped) -> forgetting ; eval B after B -> acquisition
box(0.3, 1.15, 2.5, 0.8, "eval $\\mathcal{A}$", A, sub="$A(\\pi_A;\\mathcal{A})$ high")
box(4.0, 1.15, 2.5, 0.8, "eval $\\mathcal{A}$", A, sub="$A(\\pi_{AB};\\mathcal{A})$ dropped")
box(7.2, 1.15, 2.5, 0.8, "eval $\\mathcal{B}$", B, sub="$A(\\pi_{AB};\\mathcal{B})=\\mathrm{acq}$")
arrow(1.55, 2.9, 1.55, 1.95, col=A)
arrow(5.25, 2.9, 5.25, 1.95, col=A)
arrow(5.9, 2.9, 8.45, 1.95, col=B)

# ---- forgetting bracket between the two A-evals ----
arrow(2.8, 1.55, 4.0, 1.55, col=INK, style="<|-|>", lw=1.5)
ax.text(3.4, 1.05, "$F_{\\mathcal{G}}=$ drop in $\\mathcal{A}$", ha="center", va="top",
        fontsize=7.8, color=INK, fontweight="bold")
ax.text(3.4, 0.72, "(forgetting)", ha="center", va="top", fontsize=7.2, color=INK, style="italic")

# ---- acquisition gate note ----
ax.text(8.45, 0.72, "gate: trust $F_{\\mathcal{G}}$\nonly if $\\mathrm{acq}\\geq0.5$",
        ha="center", va="top", fontsize=7.4, color=GREY, style="italic")

ax.text(5.0, 0.15, "Forgetting is the loss of the prior skill $\\mathcal{A}$ caused by writing "
        "$\\mathcal{B}$ to locus $\\mathcal{G}$; acquisition guards against a no-learn masquerading "
        "as a no-forget.", ha="center", va="center", fontsize=7.4, color=INK)

fig.tight_layout()
fig.savefig("paper/figures/fig_protocol.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_protocol.png", bbox_inches="tight", dpi=170)
print("wrote fig_protocol")
