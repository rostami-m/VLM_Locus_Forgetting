"""Fig — the cross-module placement instrument (Sec 4.1). Explanatory schematic (no new
data): the SAME conflicting skill B is written to exactly one locus at a time (vision /
projector / LLM), everything else frozen. Three copies of the vision->projector->LLM stack,
each with the adapter (star) on a different module, and the resulting prior-skill outcome
(preserved vs. overwritten). Makes concrete that placement is a single manipulated variable
and that only the LLM placement destroys the prior skill."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
LLM = "#c0392b"; LLM_F = "#f5d5d0"; OFF = "#5a8fbf"; OFF_F = "#dce8f2"
INK = "#222"; GOOD = "#1b7f79"; STAR = "#e8a13a"
FROZEN_EC = "#9aa5b1"; FROZEN_FC = "#eef1f4"

fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))

# (title, which locus is trainable, forgetting text, outcome color, outcome text)
ROWS = [
    ("Place on vision ($\\mathcal{V}$)", "V", "$F_{\\mathcal{V}}\\approx 0$", GOOD,
     "prior skill preserved"),
    ("Place on projector ($\\mathcal{P}$)", "P", "$F_{\\mathcal{P}}\\approx 0$", GOOD,
     "prior skill preserved"),
    ("Place on LLM ($\\mathcal{M}$)", "M", "$F_{\\mathcal{M}}$ large", LLM,
     "prior skill overwritten"),
]

# module geometry within each panel (x, width, base-color)
MODS = [("Vision", 0.05, 0.26), ("Proj", 0.37, 0.20), ("LLM", 0.61, 0.34)]
KEY = {"Vision": "V", "Proj": "P", "LLM": "M"}


def draw_panel(ax, title, active, ftext, ocol, otext):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title(title, fontsize=8.6, fontweight="bold", pad=6)
    y, h = 0.52, 0.24
    centers = {}
    for name, x, w in MODS:
        is_active = (KEY[name] == active)
        # base fill by module family (LLM warm, others cool), trainable = solid, else frozen
        if is_active:
            ec = LLM if name == "LLM" else OFF
            fc = LLM_F if name == "LLM" else OFF_F
            lw = 2.0; ls = "-"
        else:
            ec = FROZEN_EC; fc = FROZEN_FC; lw = 1.1; ls = (0, (3, 2))
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.01,rounding_size=0.03",
                     ec=ec, fc=fc, lw=lw, linestyle=ls))
        ax.text(x + w / 2, y + h / 2, name, ha="center", va="center",
                fontsize=7.4, color=INK,
                fontweight="bold" if is_active else "normal")
        centers[name] = (x + w / 2, y, y + h, w)
        # star marks the trainable adapter
        if is_active:
            ax.text(x + w / 2, y + h + 0.055, "$\\bigstar$ adapter",
                    ha="center", va="bottom", fontsize=7.2, color=STAR,
                    fontweight="bold")
    # arrows between modules
    order = ["Vision", "Proj", "LLM"]
    for a, b in zip(order[:-1], order[1:]):
        xa = centers[a][0] + centers[a][3] / 2
        xb = centers[b][0] - centers[b][3] / 2
        ax.add_patch(FancyArrowPatch((xa, y + h / 2), (xb, y + h / 2),
                     arrowstyle="-|>", mutation_scale=9, lw=1.1, color="#777"))
    # "frozen" note under a frozen module (once)
    ax.text(0.5, 0.30, "only the $\\bigstar$ module is trainable; all else frozen",
            ha="center", va="center", fontsize=6.2, style="italic", color="#777")
    # outcome line
    ax.text(0.5, 0.15, ftext, ha="center", va="center", fontsize=8.6,
            color=ocol, fontweight="bold")
    ax.text(0.5, 0.04, otext, ha="center", va="center", fontsize=7.0, color=ocol)


for ax, row in zip(axes, ROWS):
    draw_panel(ax, *row)

fig.suptitle("The cross-module placement instrument: write the identical conflicting skill "
             "$\\mathcal{B}$ to one locus at a time",
             fontsize=8.8, y=1.02)
fig.text(0.5, -0.02,
         "Placement is the single manipulated variable. The vision encoder and projector are "
         "just as necessary to answer the query, yet writing $\\mathcal{B}$ there costs the prior "
         "skill nothing; only writing to the LLM overwrites it. A capacity-matched variant caps the "
         "LLM adapter to the vision adapter's exact budget, so the contrast reflects location, not "
         "parameter count.",
         ha="center", va="top", fontsize=6.9, color=INK, wrap=True)

fig.tight_layout(rect=[0, 0.02, 1, 0.97])
fig.savefig("paper/figures/fig_placement_instrument.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_placement_instrument.png", bbox_inches="tight", dpi=180)
print("wrote fig_placement_instrument")
