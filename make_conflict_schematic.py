"""Fig — the functional-conflict axis on one shared scene. Explanatory schematic
(no new data): renders one real scene and shows how DIR and RDT skill pairs pose
contradictory questions over identical pixels, plus the compatible control."""
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import vis_skills

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
INK="#222"; A="#1b7f79"; B="#c0392b"

# find a scene + a SINGLE shared reference (an interior object with both neighbors)
# so DIR/RDT questions are all posed about the same reference and stay consistent.
seed = 7
while True:
    rng = random.Random(seed); seed += 1
    objs, img = vis_skills.build_scene(rng, n_obj=4)
    ri = None
    for k in range(1, len(objs) - 1):
        L, R = objs[k - 1], objs[k + 1]
        if L.color != R.color and objs[k].color not in (L.color, R.color):
            ri = k; break
    if ri is None:
        continue
    ref = objs[ri]; L = objs[ri - 1]; R = objs[ri + 1]
    refname = f"{ref.color} {ref.shape}"
    # answers, all about the SAME reference:
    a_leftcolor, a_rightcolor, a_leftshape = L.color, R.color, L.shape
    break

fig = plt.figure(figsize=(7.2, 3.0))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1])
# top: the scene spanning all columns. Crop the scene to the objects' horizontal band
# (trim the tall blank margins) so, at true aspect, the wide strip fills the row rather
# than sitting as a centered square that leaves blank flanks looking like empty panels.
import numpy as np
arr = np.asarray(img)
gray = arr[..., :3].mean(axis=2) if arr.ndim == 3 else arr
rows_bg = np.abs(gray - gray[0, 0]).mean(axis=1)      # per-row deviation from background
content = np.where(rows_bg > 3)[0]
if len(content):
    pad = max(4, (content.max() - content.min()) // 6)
    r0, r1 = max(0, content.min() - pad), min(arr.shape[0], content.max() + pad)
    arr = arr[r0:r1]
axim = fig.add_subplot(gs[0, :])
axim.imshow(arr); axim.set_xticks([]); axim.set_yticks([])
for s in axim.spines.values(): s.set_edgecolor("#bbb")
axim.set_title("One scene, three ways to pose a conflict (identical pixels)", fontsize=9.5, pad=6)

def panel(col, title, qA, aA, qB, aB, note):
    ax = fig.add_subplot(gs[1, col]); ax.axis("off")
    ax.text(0.5, 1.02, title, ha="center", va="top", fontsize=8.5, fontweight="bold", transform=ax.transAxes)
    ax.text(0.02, 0.72, f"$\\mathcal{{A}}$: {qA}", fontsize=6.3, color=A, transform=ax.transAxes, wrap=True)
    ax.text(0.02, 0.60, f"     $\\rightarrow$ {aA}", fontsize=6.6, color=A, transform=ax.transAxes)
    ax.text(0.02, 0.40, f"$\\mathcal{{B}}$: {qB}", fontsize=6.3, color=B, transform=ax.transAxes, wrap=True)
    ax.text(0.02, 0.28, f"     $\\rightarrow$ {aB}", fontsize=6.6, color=B, transform=ax.transAxes)
    ax.text(0.02, 0.06, note, fontsize=6.0, style="italic", color="#555", transform=ax.transAxes)

rr = f"{ref.color} {ref.shape}"
panel(0, "DIR (direction)",
      f"color LEFT of the {rr}", a_leftcolor, f"color RIGHT of the {rr}", a_rightcolor,
      "same query, opposite side")
panel(1, "RDT (readout)",
      f"COLOR left of the {rr}", a_leftcolor, f"SHAPE left of the {rr}", a_leftshape,
      "same position, different attribute")
panel(2, "COMPAT (control)",
      "color LEFT (scene set 1)", a_leftcolor, "color LEFT (scene set 2)", "(new scene)",
      "same rule, disjoint scenes: absorbed")
fig.tight_layout()
fig.savefig("paper/figures/fig_conflict_axis.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_conflict_axis.png", bbox_inches="tight", dpi=170)
print("wrote fig_conflict_axis")
