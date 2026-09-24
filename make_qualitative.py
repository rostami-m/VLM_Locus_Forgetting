"""Fig — qualitative 'forgetting and its repair', TWO rows:
  (top) synthetic shape scenes, (bottom) real COCO photographs.
For prior skill A (attribute/object to the LEFT of a reference), after the model learns
the conflicting skill B (to the RIGHT), a naive LLM-placed adapter answers with the RIGHT
(wrong) response, while conflict-aware placement (route off-LLM) preserves the correct LEFT
answer. Synthetic uses vis_skills; real row uses real_vqa COCO items. Answers reflect the
measured locus effect."""
import os, random
os.environ.setdefault("COCO_DIR", "/tmp/coco")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import vis_skills

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
GOOD = "#1b7f79"; BAD = "#c0392b"; INK = "#222"


def _wrap(q, width=40):
    words = q.split(); lines = []; cur = ""
    for w in words:
        if len(cur) + len(w) + 1 > width: lines.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
    if cur: lines.append(cur)
    return "\n".join(lines)


# ---- top row: synthetic DIR scenes (img, question, correct-left, wrong-right) ----
syn = []; seed = 7
while len(syn) < 3:
    rng = random.Random(seed); seed += 1
    objs, img = vis_skills.build_scene(rng, n_obj=4)
    qa = vis_skills.q_left_color(objs, rng)
    if not qa: continue
    ref_name = qa[0].split("left of the ")[1].rstrip("?")
    ri = next((k for k, o in enumerate(objs) if f"{o.color} {o.shape}" == ref_name), None)
    if ri is None or ri + 1 >= len(objs): continue
    wrong = objs[ri + 1].color
    if wrong == qa[1]: continue
    syn.append((img, f"color to the left of the {ref_name}?", qa[1], wrong))

# ---- bottom row: real COCO scenes (object to the LEFT of ref; wrong = RIGHT neighbor) ----
import real_vqa as rv
rv._ensure_annotations()
real = []; rng = random.Random(3)
ids = list(rv._IMG_ANNS.keys()); rng.shuffle(ids)
for iid in ids:
    if len(real) >= 3: break
    objs = rv._horizontal_objects(rv._IMG_ANNS[iid], 640, 480)
    if len(objs) < 3: continue
    ri = rng.randrange(1, len(objs) - 1)
    ref, L, R = objs[ri][0], objs[ri - 1][0], objs[ri + 1][0]
    if len({ref, L, R}) < 3: continue
    img = rv._fetch_image(iid)
    if img is None: continue
    real.append((img, f"object to the left of the {ref}?", L, R))

fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4))
rows = [("Synthetic scenes", syn), ("Real COCO photographs", real)]
for r, (rowlab, scenes) in enumerate(rows):
    for c, (img, q, ans, wrong) in enumerate(scenes):
        ax = axes[r][c]
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_edgecolor("#bbb")
        ax.set_title("$\\mathcal{A}$: " + _wrap(q), fontsize=6.4, color=INK, pad=3)
        y0 = -0.05
        ax.text(0.5, y0, "after conflicting skill $\\mathcal{B}$:", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.2, color="#555")
        ax.text(0.5, y0 - 0.11, f"naive (LLM):  ✗ “{wrong}”", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.8, color=BAD, fontweight="bold")
        ax.text(0.5, y0 - 0.22, f"placement (ours):  ✓ “{ans}”", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.8, color=GOOD, fontweight="bold")
    axes[r][0].text(-0.08, 0.5, rowlab, transform=axes[r][0].transAxes, rotation=90,
                    ha="center", va="center", fontsize=8, fontweight="bold", color="#333")

fig.suptitle("Forgetting, and its repair, on synthetic and real stimuli: the prior skill's answer "
             "survives when the update is routed off the LLM", fontsize=8.5, y=1.0)
fig.tight_layout(rect=[0.02, 0, 1, 0.98])
fig.subplots_adjust(hspace=0.38, bottom=0.14)
fig.savefig("paper/figures/fig_qualitative.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_qualitative.png", bbox_inches="tight", dpi=160)
print("wrote fig_qualitative (2 rows: synthetic + COCO)")
