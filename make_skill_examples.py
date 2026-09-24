"""Fig — intuitive, real-photo illustration of what a *skill* is and why a *conflict*
between two skills causes forgetting. Explanatory schematic (no new data): two real COCO
photographs, each carrying a pair of skills that share every pixel and the same perception
but demand a different final answer. LEFT photo = a DIRECTION conflict (same reference,
opposite side); RIGHT photo = a READOUT conflict (same reference position, different thing
to report: identity vs. count). A caption strip explains why a shared adapter that writes to
the LLM must overwrite the prior skill's answer. Questions/answers are derived from COCO
object annotations so they are literally correct for the shown image."""
import os, random
os.environ.setdefault("COCO_DIR", "/tmp/coco")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import real_vqa as rv


def _trim_borders(img):
    """Crop uniform (e.g. black letterbox) borders so panels are not padded."""
    arr = np.asarray(img)
    if arr.ndim != 3:
        return arr
    gray = arr[..., :3].mean(axis=2)
    rows = np.where(np.abs(gray - gray[0, 0]).mean(axis=1) > 3)[0]
    cols = np.where(np.abs(gray - gray[0, 0]).mean(axis=0) > 3)[0]
    if len(rows) and len(cols):
        arr = arr[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    return arr

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
A_COL = "#1b7f79"   # skill A (teal)
B_COL = "#c0392b"   # skill B (red)
INK = "#222"

rv._ensure_annotations()
rng = random.Random(11)
ids = list(rv._IMG_ANNS.keys()); rng.shuffle(ids)

# a small set of concrete, picturable reference categories, so the running examples read
# naturally to a human (avoid abstract refs like "dining table").
NICE = {"person", "cat", "dog", "car", "bus", "chair", "cup", "bottle", "bowl",
        "cake", "pizza", "clock", "bird", "horse", "laptop", "tv", "vase",
        "wine glass", "sandwich", "book", "umbrella", "bicycle", "traffic light"}


def _landscape(iid):
    img = rv._fetch_image(iid)
    if img is None or img.size[0] < img.size[1]:   # keep landscape so panels balance
        return None
    return img


# collect two usable scenes: each needs an interior reference with distinct neighbours,
# and >=2 objects on the left so the readout (identity vs count) conflict is non-trivial.
dir_scene = None   # (img, ref, L, R)
rdt_scene = None   # (img, ref, leftnames)
for iid in ids:
    objs = rv._horizontal_objects(rv._IMG_ANNS[iid], 640, 480)
    if len(objs) < 3:
        continue
    names = [n for (n, cx) in objs]
    if dir_scene is None:
        ri = len(objs) // 2                       # an interior reference
        ref, L, R = names[ri], names[ri - 1], names[ri + 1]
        if len({ref, L, R}) == 3 and ref in NICE:
            img = _landscape(iid)
            if img is not None:
                dir_scene = (img, ref, L, R)
                continue
    if rdt_scene is None:
        # a reference with >=2 distinct, picturable objects to its left, so the two
        # queried attributes (identity of the nearest vs. count) genuinely differ.
        for ri in range(2, len(objs)):
            left = [n for n in names[:ri] if n in NICE]
            if len(set(left)) >= 2 and names[ri] not in left and names[ri] in NICE:
                img = _landscape(iid)
                if img is not None:
                    rdt_scene = (img, names[ri], left)
                break
    if dir_scene and rdt_scene:
        break

assert dir_scene and rdt_scene, "could not find two suitable COCO scenes"

fig = plt.figure(figsize=(7.2, 4.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.34], hspace=0.12, wspace=0.16)


def draw_photo(col, img, title):
    ax = fig.add_subplot(gs[0, col])
    ax.imshow(_trim_borders(img)); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#bbb")
    ax.set_title(title, fontsize=9.2, fontweight="bold", pad=5)
    return ax


def qa_block(col, qA, aA, qB, aB, note):
    ax = fig.add_subplot(gs[1, col]); ax.axis("off")
    ax.text(0.0, 0.92, f"skill $\\mathcal{{A}}$:  {qA}", fontsize=7.0, color=A_COL,
            va="top", transform=ax.transAxes)
    ax.text(0.06, 0.72, f"$\\rightarrow$ {aA}", fontsize=7.4, color=A_COL,
            fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0.0, 0.48, f"skill $\\mathcal{{B}}$:  {qB}", fontsize=7.0, color=B_COL,
            va="top", transform=ax.transAxes)
    ax.text(0.06, 0.28, f"$\\rightarrow$ {aB}", fontsize=7.4, color=B_COL,
            fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0.0, 0.04, note, fontsize=6.4, style="italic", color="#555",
            va="top", transform=ax.transAxes)


# ---- LEFT: direction conflict ----
img, ref, L, R = dir_scene
draw_photo(0, img, "A direction conflict (where to look)")
qa_block(0,
         f"what is to the LEFT of the {ref}?", f"“{L}”",
         f"what is to the RIGHT of the {ref}?", f"“{R}”",
         "same photo, same reference; only the side flips")

# ---- RIGHT: readout conflict ----
img, ref, left = rdt_scene
left_name = left[-1]                              # nearest object on the left
n_left = len(left)
draw_photo(1, img, "A readout conflict (what to report)")
qa_block(1,
         f"what is just LEFT of the {ref}?", f"“{left_name}”",
         f"how many objects are LEFT of the {ref}?", f"“{n_left}”",
         "same photo, same region; only the queried attribute changes")

fig.suptitle("A “skill” is one question rule applied across images; two skills "
             "“conflict” when they share the input but demand different answers",
             fontsize=8.8, y=0.995)

# bottom explanatory strip spanning the width
fig.text(0.5, -0.02,
         "Why this forgets: both skills reuse the same perception and locate the same reference, "
         "disagreeing only in the final read-out the LLM emits. A shared adapter that learns "
         "$\\mathcal{B}$ at that read-out site must overwrite $\\mathcal{A}$'s answer — so the "
         "prior skill is forgotten precisely at the language backbone.",
         ha="center", va="top", fontsize=6.9, color=INK, wrap=True)

fig.savefig("paper/figures/fig_skill_examples.pdf", bbox_inches="tight")
fig.savefig("paper/figures/fig_skill_examples.png", bbox_inches="tight", dpi=170)
print("wrote fig_skill_examples (2 real COCO conflicts):",
      f"DIR ref={dir_scene[1]}", f"RDT ref={rdt_scene[1]} nleft={len(rdt_scene[2])}")
