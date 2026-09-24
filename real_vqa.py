"""Real-data bridge: spatial-relation VQA on REAL COCO photos.

The real-image analogue of the synthetic DIR/RDT conflicts (vis_skills.py). We
build (image, question, answer) items from COCO val2017 object annotations:

  base skill (left) : "What object is immediately to the LEFT of the <ref>?"  -> <name>
  conflict (right)  : "What object is immediately to the RIGHT of the <ref>?" -> <name>
  compatible        : same mapping as base, on a DISJOINT set of images.

Both skills are over the SAME real images and the SAME readout format; they differ
only in the spatial direction queried — a genuine computational conflict on real
pixels (mirrors DIR). This tests whether the LLM-locus result transfers off the
synthetic testbed.

Objects are referenced by their COCO category name (person, car, dog, ...). We pick
scenes with >=3 well-separated objects in a horizontal band so LEFT/RIGHT is
unambiguous, and answers are single category words scored by exact match.

Data: downloads COCO val2017 images + instances_val2017.json on first use
(controlled by the COCO_DIR env var; default ~/.cache/vlm_locus/coco). To keep it light we fetch
only the annotation json (241MB) and the specific images we sample (a few hundred
KB each) directly from the COCO image CDN, so no 1GB image-zip download is needed.
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
from pathlib import Path

from PIL import Image

COCO_DIR = Path(os.environ.get("COCO_DIR",
                               str(Path.home() / ".cache" / "vlm_locus" / "coco")))
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_JSON_URL = ("https://huggingface.co/datasets/merve/coco/resolve/main/"
                "annotations/instances_val2017.json")  # direct json mirror
IMG_CDN = "http://images.cocodataset.org/val2017/{:012d}.jpg"

_CATS = None
_IMG_ANNS = None


def _ensure_annotations():
    """Load COCO val2017 instance annotations, downloading the json if needed."""
    global _CATS, _IMG_ANNS
    if _IMG_ANNS is not None:
        return
    COCO_DIR.mkdir(parents=True, exist_ok=True)
    ann_path = COCO_DIR / "instances_val2017.json"
    if not ann_path.exists():
        print(f"[real_vqa] downloading COCO annotations -> {ann_path}", flush=True)
        urllib.request.urlretrieve(ANN_JSON_URL, ann_path)
    data = json.loads(ann_path.read_text())
    _CATS = {c["id"]: c["name"] for c in data["categories"]}
    anns = {}
    for a in data["annotations"]:
        if a.get("iscrowd"):
            continue
        anns.setdefault(a["image_id"], []).append(a)
    _IMG_ANNS = anns


def _fetch_image(image_id: int) -> Image.Image | None:
    COCO_DIR.mkdir(parents=True, exist_ok=True)
    p = COCO_DIR / f"{image_id:012d}.jpg"
    if not p.exists():
        try:
            urllib.request.urlretrieve(IMG_CDN.format(image_id), p)
        except Exception:
            return None
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        return None


def _horizontal_objects(anns, img_w, img_h):
    """Return objects (name, cx) sorted left->right that are (a) reasonably sized,
    (b) roughly in the same vertical band, (c) distinct categories, so LEFT/RIGHT
    of a reference is unambiguous. Returns [] if the scene doesn't qualify."""
    objs = []
    for a in anns:
        x, y, w, h = a["bbox"]
        if w * h < 0.01 * img_w * img_h:        # skip tiny objects
            continue
        cx, cy = x + w / 2, y + h / 2
        objs.append((_CATS[a["category_id"]], cx, cy, w * h))
    # keep the largest instance per category (dedupe categories)
    best = {}
    for name, cx, cy, area in objs:
        if name not in best or area > best[name][2]:
            best[name] = (cx, cy, area)
    items = [(n, v[0], v[1]) for n, v in best.items()]
    if len(items) < 3:
        return []
    # require objects to share a vertical band (so left/right is the salient axis)
    items.sort(key=lambda t: t[2])              # by cy
    med_cy = items[len(items) // 2][2]
    band = [t for t in items if abs(t[2] - med_cy) < 0.30 * img_h]
    if len(band) < 3:
        return []
    band.sort(key=lambda t: t[1])               # left -> right by cx
    return [(n, cx) for (n, cx, cy) in band]


def _make_items(direction: str, n: int, seed: int):
    """direction in {'left','right'}. Generates n items from distinct COCO images."""
    _ensure_annotations()
    rng = random.Random(seed)
    image_ids = list(_IMG_ANNS.keys())
    rng.shuffle(image_ids)
    out = []
    for iid in image_ids:
        if len(out) >= n:
            break
        img = None
        objs = _horizontal_objects(_IMG_ANNS[iid], 640, 480)
        if not objs:
            continue
        # choose a reference with a neighbor on the required side
        lo = 1 if direction == "left" else 0
        hi = len(objs) - (1 if direction == "right" else 0)
        if lo >= hi:
            continue
        ridx = rng.randrange(lo, hi)
        ref = objs[ridx][0]
        left_obj = objs[ridx - 1][0]
        right_obj = objs[ridx + 1][0] if ridx + 1 < len(objs) else None
        # Need BOTH neighbors so the two candidates are well-defined and the
        # left/right conflict gives opposite answers from the SAME option set.
        if ridx - 1 < 0 or right_obj is None:
            continue
        if left_obj == right_obj or left_obj == ref or right_obj == ref:
            continue
        ans = left_obj if direction == "left" else right_obj
        img = _fetch_image(iid)
        if img is None:
            continue
        side = "left" if direction == "left" else "right"
        # CLOSED binary choice: present both neighbors as options (order fixed by
        # name so it is not a positional giveaway) -> learnable to high accuracy
        # while remaining a genuine spatial-direction conflict on real pixels.
        opts = sorted([left_obj, right_obj])
        out.append({
            "id": f"coco_{iid}_{direction}",
            "skill": f"coco_{direction}",
            "image": img,
            "question": (f"In the image, which object is immediately to the {side} "
                         f"of the {ref}: the {opts[0]} or the {opts[1]}? "
                         f"Answer with one of those two object names."),
            "answer": ans,
        })
    return out


def _make_presence(which: str, n: int, seed: int):
    """J4 second real conflict type — ATTRIBUTE/READOUT on real images: is a given
    object present-left or present-right of the reference? which in {left,right}.
    Uses the same horizontal-object extraction; binary yes/no on a real photo.
    This is the real analogue of the RDT readout flip (same image+question stem,
    the two skills demand the opposite side's verdict)."""
    _ensure_annotations()
    rng = random.Random(seed + 777)
    ids = list(_IMG_ANNS.keys()); rng.shuffle(ids)
    out = []
    for iid in ids:
        if len(out) >= n: break
        objs = _horizontal_objects(_IMG_ANNS[iid], 640, 480)
        if len(objs) < 3: continue
        ri = rng.randrange(1, len(objs)-1)
        ref = objs[ri][0]
        left_n, right_n = objs[ri-1][0], objs[ri+1][0]
        if left_n == right_n or ref in (left_n, right_n): continue
        # Query the SAME target with both skills; answer = actual side membership, so
        # coco_pres_left and coco_pres_right ALWAYS give opposite answers on a scene
        # (genuine conflict). Alternate target side by index parity for yes/no balance.
        target = left_n if (len(out) % 2 == 0) else right_n
        on_left = (target == left_n)
        ans = "yes" if ((which == "left") == on_left) else "no"
        img = _fetch_image(iid)
        if img is None: continue
        out.append({"id": f"coco_{iid}_{which}_pres", "skill": f"coco_pres_{which}",
                    "image": img,
                    "question": (f"In the image, is the {target} to the {which} of the "
                                 f"{ref}? Answer yes or no."),
                    "answer": ans})
    return out


def _make_flip(polarity: str, n: int, seed: int):
    """K3 GENUINELY-DESTRUCTIVE real conflict — LABEL FLIP (real analogue of the
    synthetic RDT / the parent project's SST-2 flip). IDENTICAL image + IDENTICAL
    question ('is <target> to the left of <ref>?'); polarity='true' answers
    truthfully, polarity='flip' answers the CONTRADICTORY label. Same input, opposite
    required output -> maximal, guaranteed conflict (unlike the absorbed RPRES)."""
    _ensure_annotations()
    rng = random.Random(seed + 555)
    ids = list(_IMG_ANNS.keys()); rng.shuffle(ids)
    out = []
    for iid in ids:
        if len(out) >= n: break
        objs = _horizontal_objects(_IMG_ANNS[iid], 640, 480)
        if len(objs) < 3: continue
        ri = rng.randrange(1, len(objs)-1)
        ref = objs[ri][0]
        left_n, right_n = objs[ri-1][0], objs[ri+1][0]
        if left_n == right_n or ref in (left_n, right_n): continue
        target = left_n if (len(out) % 2 == 0) else right_n
        truth = "yes" if target == left_n else "no"     # is target to the LEFT of ref?
        ans = truth if polarity == "true" else ("no" if truth == "yes" else "yes")
        img = _fetch_image(iid)
        if img is None: continue
        out.append({"id": f"coco_{iid}_{polarity}_flip", "skill": f"coco_flip_{polarity}",
                    "image": img,
                    "question": (f"In the image, is the {target} to the left of the "
                                 f"{ref}? Answer yes or no."),
                    "answer": ans})
    return out


# Skill registry mirrors vis_skills so vlm_locus can drive it uniformly.
SKILLS = {"coco_left": "left", "coco_right": "right",
          "coco_pres_left": ("pres", "left"), "coco_pres_right": ("pres", "right"),
          "coco_flip_true": ("flip", "true"), "coco_flip_flip": ("flip", "flip")}
PAIR_BY_KEY = {
    "RDIR": ("coco_left", "coco_right"),            # Real DIRection conflict
    "RPRES": ("coco_pres_left", "coco_pres_right"),  # Real presence/readout conflict (J4, absorbed)
    "RFLIP": ("coco_flip_true", "coco_flip_flip"),   # Real LABEL-FLIP (K3, guaranteed destructive)
}


def make_items(skill: str, n: int, seed: int, n_obj: int = 4):
    spec = SKILLS[skill]
    if isinstance(spec, tuple) and spec[0] == "pres":
        return _make_presence(spec[1], n, seed)
    if isinstance(spec, tuple) and spec[0] == "flip":
        return _make_flip(spec[1], n, seed)
    return _make_items(spec, n, seed)


def train_eval_split(skill: str, n_train: int, n_eval: int, base_seed: int = 42,
                     n_obj: int = 4):
    tr = make_items(skill, n_train, seed=base_seed)
    ev = make_items(skill, n_eval, seed=base_seed + 1000)
    return tr, ev


if __name__ == "__main__":
    # sanity: build a few items and verify the conflict gives different answers
    a = make_items("coco_left", 5, seed=1)
    b = make_items("coco_right", 5, seed=1)
    print(f"left items: {len(a)}, right items: {len(b)}")
    for it in a[:3]:
        print("L:", it["question"], "->", it["answer"])
    for it in b[:3]:
        print("R:", it["question"], "->", it["answer"])
