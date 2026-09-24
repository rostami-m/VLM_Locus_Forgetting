"""Controlled visual-reasoning testbed for the VLM continual-learning pilot.

This is the VLM analogue of the LLM project's synthetic multi-hop chains
(skills_hard.py). The design goal is identical: a *programmatically controllable*
task where we can dial FUNCTIONAL CONFLICT between two skills while holding the
input distribution (here, the rendered image) FIXED, so that any forgetting is
attributable to conflict, not to a distribution shift.

Each item is a scene: K colored geometric shapes placed on a coarse grid, drawn
with PIL (no pretraining priors on the exact configuration, parametric control
over shape/color/position/count). A scene yields several (question, answer) pairs;
two *skills* ask DIFFERENT questions over the SAME scene distribution.

Conflict axis (mirrors the LLM types):
  - SPATIAL DIRECTION conflict (analogue of LLM type C, the clean partial case):
      A (left)  : "What color is the shape immediately to the LEFT of the <ref>?"
      B (right) : "What color is the shape immediately to the RIGHT of the <ref>?"
    Same images, same readout format, partially-contradictory spatial computation.
  - COMPATIBLE control (analogue of type D):
      same question mapping as A, but rendered on a DISJOINT set of scenes
      (different random seed range). Same computation, new data -> should NOT forget.
  - READOUT conflict (analogue of type A, the total case; optional high-end point):
      A (color) : "What COLOR is the shape to the left of the <ref>?"
      B (shape) : "What SHAPE is the object to the left of the <ref>?"  (same locus,
                  contradictory readout target on the identical query position)

Everything is exact-match scored on a single word, exactly like the LLM testbed.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass

from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Visual vocabulary (kept small + unambiguous so a 2-7B VLM can perceive it,
# and so the *reasoning* — not raw perception — is what skills compete over).
# ---------------------------------------------------------------------------
COLORS = {
    "red":    (220, 30, 30),
    "green":  (30, 170, 60),
    "blue":   (40, 90, 220),
    "yellow": (240, 210, 40),
    "purple": (150, 50, 200),
    "orange": (240, 140, 30),
}
SHAPES = ["circle", "square", "triangle"]

IMG = 336          # LLaVA/CLIP native input is 336; Qwen handles arbitrary.
MARGIN = 28
CELL = 1           # logical grid handled below


@dataclass
class Obj:
    color: str
    shape: str
    col: int        # grid column (0..ncols-1), left->right
    row: int
    bright: bool = True   # perceptual attribute (see PERC conflict): bright vs muted


def _shade(rgb, bright: bool):
    """Apply a perceptual brightness level. muted = blend 55% toward mid-gray, a
    low-level appearance change the VISION encoder must perceive (used by PERC)."""
    if bright:
        return rgb
    g = 128
    return tuple(int(round(0.45 * c + 0.55 * g)) for c in rgb)


def _draw_shape(d: ImageDraw.ImageDraw, obj: Obj, box):
    x0, y0, x1, y1 = box
    fill = _shade(COLORS[obj.color], obj.bright)
    if obj.shape == "circle":
        d.ellipse([x0, y0, x1, y1], fill=fill)
    elif obj.shape == "square":
        d.rectangle([x0, y0, x1, y1], fill=fill)
    else:  # triangle
        d.polygon([(x0, y1), ((x0 + x1) // 2, y0), (x1, y1)], fill=fill)


def build_scene(rng: random.Random, n_obj: int = 4):
    """Place n_obj shapes left-to-right in distinct columns of a single row band.

    A single row keeps LEFT/RIGHT unambiguous (the cleanest spatial conflict).
    Returns (objects sorted by column, PIL.Image).
    """
    ncols = n_obj
    # distinct colors and a shape per object; all in one horizontal band.
    colors = rng.sample(list(COLORS), n_obj)
    shapes = [rng.choice(SHAPES) for _ in range(n_obj)]
    brights = [rng.random() < 0.5 for _ in range(n_obj)]   # per-object brightness
    objs = [Obj(colors[i], shapes[i], col=i, row=0, bright=brights[i])
            for i in range(n_obj)]

    img = Image.new("RGB", (IMG, IMG), (245, 245, 245))
    d = ImageDraw.Draw(img)
    band_w = (IMG - 2 * MARGIN) / ncols
    size = min(band_w * 0.62, 70)
    cy = IMG // 2
    # small vertical jitter so it isn't a perfect grid (robustness), but never
    # enough to change left/right ordering.
    for o in objs:
        cx = MARGIN + band_w * (o.col + 0.5)
        jy = rng.uniform(-18, 18)
        box = (cx - size / 2, cy + jy - size / 2, cx + size / 2, cy + jy + size / 2)
        _draw_shape(d, o, box)
    return objs, img


# ---------------------------------------------------------------------------
# Question generators (the "skills"). Each takes a scene and returns (q, a) or
# None if the scene cannot support the question (e.g. ref at the edge).
# ---------------------------------------------------------------------------

def _pick_ref(objs, rng, need_left, need_right):
    """Choose a reference object that has a neighbor on the required side(s)."""
    n = len(objs)
    lo = 1 if need_left else 0
    hi = n - (1 if need_right else 0)
    if lo >= hi:
        return None
    idx = rng.randrange(lo, hi)
    return idx


def q_left_color(objs, rng):
    i = _pick_ref(objs, rng, need_left=True, need_right=False)
    if i is None:
        return None
    ref = objs[i]
    return (f"What color is the shape immediately to the left of the {ref.color} {ref.shape}?",
            objs[i - 1].color)


def q_right_color(objs, rng):
    i = _pick_ref(objs, rng, need_left=False, need_right=True)
    if i is None:
        return None
    ref = objs[i]
    return (f"What color is the shape immediately to the right of the {ref.color} {ref.shape}?",
            objs[i + 1].color)


def q_left_shape(objs, rng):
    """Readout conflict partner for q_left_color: SAME query position (left of ref),
    contradictory readout target (shape instead of color)."""
    i = _pick_ref(objs, rng, need_left=True, need_right=False)
    if i is None:
        return None
    ref = objs[i]
    return (f"What shape is the object immediately to the left of the {ref.color} {ref.shape}?",
            objs[i - 1].shape)


def q_left_bright(objs, rng):
    """PERCEPTUAL base skill: report the BRIGHTNESS of the LEFT neighbor. The
    discriminative feature (bright vs muted rendering) is resolved in low-level
    vision, so the contested computation for the PERC conflict is in the vision
    encoder. Learnable to ~1.0 (it is a readout, not a forced inversion)."""
    i = _pick_ref(objs, rng, need_left=True, need_right=False)
    if i is None:
        return None
    ref = objs[i]
    return (f"Is the shape immediately to the left of the {ref.color} {ref.shape} "
            f"bright or muted? Answer bright or muted.",
            "bright" if objs[i - 1].bright else "muted")


def q_right_bright(objs, rng):
    """PERC conflict partner for q_left_bright: SAME perceptual feature
    (bright/muted), but read off the object on the OPPOSITE side (right vs left
    neighbor). This is the perceptual analogue of the DIR direction conflict:
    both skills are learnable to ~1.0, and they collide on which object's
    vision-resolved attribute to report -> tests whether the locus moves to vision
    WITHOUT the acquisition confound of a label inversion."""
    i = _pick_ref(objs, rng, need_left=False, need_right=True)
    if i is None:
        return None
    ref = objs[i]
    return (f"Is the shape immediately to the right of the {ref.color} {ref.shape} "
            f"bright or muted? Answer bright or muted.",
            "bright" if objs[i + 1].bright else "muted")


def q_right_shape(objs, rng):
    """Readout conflict partner for q_right_color AND direction partner for
    q_left_shape: SAME query position (right of ref), reads SHAPE. Added so a
    shared-content stream can extend past four skills (E9 stream-length sweep):
    it collides with right_color on readout and with left_shape on direction,
    all over the identical scenes."""
    i = _pick_ref(objs, rng, need_left=False, need_right=True)
    if i is None:
        return None
    ref = objs[i]
    return (f"What shape is the object immediately to the right of the {ref.color} {ref.shape}?",
            objs[i + 1].shape)


SKILLS = {
    "left_color":   q_left_color,    # base skill (A)
    "right_color":  q_right_color,   # DIRECTION conflict partner (C-style)
    "left_shape":   q_left_shape,    # READOUT conflict partner (A-style)
    "left_bright":  q_left_bright,   # PERCEPTUAL base skill (vision-resolved feature)
    "right_bright": q_right_bright,  # PERC conflict partner (positional, learnable)
    "right_shape":  q_right_shape,   # 6th shared-content skill for the stream-length sweep
}

# Conflict pairs, keyed like the LLM project's PAIR_BY_KEY.
PAIR_BY_KEY = {
    "DIR":  ("left_color", "right_color"),    # partial / direction conflict (reasoning)
    "RDT":  ("left_color", "left_shape"),     # total / readout conflict (reasoning, high end)
    "PERC": ("left_bright", "right_bright"),  # perceptual direction conflict (locus->vision test)
}

# Answer vocabulary per skill family, for robust scoring (see vlm_locus.score).
PERC_VOCAB = ["bright", "muted"]


def make_items(skill: str, n: int, seed: int, n_obj: int = 4):
    """Generate n (image, question, answer) items for a skill.

    `seed` ranges are how we realize the COMPATIBLE control: the conflict arm and
    the base skill share a seed range (same scenes); the compatible arm uses a
    DISJOINT seed range (same mapping, different scenes).
    """
    gen = SKILLS[skill]
    out = []
    q_idx = 0
    attempts = 0
    while len(out) < n and attempts < n * 20:
        rng = random.Random(seed * 100_000 + q_idx * 100 + n_obj)
        objs, img = build_scene(rng, n_obj=n_obj)
        qa = gen(objs, rng)
        q_idx += 1
        attempts += 1
        if qa is None:
            continue
        question, answer = qa
        out.append({
            "id": f"{skill}_s{seed}_{q_idx:04d}",
            "skill": skill,
            "image": img,
            "question": question,
            "answer": answer,
        })
    return out


# Non-overlapping train/eval split per skill, mirroring hard_train_eval_split.
def train_eval_split(skill: str, n_train: int, n_eval: int, base_seed: int = 42,
                     n_obj: int = 4):
    train = make_items(skill, n_train, seed=base_seed, n_obj=n_obj)
    ev = make_items(skill, n_eval, seed=base_seed + 1000, n_obj=n_obj)
    return train, ev


PROMPT_TEMPLATE = (
    "Look at the image and answer with a single word. {question}"
)


def build_prompt(question: str) -> str:
    return PROMPT_TEMPLATE.format(question=question)


if __name__ == "__main__":
    # Sanity preview: render a few scenes per skill, dump to scenes_preview/, and
    # verify the conflict pair shares images while answers differ.
    import os
    os.makedirs("scenes_preview", exist_ok=True)
    print("=== sample items per skill ===")
    for sk in SKILLS:
        items = make_items(sk, 3, seed=42)
        for it in items[:1]:
            print(f"{sk:12} Q: {it['question']}")
            print(f"{'':12} A: {it['answer']}")
            it["image"].save(f"scenes_preview/{sk}_example.png")

    print("\n=== PAIR CHECK: do conflict skills share scenes? (same seed) ===")
    for key, (a, b) in PAIR_BY_KEY.items():
        ia = make_items(a, 5, seed=7)
        ib = make_items(b, 5, seed=7)
        # compare by id-stripped seed/idx: same q_idx -> same underlying scene rng
        print(f"  {key}: {a} vs {b}")
        for x, y in list(zip(ia, ib))[:3]:
            print(f"     A[{x['answer']}]  B[{y['answer']}]  | "
                  f"Qsame_scene_seed={x['id'].split('_')[-1]==y['id'].split('_')[-1]}")
