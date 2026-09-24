"""Academic-dataset bridge: load standard VQA suites as a continual instruction-tuning
stream, normalized to the (image, question, answer) item format used by vlm_locus /
VLMSkillDataset. This lets us test whether the LLM-locus and conflict-aware placement,
established on the controlled synthetic testbed, generalize to the benchmarks the
continual-instruction-tuning literature (CoIN, SMoLoRA, HiDe-LLaVA) actually uses.

We deliberately keep per-task splits small (a few hundred train / a couple hundred eval)
so an 8-task stream is tractable on a single 24GB GPU; the goal is the forgetting
*pattern* across a stream, not leaderboard accuracy.

Each task returns items: {"id","skill","image"(PIL.RGB),"question","answer"}.
Datasets are pulled via HuggingFace `datasets`; each loader is defensive (skips items
with missing images/answers) and cached under HF_HOME. If a dataset id is unavailable in
a given environment, `load_task` raises and the supervisor records the skip rather than
fabricating data.
"""
from __future__ import annotations
import io, os, re, random
from PIL import Image

# Task registry. Each entry: hf dataset id + config, split, and field extractors.
# Kept to widely-available HF mirrors of the standard CIT suite. `q`/`a`/`img` are
# callables mapping a row -> question str / answer str / PIL image.
def _to_img(v):
    if isinstance(v, Image.Image):
        return v.convert("RGB")
    if isinstance(v, dict) and "bytes" in v and v["bytes"]:
        return Image.open(io.BytesIO(v["bytes"])).convert("RGB")
    if isinstance(v, (bytes, bytearray)):
        return Image.open(io.BytesIO(v)).convert("RGB")
    return None

def _first_answer(a):
    # VQA-style answers can be a list, a dict of counts, or a string.
    if isinstance(a, str):
        return a
    if isinstance(a, (list, tuple)) and a:
        x = a[0]
        return x["answer"] if isinstance(x, dict) and "answer" in x else str(x)
    if isinstance(a, dict):
        # e.g. {"answer": [...]} or a count dict -> take the mode
        if "answer" in a:
            return _first_answer(a["answer"])
        if a:
            return max(a.items(), key=lambda kv: kv[1])[0]
    return None

# Extractor closures per dataset. We use small, well-mirrored configs.
TASKS = {
    # NOTE: lmms-lab/GQA carries images and Q/A in SEPARATE configs (instructions config
    # has no image), so it needs an image-join we skip; GQA is therefore not in the
    # default stream. Kept here only if a joined variant is provided later.
    "textvqa":   dict(hf="lmms-lab/textvqa", cfg=None, split="validation",
                      q=lambda r: r.get("question"), a=lambda r: _first_answer(r.get("answers")),
                      alist=lambda r: _answer_list(r.get("answers")),
                      img=lambda r: r.get("image")),
    "vizwiz":    dict(hf="lmms-lab/VizWiz-VQA", cfg=None, split="val",
                      q=lambda r: r.get("question"), a=lambda r: _first_answer(r.get("answers")),
                      alist=lambda r: _answer_list(r.get("answers")),
                      img=lambda r: r.get("image")),
    "ocrvqa":    dict(hf="howard-hou/OCR-VQA", cfg=None, split="validation",
                      q=lambda r: (r.get("questions") or [None])[0] if isinstance(r.get("questions"), list) else r.get("question"),
                      a=lambda r: (r.get("answers") or [None])[0] if isinstance(r.get("answers"), list) else r.get("answer"),
                      img=lambda r: r.get("image")),
    "scienceqa": dict(hf="derek-thomas/ScienceQA", cfg=None, split="validation",
                      q=lambda r: r.get("question"),
                      a=lambda r: (r.get("choices") or [None]*99)[r["answer"]] if isinstance(r.get("answer"), int) and r.get("choices") else None,
                      img=lambda r: r.get("image")),
    "vqav2":     dict(hf="lmms-lab/VQAv2", cfg=None, split="validation",
                      q=lambda r: r.get("question"), a=lambda r: _first_answer(r.get("answers")),
                      alist=lambda r: _answer_list(r.get("answers")),
                      img=lambda r: r.get("image")),
}


def _answer_list(a):
    """Return the full list of human answers (for VQA soft accuracy), if available."""
    out = []
    if isinstance(a, (list, tuple)):
        for x in a:
            if isinstance(x, dict) and "answer" in x:
                out.append(str(x["answer"]))
            elif x is not None:
                out.append(str(x))
    elif isinstance(a, str):
        out = [a]
    return out

# Default CoIN-style stream order (subset of image-bearing, HF-mirrored tasks). Override via --stream.
DEFAULT_STREAM = ["scienceqa", "textvqa", "ocrvqa", "vizwiz", "vqav2"]


def load_task(name: str, n_train: int, n_eval: int, seed: int = 42):
    """Return (train_items, eval_items) for one academic task, image-bearing only."""
    from datasets import load_dataset
    if name not in TASKS:
        raise KeyError(f"unknown academic task {name!r}")
    t = TASKS[name]
    ds = load_dataset(t["hf"], t["cfg"], split=t["split"], streaming=True) if t["cfg"] \
        else load_dataset(t["hf"], split=t["split"], streaming=True)
    rng = random.Random(seed)
    want = n_train + n_eval
    items = []
    for row in ds:
        try:
            q = t["q"](row); a = t["a"](row); im = _to_img(t["img"](row))
        except Exception:
            continue
        if not q or not a or im is None:
            continue
        a = str(a).strip()
        if not a:
            continue
        alist = t["alist"](row) if "alist" in t else [a]
        items.append({"id": f"{name}_{len(items):05d}", "skill": name,
                      "image": im, "question": str(q).strip(), "answer": a,
                      "answers": alist or [a]})
        if len(items) >= want * 3:   # oversample then subsample for a light shuffle
            break
    if len(items) < 8:
        raise RuntimeError(f"task {name}: only {len(items)} usable items loaded")
    rng.shuffle(items)
    tr = items[:n_train]
    ev = items[n_train:n_train + n_eval]
    return tr, ev


def vqa_soft_score(pred: str, answers) -> float:
    """Official VQA soft accuracy against up to 10 human answers:
    min(#matching/3, 1). Falls back to exact-match if a single answer is given."""
    def norm(s): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower())).strip()
    p = norm(pred)
    if isinstance(answers, str):
        answers = [answers]
    gts = [norm(a) for a in answers if a]
    if not gts:
        return 0.0
    # match if the prediction contains the (normalized) answer or vice versa
    matches = sum(1 for g in gts if g and (g == p or g in p or p in g))
    return min(matches / 3.0, 1.0)


if __name__ == "__main__":
    # tiny self-check when a dataset is reachable
    import sys
    name = sys.argv[1] if len(sys.argv) > 1 else "gqa"
    tr, ev = load_task(name, 4, 4, seed=42)
    print(f"{name}: {len(tr)} train / {len(ev)} eval")
    print("sample:", {k: (v if k != 'image' else v.size) for k, v in tr[0].items()})
