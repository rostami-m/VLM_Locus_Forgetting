"""Cross-modal locus pilot for VLM continual learning.

VLM analogue of the LLM project's capacity_control.py. The LLM result was:
forgetting from a conflicting skill is LOCALIZED to the shared-computation locus
(a LAYER BAND) and is placement-controllable. A VLM is not one homogeneous stack
but three structurally distinct modules:

    vision encoder  ->  projector/connector  ->  LLM backbone

so the locus question becomes CROSS-MODAL: when a conflicting visual-reasoning
skill is learned, does forgetting bite in the vision encoder, the projector, or
the LLM? We test it the same way the LLM paper did: place a LoRA adapter on ONE
module, train base skill A -> eval, train conflicting skill B on the SAME adapter
-> re-eval A. forgetting = acc_A_before - acc_A_after, reported alongside
`acquired` (skill-B accuracy) so we never credit a no-forget that is really a
no-learn.

Arms:
  --place {vision, projector, llm}   which module gets the LoRA  (the locus knob)
  --pair  {DIR, RDT}                 conflict type (direction / readout)
  --arm   {conflict, compatible}     compatible = same mapping, disjoint scenes
                                     (control that should NOT forget)

Usage (one job, mirrors capacity_control.py's CLI):
  python vlm_locus.py --model llava --pair DIR --arm conflict --place llm \
      --seed 42 --device cuda --out results/pilot.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

import vis_skills
from vis_skills import build_prompt, COLORS, SHAPES
# PAIR_BY_KEY / train_eval_split are resolved per --testbed in main(); default synthetic.
PAIR_BY_KEY = vis_skills.PAIR_BY_KEY
train_eval_split = vis_skills.train_eval_split

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    raise SystemExit("peft required (pip install peft)")

RESULTS_DIR = Path(__file__).parent / "results"

# closed-label vocabulary of the synthetic testbed: any generation that contains
# none of these is a MALFORMED (non-label) output, tracked separately from a wrong
# label so that an accuracy drop can be attributed to a changed judgment rather
# than to the model ceasing to emit a valid label.
LABEL_VOCAB = list(COLORS) + list(SHAPES) + ["bright", "muted", "yes", "no"]


def set_global_seed(seed: int):
    """Seed EVERY source of randomness a cell depends on.

    Before this existed, `--seed` only drove scene generation: LoRA init,
    lora_dropout and the DataLoader shuffle all drew from the unseeded global
    RNG, so re-running the same cell gave different numbers. Call this once at
    the top of every runner's main().
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def seeded_generator(seed: int):
    """torch.Generator for DataLoader shuffling, so batch order is reproducible."""
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


# ---------------------------------------------------------------------------
# Model registry. Each entry knows: HF id, the processor/model classes, and
# regexes that select LoRA target modules for each of the three placement arms.
# The regexes are matched against module names; we VERIFY (assert) that every
# placement selects a non-empty, module-correct set, borrowing the LLM project's
# "never trust the config, verify the targeting" rigor.
# ---------------------------------------------------------------------------
MODELS = {
    "llava": {
        "hf": "llava-hf/llava-1.5-7b-hf",
        "kind": "llava",
        # module-name substrings that identify each sub-network in llava-1.5-hf
        "vision_marker":    "vision_tower",
        "projector_marker": "multi_modal_projector",
        "llm_marker":       "language_model",
        "lin_proj": ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    },
    "qwen2vl": {
        "hf": "Qwen/Qwen2-VL-2B-Instruct",
        "kind": "qwen2vl",
        "vision_marker":    "visual",          # vision transformer
        "projector_marker": "merger",          # patch merger acts as connector
        "llm_marker":       "model.layers",     # text decoder
        "lin_proj": ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    },
    # Third family (generality). SmolVLM (Idefics3-based) has a clean 3-part split:
    # model.vision_model (SigLIP) -> model.connector (pixel-shuffle MLP) ->
    # model.text_model (SmolLM2). Markers verified at runtime by select_targets.
    "smolvlm": {
        "hf": "HuggingFaceTB/SmolVLM-Instruct",
        "kind": "smolvlm",
        "vision_marker":    "vision_model",
        "projector_marker": "connector",
        "llm_marker":       "text_model",
        "lin_proj": ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    },
    # ---- Journal extension J1: model & scale sweep (markers auto-verified at runtime;
    #      if a marker mismatches this transformers version, discover_markers() fixes it) ----
    "qwen25vl7b": {
        "hf": "Qwen/Qwen2.5-VL-7B-Instruct", "kind": "auto",
        "vision_marker": "visual", "projector_marker": "merger", "llm_marker": "model.language_model",
        "lin_proj": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    },
    # PaliGemma (SigLIP vision + Gemma LLM) — clean HF support, distinct family.
    # (Replaced InternVL2-8B, whose custom processor lacks a standard .tokenizer.)
    "paligemma": {
        "hf": "google/paligemma-3b-mix-224", "kind": "auto",
        "vision_marker": "vision_tower", "projector_marker": "multi_modal_projector",
        "llm_marker": "language_model",
        "lin_proj": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    },
    "llavanext7b": {
        "hf": "llava-hf/llava-v1.6-mistral-7b-hf", "kind": "auto",
        "vision_marker": "vision_tower", "projector_marker": "multi_modal_projector",
        "llm_marker": "language_model",
        "lin_proj": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    },
    "idefics2": {
        "hf": "HuggingFaceM4/idefics2-8b", "kind": "auto",
        "vision_marker": "vision_model", "projector_marker": "connector", "llm_marker": "text_model",
        "lin_proj": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    },
}


# Acceptable Linear leaf names across CLIP-ViT, Qwen-ViT, and LLM decoders.
# (CLIP: q/k/v/out_proj, fc1/fc2; Qwen-ViT: qkv, proj, fc1/fc2; LLM: *_proj.)
LINEAR_LEAVES = {
    "q_proj", "k_proj", "v_proj", "o_proj", "out_proj",
    "gate_proj", "up_proj", "down_proj",
    "qkv", "proj", "fc1", "fc2",
}


def discover_markers(model, cfg):
    """Verify the configured markers select Linear modules; if any is empty, try to
    auto-detect a working substring for that sub-network. Mutates and returns cfg.
    Makes the registry robust to transformers-version renames across new models."""
    def count(marker):
        if not marker:
            return 0
        return sum(1 for n, m in model.named_modules()
                   if isinstance(m, torch.nn.Linear) and marker in n)

    llm_cands = ["language_model", "model.language_model", "text_model", "model.layers"]
    vis_cands = ["vision_tower", "vision_model", "visual", "vision"]
    proj_cands = ["multi_modal_projector", "connector", "merger", "mlp1", "projector"]
    for key, cands in (("llm_marker", llm_cands), ("vision_marker", vis_cands),
                       ("projector_marker", proj_cands)):
        if count(cfg.get(key)) == 0:
            for c in cands:
                if count(c) > 0:
                    print(f"  [discover] {key}: {cfg.get(key)!r} -> {c!r}", flush=True)
                    cfg[key] = c
                    break
    return cfg


def select_targets(model, cfg, place):
    """Return explicit, MUTUALLY EXCLUSIVE target_module names for a placement arm.

    Each placement selects Linear modules whose qualified name (a) sits in the
    requested sub-network and (b) is a recognized projection layer. The vision
    arm explicitly EXCLUDES the projector marker, because in some VLMs (e.g.
    Qwen2-VL) the projector/merger lives *under* the vision namespace and must
    not be double-counted. Returns (targets, marker) so the caller can verify.
    """
    proj_marker = cfg["projector_marker"]
    vis_marker = cfg["vision_marker"]
    # 'nonllm' = the conflict-aware MITIGATION arm: route the new skill's LoRA to
    # the vision encoder + projector (everything EXCEPT the LLM locus).
    if place == "nonllm":
        targets = []
        for name, mod in model.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            in_vis = vis_marker in name
            in_proj = proj_marker in name
            if not (in_vis or in_proj):
                continue
            if in_proj or name.split(".")[-1] in LINEAR_LEAVES:
                targets.append(name)
        return targets, f"{vis_marker}|{proj_marker}"

    marker = {"vision": cfg["vision_marker"],
              "projector": cfg["projector_marker"],
              "llm": cfg["llm_marker"]}[place]
    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if marker not in name:
            continue
        if place == "vision" and proj_marker in name:
            continue  # don't let the projector leak into the vision arm
        if place == "projector":
            targets.append(name)            # take all projector Linears
        elif name.split(".")[-1] in LINEAR_LEAVES:
            targets.append(name)
    return targets, marker


def _lora_params(model, name, rank):
    """Trainable params a rank-`rank` LoRA adds to a Linear: r*(in+out)."""
    mod = dict(model.named_modules())[name]
    return rank * (mod.in_features + mod.out_features)


def match_budget(model, targets, rank, budget):
    """Subsample `targets` (evenly across the list) so total LoRA params <= budget.

    Used by the capacity-control experiment: cap a high-capacity module (e.g. the
    LLM) to a smaller module's parameter budget, so any residual forgetting
    difference isolates LOCUS from CAPACITY (mirrors capacity_control.py's
    parameter-matched bands in the LLM project). Returns the kept subset.
    """
    costs = [(t, _lora_params(model, t, rank)) for t in targets]
    # greedily add evenly-spaced modules until the next would exceed budget
    order = list(range(len(costs)))
    # spread: interleave so we don't take only the first contiguous block
    order.sort(key=lambda i: (i % 7, i))
    kept, total = [], 0
    for i in order:
        t, c = costs[i]
        if total + c <= budget:
            kept.append(t); total += c
    # preserve original order for readability
    kept = [t for t in targets if t in set(kept)]
    return kept, total


ATTN_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "qkv", "proj"}
MLP_LEAVES = {"gate_proj", "up_proj", "down_proj", "fc1", "fc2"}


def locus_budget(model, cfg, place, rank=16, targets_filter="both"):
    """Exact LoRA trainable-parameter count a rank-`rank` adapter would have at `place`.

    Used by --budget-from so the capacity-matched control computes the reference
    module's budget IN-PROCESS on the same model; the previous workflow required a
    supervisor to pass --budget by hand, which is how the Qwen2.5-VL capacity
    control silently ran UNCAPPED.
    """
    discover_markers(model, cfg)
    targets, _ = select_targets(model, cfg, place)
    if targets_filter != "both":
        leaves = ATTN_LEAVES if targets_filter == "attn" else MLP_LEAVES
        targets = [t for t in targets if t.split(".")[-1] in leaves]
    assert targets, f"no targets to size a budget for place={place}"
    return sum(_lora_params(model, t, rank) for t in targets)


def apply_lora(model, cfg, place, rank=16, alpha=None, budget=None, dora=False,
               targets_filter="both"):
    """Attach a LoRA adapter confined to `place`.

    alpha defaults to 2*rank (the paper's stated alpha=2r); previously the default
    was a hard-coded 32, so rank sweeps silently varied the effective scaling
    alpha/r by 8x.
    """
    if alpha is None:
        alpha = 2 * rank
    discover_markers(model, cfg)
    targets, marker = select_targets(model, cfg, place)
    assert targets, f"no LoRA targets found for place={place} (marker={marker!r})"
    # B1 sweep: restrict to attention-only or MLP-only projection leaves
    if targets_filter != "both":
        leaves = ATTN_LEAVES if targets_filter == "attn" else MLP_LEAVES
        targets = [t for t in targets if t.split(".")[-1] in leaves]
        assert targets, f"no {targets_filter} targets for place={place}"
    # verify targeting: every selected module lives in one of the requested nets
    markers = marker.split("|")
    bad = [t for t in targets if not any(m in t for m in markers)]
    assert not bad, f"targets outside {marker}: {bad[:3]}"
    # the nonllm mitigation arm must NOT touch the LLM
    if place == "nonllm":
        leaked = [t for t in targets if cfg["llm_marker"] in t]
        assert not leaked, f"nonllm arm leaked into LLM: {leaked[:3]}"
    achieved = None
    if budget is not None:
        targets, achieved = match_budget(model, targets, rank, budget)
        assert targets, f"budget {budget} too small for any rank-{rank} module in {place}"
        assert achieved <= budget, (
            f"capacity cap violated: achieved {achieved:,} > budget {budget:,}")
    lkw = dict(r=rank, lora_alpha=alpha, target_modules=targets, lora_dropout=0.05, bias="none")
    if dora: lkw["use_dora"] = True     # L4: DoRA variant to show locus isn't a LoRA artifact
    lcfg = LoraConfig(**lkw)
    model = get_peft_model(model, lcfg)
    # audit the INSTANTIATED adapter (not just the requested target list): every
    # tensor that ends up trainable must live in the intended sub-network.
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "no trainable parameters after get_peft_model"
    off = [n for n in trainable if not any(m in n for m in markers)]
    assert not off, f"instantiated adapter escaped {marker}: {off[:3]}"
    if place == "nonllm":
        leaked = [n for n in trainable if cfg["llm_marker"] in n]
        assert not leaked, f"instantiated nonllm adapter leaked into LLM: {leaked[:3]}"
    return model, len(targets), achieved


# ---------------------------------------------------------------------------
# Data: tokenize a (image, question, answer) item into a causal-LM example whose
# loss is only on the answer tokens (labels = -100 on the prompt), mirroring the
# LLM project's SkillDataset.
# ---------------------------------------------------------------------------
class VLMSkillDataset(Dataset):
    def __init__(self, items, processor, kind):
        self.items, self.processor, self.kind = items, processor, kind

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _chat_text(processor, kind, question, with_image=True):
    """Build the model-specific prompt string containing one <image> placeholder."""
    user = build_prompt(question)
    msgs = [{"role": "user", "content": (
        [{"type": "image"}, {"type": "text", "text": user}] if with_image
        else [{"type": "text", "text": user}])}]
    return processor.apply_chat_template(msgs, add_generation_prompt=True,
                                         tokenize=False)


def collate_train(batch, processor, kind, device):
    texts, images, answers = [], [], []
    for it in batch:
        prompt = _chat_text(processor, kind, it["question"])
        texts.append(prompt + " " + it["answer"])
        images.append(it["image"])
        answers.append(it["answer"])
    enc = processor(text=texts, images=images, return_tensors="pt",
                    padding=True)
    labels = enc["input_ids"].clone()
    # mask everything that is not the answer: tokenize prompt-only length per item
    for bi, it in enumerate(batch):
        prompt = _chat_text(processor, kind, it["question"])
        pe = processor(text=[prompt], images=[it["image"]], return_tensors="pt")
        plen = pe["input_ids"].shape[1]
        labels[bi, :plen] = -100
    labels[enc["input_ids"] == processor.tokenizer.pad_token_id] = -100
    enc["labels"] = labels
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc.items()}


def train(model, processor, kind, items, device, epochs=3, lr=2e-4, bs=1, seed=None):
    loader = DataLoader(VLMSkillDataset(items, processor, kind), batch_size=bs,
                        shuffle=True,
                        generator=(seeded_generator(seed) if seed is not None else None),
                        collate_fn=lambda b: collate_train(b, processor, kind, device))
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    # memory: checkpoint activations and disable kv-cache during the training pass
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()  # needed for ckpt when input embeds are frozen
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for b in loader:
            optim.zero_grad()
            out = model(**b)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optim.step()
            tot += out.loss.item()
        print(f"      epoch {ep+1}/{epochs} loss={tot/len(loader):.4f}", flush=True)
    model.eval()


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def score(pred: str, ans: str) -> bool:
    p, a = _norm(pred), _norm(ans)
    # closed-vocab path (synthetic testbed): accept first known word in the output
    vocab = list(COLORS) + SHAPES + ["bright", "muted", "yes", "no"]
    for w in re.findall(r"[a-z]+", pred.lower()):
        if w in vocab:
            p = w
            break
    if a in {_norm(v) for v in vocab}:
        return p == a
    # open-vocab path (real-VQA category names): exact or word-level containment,
    # tolerant of multi-word category names ("dining table") and surrounding text.
    pred_words = re.findall(r"[a-z]+", pred.lower())
    ans_words = re.findall(r"[a-z]+", ans.lower())
    if not ans_words:
        return False
    if _norm(pred) == _norm(ans):
        return True
    # all answer words appear in the prediction (handles "a dining table" etc.)
    return all(aw in pred_words for aw in ans_words)


def is_malformed(pred: str, ans: str) -> bool:
    """True if the generation emits no valid label at all (closed-vocab testbed).

    A malformed output is different in kind from a wrong label: it means the model
    stopped answering the task rather than answering it differently. On the
    open-vocabulary (real-image) testbed the notion is not defined, so we return
    False there.
    """
    if _norm(ans) not in {_norm(v) for v in LABEL_VOCAB}:
        return False                      # open-vocab item: not applicable
    words = re.findall(r"[a-z]+", pred.lower())
    return not any(w in LABEL_VOCAB for w in words)


@torch.no_grad()
def evaluate(model, processor, kind, items, device, return_stats=False):
    """Exact-match accuracy; with return_stats=True also the malformed-output rate."""
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    correct = 0
    malformed = 0
    for it in items:
        prompt = _chat_text(processor, kind, it["question"])
        enc = processor(text=[prompt], images=[it["image"]],
                        return_tensors="pt").to(device)
        gen = model.generate(**enc, max_new_tokens=8, do_sample=False)
        out = processor.tokenizer.decode(
            gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        correct += int(score(out, it["answer"]))
        malformed += int(is_malformed(out, it["answer"]))
    acc = correct / len(items) if items else float("nan")
    if not return_stats:
        return acc
    rate = malformed / len(items) if items else float("nan")
    return {"acc": acc, "malformed_rate": rate, "n": len(items)}


def load_vlm(cfg, device):
    from transformers import AutoProcessor
    hf = cfg["hf"]
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(hf, trust_remote_code=cfg.get("trust_remote_code", False))
    # some processors (e.g. bare image processors) lack .tokenizer; attach one.
    if getattr(processor, "tokenizer", None) is None:
        from transformers import AutoTokenizer
        processor.tokenizer = AutoTokenizer.from_pretrained(
            hf, trust_remote_code=cfg.get("trust_remote_code", False))
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    if cfg["kind"] == "llava":
        from transformers import LlavaForConditionalGeneration as M
    elif cfg["kind"] == "qwen2vl":
        from transformers import Qwen2VLForConditionalGeneration as M
    else:
        from transformers import AutoModelForImageTextToText as M
    model = M.from_pretrained(hf, dtype=dtype,
                              device_map=device if device.startswith("cuda") else None)
    if not device.startswith("cuda"):
        model = model.to(device)
    return model, processor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llava", choices=list(MODELS))
    ap.add_argument("--testbed", default="synthetic",
                    choices=["synthetic", "real"],
                    help="synthetic = vis_skills shapes; real = real_vqa COCO photos")
    ap.add_argument("--pair", default="DIR",
                    help="conflict pair key (synthetic: DIR/RDT/PERC; real: RDIR)")
    ap.add_argument("--arm", default="conflict", choices=["conflict", "compatible"])
    ap.add_argument("--place", default="llm",
                    choices=["vision", "projector", "llm", "nonllm"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-eval", type=int, default=48)
    ap.add_argument("--n-obj", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=None,
                    help="LoRA alpha; default 2*rank (the paper's alpha=2r)")
    ap.add_argument("--budget", type=int, default=None,
                    help="cap LoRA trainable params to this many (capacity-matched control)")
    ap.add_argument("--budget-from", default=None,
                    choices=["vision", "projector", "llm"],
                    help="capacity-matched control: cap this run's adapter to the exact "
                         "rank-matched LoRA budget of that locus, computed in-process")
    ap.add_argument("--reverse", action="store_true",
                    help="J3 robustness: swap base<->conflict skill order")
    ap.add_argument("--dora", action="store_true", help="L4: use DoRA instead of LoRA")
    ap.add_argument("--targets", default="both", choices=["both", "attn", "mlp"],
                    help="B1 sweep: restrict LoRA to attention leaves, MLP leaves, or both")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")

    set_global_seed(args.seed)

    # resolve the testbed (skill source) at runtime
    if args.testbed == "real":
        import real_vqa as tb
    else:
        tb = vis_skills
    pairs = tb.PAIR_BY_KEY
    assert args.pair in pairs, f"--pair {args.pair} not in {list(pairs)} for testbed={args.testbed}"
    split = tb.train_eval_split

    cfg = MODELS[args.model]
    base_skill, conf_skill = pairs[args.pair]
    if args.reverse:                        # J3: skill-order robustness
        base_skill, conf_skill = conf_skill, base_skill
    # compatible arm: skill B is the SAME mapping as A but on a disjoint scene set
    if args.arm == "compatible":
        conf_skill = base_skill
        conf_seed = args.seed + 50_000      # disjoint scenes, same mapping
    else:
        conf_seed = args.seed

    base_tr, base_ev = split(base_skill, args.n_train, args.n_eval,
                             base_seed=args.seed, n_obj=args.n_obj)
    conf_tr, _ = split(conf_skill, args.n_train, args.n_eval,
                       base_seed=conf_seed, n_obj=args.n_obj)

    print(f"[{args.model}|{args.pair}|{args.arm}|place={args.place}|seed{args.seed}] "
          f"dev={args.device}", flush=True)
    model, processor = load_vlm(cfg, args.device)
    budget = args.budget
    budget_source = None
    if args.budget_from is not None:
        ref = locus_budget(model, cfg, args.budget_from, rank=args.rank,
                           targets_filter=args.targets)
        assert args.budget is None or args.budget == ref, (
            f"--budget {args.budget} conflicts with --budget-from {args.budget_from} ({ref})")
        budget = ref
        budget_source = args.budget_from
        print(f"  capacity control: capping {args.place} adapter to the exact "
              f"{args.budget_from} budget = {ref:,} params", flush=True)
        assert args.place != args.budget_from, (
            "--budget-from must name a DIFFERENT locus than --place")
    alpha = args.alpha if args.alpha is not None else 2 * args.rank
    model, n_targets, achieved = apply_lora(model, cfg, args.place, rank=args.rank,
                                            alpha=alpha,
                                            budget=budget, dora=args.dora,
                                            targets_filter=args.targets)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  place={args.place}: {n_targets} LoRA target modules, "
          f"{n_train_params:,} trainable params (alpha={alpha})"
          + (f" (budget={budget:,})" if budget else ""), flush=True)
    if budget is not None:
        assert n_train_params <= budget, (
            f"capacity-matched run is NOT capped: {n_train_params:,} > {budget:,}")

    train(model, processor, cfg["kind"], base_tr, args.device,
          epochs=args.epochs, lr=args.lr, seed=args.seed)
    ev_before = evaluate(model, processor, cfg["kind"], base_ev, args.device,
                         return_stats=True)
    acc_before = ev_before["acc"]
    print(f"  base ({base_skill}) acc before: {acc_before:.3f} "
          f"(malformed {ev_before['malformed_rate']:.3f})", flush=True)

    train(model, processor, cfg["kind"], conf_tr, args.device,
          epochs=args.epochs, lr=args.lr, seed=args.seed + 1)
    ev_after = evaluate(model, processor, cfg["kind"], base_ev, args.device,
                        return_stats=True)
    acc_after = ev_after["acc"]
    ev_acq = evaluate(model, processor, cfg["kind"],
                      split(conf_skill, args.n_train, args.n_eval,
                            base_seed=conf_seed, n_obj=args.n_obj)[1],
                      args.device, return_stats=True)
    acquired = ev_acq["acc"]
    forgetting = round(acc_before - acc_after, 4)
    print(f"  base acc after: {acc_after:.3f} (malformed {ev_after['malformed_rate']:.3f}) "
          f"| acquired(B): {acquired:.3f} | "
          f">>> FORGETTING({args.place}) = {forgetting:+.3f}", flush=True)

    rec = {"model": args.model, "testbed": args.testbed, "pair": args.pair,
           "arm": args.arm,
           "place": args.place, "seed": args.seed, "rank": args.rank,
           "alpha": alpha,
           "n_train": args.n_train, "n_eval": args.n_eval, "n_obj": args.n_obj,
           "epochs": args.epochs, "lr": args.lr,
           "base_skill": base_skill, "conflict_skill": conf_skill,
           "budget": budget, "budget_from": budget_source,
           "budget_achieved": achieved,
           "reverse": args.reverse, "dora": args.dora,
           "targets": args.targets,
           "n_lora_targets": n_targets, "trainable_params": n_train_params,
           "acc_before": round(acc_before, 4), "acc_after": round(acc_after, 4),
           "acquired": round(acquired, 4), "forgetting": forgetting,
           "malformed_before": round(ev_before["malformed_rate"], 4),
           "malformed_after": round(ev_after["malformed_rate"], 4),
           "malformed_acquired": round(ev_acq["malformed_rate"], 4)}
    out = Path(args.out) if args.out else RESULTS_DIR / f"pilot_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
