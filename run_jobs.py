"""Infrastructure-agnostic job runner for the VLM locus experiments.

Every experiment in the paper is a set of independent single-process CELLS. Each cell
is one `python3 <runner>.py ... --out results/<file>.jsonl` invocation that appends one
JSON line. Nothing shares state, so cells can be executed in any order, on any machine,
by any scheduler.

This script enumerates the cells of a named job and runs them sequentially in-process,
skipping cells already present in the output file (so it is safe to re-run, and safe to
interrupt). If you want to parallelise, wrap it:

  * one GPU, sequential:      python3 run_jobs.py --job locus --model qwen2vl --seeds 10
  * shard across N machines:  python3 run_jobs.py --job locus --model qwen2vl --seeds 10 \
                                  --shard $i --nshards $N
  * print commands only:      python3 run_jobs.py --job locus --model qwen2vl --dry-run
    ... then feed the printed lines to Slurm / Kubernetes / GNU parallel / Ray / etc.

`--dry-run` is the integration point for any cluster: it emits one self-contained
command per line, with no dependency on this script, this repo's layout, or any cloud
provider.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
PY = sys.executable


# --------------------------------------------------------------------------- helpers
def done_keys(path: Path, keys: tuple[str, ...]) -> set:
    out = set()
    if not path.exists():
        return out
    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        out.add(tuple(str(r.get(k)) for k in keys))
    return out


def run(cmd, tag, tries=2, dry=False):
    if dry:
        print(" ".join(cmd))
        return True
    for a in range(1, tries + 1):
        print(f"[run] {tag} ({a}/{tries})", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            for l in (r.stdout or "").splitlines():
                if ">>>" in l or "capacity control" in l or "[surgical]" in l or "[codyra]" in l:
                    print("     " + l, flush=True)
            return True
        (HERE / "failures.log").open("a").write(
            f"=== {tag} attempt {a} ===\n{(r.stderr or '')[-2000:]}\n")
        print(f"[run] FAIL {tag} attempt {a} (see failures.log)", flush=True)
        time.sleep(5)
    return False


# --------------------------------------------------------------------------- jobs
# Each job returns a list of (key, cmd) pairs; `key` is what makes a cell unique.
def cells_locus(a):
    """Table 1 / Fig 1: forgetting by placement locus, per conflict, per arm."""
    out = RES / f"locus_{a.model}.jsonl"
    cells = []
    for pair in a.pairs:
        for arm in ("conflict", "compatible"):
            for place in ("vision", "projector", "llm"):
                for s in range(a.seed0, a.seed0 + a.seeds):
                    cells.append(((pair, arm, place, str(s)), [
                        PY, str(HERE / "vlm_locus.py"), "--model", a.model,
                        "--pair", pair, "--arm", arm, "--place", place,
                        "--seed", str(s), "--epochs", str(a.epochs),
                        "--n-train", str(a.n_train), "--n-eval", str(a.n_eval),
                        "--device", a.device, "--out", str(out)]))
    return out, ("pair", "arm", "place", "seed"), cells


def cells_capacity(a):
    """Capacity control: LLM adapter capped to the vision arm's exact budget."""
    out = RES / f"capacity_{a.model}.jsonl"
    cells = []
    for pair in a.pairs:
        for place in ("llm", "vision"):
            for s in range(a.seed0, a.seed0 + a.seeds):
                cmd = [PY, str(HERE / "vlm_locus.py"), "--model", a.model,
                       "--pair", pair, "--arm", "conflict", "--place", place,
                       "--seed", str(s), "--epochs", str(a.epochs),
                       "--n-train", str(a.n_train), "--n-eval", str(a.n_eval),
                       "--device", a.device, "--out", str(out)]
                if place == "llm":
                    cmd += ["--budget-from", "vision"]
                cells.append(((pair, place, str(s)), cmd))
    return out, ("pair", "place", "seed"), cells


def cells_ranksweep(a):
    """Rank sweep at alpha=2r, LLM vs vision."""
    out = RES / f"ranksweep_{a.model}.jsonl"
    cells = []
    for rank in a.ranks:
        for place in ("llm", "vision"):
            for pair in a.pairs:
                for s in range(a.seed0, a.seed0 + a.seeds):
                    cells.append(((pair, place, str(rank), str(s)), [
                        PY, str(HERE / "vlm_locus.py"), "--model", a.model,
                        "--pair", pair, "--arm", "conflict", "--place", place,
                        "--rank", str(rank), "--targets", "both", "--seed", str(s),
                        "--epochs", str(a.epochs), "--n-train", str(a.n_train),
                        "--n-eval", str(a.n_eval), "--device", a.device, "--out", str(out)]))
    return out, ("pair", "place", "rank", "seed"), cells


def cells_bands(a):
    """Intra-LLM early/mid/late band placement."""
    out = RES / f"bands_{a.model}.jsonl"
    cells = []
    for pair in a.pairs:
        for band in ("early", "mid", "late"):
            for s in range(a.seed0, a.seed0 + a.seeds):
                cells.append(((pair, band, str(s)), [
                    PY, str(HERE / "intra_llm.py"), "--model", a.model,
                    "--pair", pair, "--band", band, "--seed", str(s),
                    "--device", a.device, "--out", str(out)]))
    return out, ("pair", "band", "seed"), cells


def cells_freeze(a):
    """Freezing intervention (full all-module adapter, freeze one sub-network)."""
    out = RES / f"freeze_{a.model}.jsonl"
    cells = []
    for pair in a.pairs:
        for fr in ("none", "llm", "vision"):
            for s in range(a.seed0, a.seed0 + a.seeds):
                cells.append(((pair, fr, str(s)), [
                    PY, str(HERE / "freeze_locus.py"), "--model", a.model,
                    "--pair", pair, "--freeze", fr, "--seed", str(s),
                    "--device", a.device, "--out", str(out)]))
    return out, ("pair", "freeze", "seed"), cells


def cells_route(a):
    """Routing intervention: llm vs the composite nonllm locus."""
    out = RES / f"route_{a.model}.jsonl"
    cells = []
    for pair in a.pairs:
        for place in ("llm", "nonllm"):
            for s in range(a.seed0, a.seed0 + a.seeds):
                cells.append(((pair, place, str(s)), [
                    PY, str(HERE / "vlm_locus.py"), "--model", a.model,
                    "--pair", pair, "--arm", "conflict", "--place", place,
                    "--seed", str(s), "--epochs", str(a.epochs),
                    "--n-train", str(a.n_train), "--n-eval", str(a.n_eval),
                    "--device", a.device, "--out", str(out)]))
    return out, ("pair", "place", "seed"), cells


STREAM_METHODS = ("naive", "placement", "l2sp", "ewc", "replay", "pcgrad",
                  "placement_replay", "placement_ewc",
                  "surgical", "codyra", "naive_capped", "placement_capped")


def cells_stream(a):
    """Multi-skill stream: our two remedies, the CL toolbox, and the two published
    where-to-write baselines (surgical fine-tuning, CoDyRA-style rank allocation)."""
    out = RES / f"stream_{a.model}.jsonl"
    cells = []
    for m in (a.methods or STREAM_METHODS):
        for s in range(a.seed0, a.seed0 + a.seeds):
            cmd = [PY, str(HERE / "cl_stream.py"), "--model", a.model, "--method", m,
                   "--seed", str(s), "--epochs", str(a.stream_epochs),
                   "--device", a.device, "--out", str(out)]
            if m in ("naive_capped", "placement_capped"):
                cmd += ["--cap-params", str(a.cap_params)]
            if a.testbed != "synthetic":
                cmd += ["--testbed", a.testbed]
            cells.append(((m, str(s)), cmd))
    return out, ("method", "seed"), cells


def cells_predictor(a):
    """Gradient-conflict predictor (per-module cosine at the post-A point)."""
    out = RES / f"predictor_{a.model}.jsonl"
    cells = []
    for pair in list(a.pairs) + ["PERC"]:
        for s in range(a.seed0, a.seed0 + a.seeds):
            cells.append(((pair, str(s)), [
                PY, str(HERE / "predictor.py"), "--model", a.model, "--pair", pair,
                "--seed", str(s), "--epochs", str(a.epochs),
                "--device", a.device, "--out", str(out)]))
    return out, ("pair", "seed"), cells


def cells_lens(a):
    """Logit lens (adapter-independent depth readout)."""
    out = RES / f"lens_{a.model}.jsonl"
    cells = []
    for pair in a.pairs:
        for s in range(a.seed0, a.seed0 + a.seeds):
            cells.append(((pair, str(s)), [
                PY, str(HERE / "logit_lens.py"), "--model", a.model, "--pair", pair,
                "--seed", str(s), "--epochs", str(a.epochs),
                "--device", a.device, "--out", str(out)]))
    return out, ("pair", "seed"), cells


def cells_probe(a):
    """Layer-wise linear probe (adapter-independent depth readout)."""
    out = RES / f"probe_{a.model}.jsonl"
    cells = []
    for pair in a.pairs:
        for s in range(a.seed0, a.seed0 + a.seeds):
            cells.append(((pair, str(s)), [
                PY, str(HERE / "probe_depth.py"), "--model", a.model, "--pair", pair,
                "--seed", str(s), "--device", a.device, "--out", str(out)]))
    return out, ("pair", "seed"), cells


JOBS = {
    "locus": cells_locus, "capacity": cells_capacity, "ranksweep": cells_ranksweep,
    "bands": cells_bands, "freeze": cells_freeze, "route": cells_route,
    "stream": cells_stream, "predictor": cells_predictor, "lens": cells_lens,
    "probe": cells_probe,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, choices=sorted(JOBS))
    ap.add_argument("--model", default="qwen2vl",
                    help="key in vlm_locus.MODELS (qwen2vl, qwen25vl7b, llava, "
                         "llavanext7b, idefics2, smolvlm)")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=42)
    ap.add_argument("--pairs", nargs="+", default=["DIR", "RDT"])
    ap.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16, 32, 64])
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--stream-epochs", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-eval", type=int, default=48)
    ap.add_argument("--cap-params", type=int, default=6_000_000)
    ap.add_argument("--testbed", default="synthetic", choices=["synthetic", "real"])
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true",
                    help="print one command per cell and exit (feed to any scheduler)")
    a = ap.parse_args()

    RES.mkdir(parents=True, exist_ok=True)
    out, keys, cells = JOBS[a.job](a)
    mine = [c for i, c in enumerate(cells) if i % a.nshards == a.shard]
    have = done_keys(out, keys)
    todo = [(k, c) for k, c in mine if k not in have]
    print(f"[run_jobs] job={a.job} model={a.model} -> {out.name}: "
          f"{len(cells)} cells, {len(mine)} in this shard, {len(todo)} to do", flush=True)
    for i, (k, cmd) in enumerate(todo, 1):
        if not a.dry_run:
            print(f"[run_jobs] cell {i}/{len(todo)} {k}", flush=True)
        run(cmd, f"{a.job}/{a.model}/{'/'.join(k)}", dry=a.dry_run)
    if not a.dry_run:
        print(f"[run_jobs] done: {out}")


if __name__ == "__main__":
    main()
