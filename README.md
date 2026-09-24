# VLM Locus Forgetting

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Install a PyTorch build matching the available accelerator before installing
`requirements.txt`. Optional commands require:

```bash
python3 -m pip install scikit-learn datasets
```

## Run one experiment cell

```bash
python3 vlm_locus.py --model qwen2vl --pair DIR --arm conflict --place llm \
    --seed 42 --device auto --out results/demo.jsonl
```

Set `HF_HOME` to choose the model cache directory. Set `COCO_DIR` before
real-image experiments to choose the dataset directory.

## Run an experiment grid

```bash
python3 run_jobs.py --job locus --model qwen2vl --seeds 10
```

Available jobs include `locus`, `capacity`, `ranksweep`, `bands`, `freeze`,
`route`, `stream`, `predictor`, `lens`, and `probe`.

Use a dry run to print commands without executing them:

```bash
python3 run_jobs.py --job locus --model qwen2vl --seeds 10 --dry-run
```

Use deterministic sharding for multiple workers:

```bash
python3 run_jobs.py --job locus --model qwen2vl --seeds 10 \
    --shard 0 --nshards 4
```

## Generate derived files

After producing result files, run:

```bash
python3 build_figdata.py
python3 make_figures.py
```
