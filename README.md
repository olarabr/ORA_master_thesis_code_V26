# Macro SAC Training

## Environment Setup

From `<project-root>`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Run Multi-Seed Training

```bash
source .venv/bin/activate
python train_multiseed.py
```

For a small smoke test:

```bash
python train_multiseed.py --seeds 1 2 --timesteps 1 --n-burn 0 --eval-freq 1 --n-eval-episodes 1
```

By default, generated outputs are written under `runs/` and `models/`.
