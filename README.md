# QI-POVM Proto

Clean code release for quantum-inspired POVM prototype heads in few-shot open-set recognition.

This repository contains only the runnable implementation, experiment scripts, configs, and tests. It intentionally excludes paper drafts, generated PDFs, raw datasets, external repositories, cached files, and experiment outputs.

## What is included

- `src/`: core models, metrics, samplers, utilities, and QI-POVM math.
- `scripts/`: runnable sklearn digits experiments and baseline/QI-POVM entry points.
- `configs/`: small YAML configs for smoke tests and ablations.
- `tests/`: unit tests for metrics, sampling, reproducibility, and QI-POVM math.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/macOS, activate with:

```bash
source .venv/bin/activate
```

## Quick smoke run

```bash
python scripts/smoke_digits_qipovm.py --episodes 50
```

This uses `sklearn.datasets.load_digits`, so no external dataset download is required.

## K-shot sweep

```bash
python scripts/k_sweep_digits.py ^
  --shots 1 2 3 4 5 6 7 8 9 10 ^
  --episodes 100 ^
  --seeds 2026 2027
```

The script writes generated CSV summaries, figures, and reports under `results/`, which is ignored by git.

## Tests

```bash
pytest -q
```

## Security and data policy

Do not commit local datasets, generated results, PDFs, paper drafts, external repositories, credentials, or cache directories. The `.gitignore` is set up to exclude these by default.
