<div align="center">

# 🛰️ NetSentinel

**A machine-learning network intrusion detection system, benchmarked honestly on NSL-KDD.**

[![CI](https://github.com/Loay-Hakimi/netsentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Loay-Hakimi/netsentinel/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

NetSentinel trains and compares three models — a **Random Forest**, an **XGBoost**
gradient-boosted ensemble, and a **PyTorch neural network** — to detect malicious
network connections. It classifies traffic two ways:

- **Binary:** normal vs. attack
- **Multi-class:** Normal · DoS · Probe · R2L · U2R (the five NSL-KDD attack families)

Every number in this README is produced by the evaluation code in this repo
(`netsentinel/evaluate.py`) and measured on the held-out test split. Nothing is
hand-tuned to look good — see the honesty note below.

---

## Why the accuracy is ~80%, not ~99%

If you've seen NSL-KDD "99% accuracy" claims, those almost always come from
shuffling all the data and doing cross-validation. That **leaks** future attack
patterns into training and massively overstates real-world performance.

NetSentinel instead uses the dataset's **official `KDDTrain+` / `KDDTest+`
split**, and the test set intentionally contains **attack types that never appear
in training**. That's a realistic stand-in for a brand-new exploit hitting a
deployed sensor — and it's *hard*. The ~78–80% accuracy here is the honest,
literature-consistent result for that setting, and the high ROC-AUC (up to
**0.97**) shows the models still rank attacks well even when a fixed threshold
struggles on the shifted test distribution.

That gap *is* the point: it's what separates a methodologically sound IDS
evaluation from an inflated one.

---

## Results (measured on `KDDTest+`)

### Binary — normal vs. attack

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|-------|----------|-------------------|----------------|------------|---------|
| Random Forest | 0.7705 | 0.8132 | 0.7952 | 0.7695 | 0.9602 |
| XGBoost | 0.7895 | 0.8232 | 0.8116 | 0.7891 | 0.9692 |
| **Neural net (MLP)** | **0.7999** | 0.8200 | **0.8174** | **0.7998** | 0.9101 |

### Multi-class — 5 attack families

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|-------|----------|-------------------|----------------|------------|---------|
| Random Forest | 0.7382 | 0.6674 | 0.4685 | 0.4680 | 0.9202 |
| XGBoost | 0.7744 | 0.8359 | 0.5301 | 0.5505 | 0.9456 |
| **Neural net (MLP)** | **0.7993** | 0.7639 | **0.6726** | **0.6744** | 0.9105 |

The macro-F1 drop in the multi-class setting is expected and honest: the **U2R**
family has only **52** training samples and **R2L** is also rare, so every model
struggles on them. The class-weighted neural net handles the imbalance best
(macro-F1 0.67 vs. 0.47 for the Random Forest) — visible in the confusion
matrices below.

<div align="center">

| Binary ROC (XGBoost, AUC 0.969) | Multi-class confusion (MLP) |
|:---:|:---:|
| ![Binary ROC](docs/plots/roc_binary_xgboost.png) | ![Multiclass confusion matrix](docs/plots/cm_multiclass_mlp.png) |

</div>

All nine plots (a confusion matrix per model/task, plus binary ROC curves) are in
[`docs/plots/`](docs/plots) and are regenerated on every training run.

---

## How it works

```
NSL-KDD  ─▶  preprocess  ─▶  model  ─▶  evaluate
 load        one-hot +        RF /       accuracy, P/R/F1,
 (cached)    standardise      XGBoost /   ROC-AUC, confusion
             (fit on train)   PyTorch     matrix, plots
```

- **Data** (`data.py`) — downloads and caches the NSL-KDD files, maps the 40+
  raw attack labels to the 5 standard categories, and derives the binary label.
- **Preprocessing** (`preprocess.py`) — one-hot encodes the three symbolic
  features (`protocol_type`, `service`, `flag`) with `handle_unknown="ignore"`
  (the test set has services unseen in training), and standardises the numeric
  features. **The transformer is fit on the training split only** — no test
  statistics leak in.
- **Models** (`models.py`, `nn.py`) — all expose the same `fit` / `predict` /
  `predict_proba` interface. The MLP uses two hidden layers, dropout, and
  **class-weighted** cross-entropy to cope with the imbalance; seeds are fixed
  for reproducibility.
- **Evaluation** (`evaluate.py`) — the single source of truth for every metric
  and plot in this README.

---

## Install & run

```bash
git clone https://github.com/Loay-Hakimi/netsentinel.git
cd netsentinel
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# PyTorch CPU build (small, no CUDA), then the rest:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

```bash
# Train & evaluate every model on both tasks (downloads NSL-KDD on first run):
python -m netsentinel train --task both --models all

# Just one model / task, and save a reusable bundle:
python -m netsentinel train --task binary --models xgboost --save-bundle artifacts/xgb.joblib

# Re-evaluate a saved model, or predict on sample connections:
python -m netsentinel evaluate --bundle artifacts/xgb.joblib
python -m netsentinel predict  --bundle artifacts/xgb.joblib --samples 5
```

Fully offline? Drop `KDDTrain+.txt` / `KDDTest+.txt` into `data_cache/` and pass
`--no-download`.

---

## Reproducing the benchmark

The numbers above were measured with:

- **Hardware:** Intel 8-core CPU (Haswell-class), **CPU-only — no GPU**
- **Python:** 3.14 · **PyTorch:** 2.15 (CPU) · **scikit-learn:** 1.10 · **XGBoost:** 3.4
- **Measured training time** (single run): Random Forest ~18 s, XGBoost ~10–42 s,
  MLP (15 epochs) ~60–66 s per task

Run `python -m netsentinel train --task both --models all` to reproduce the full
table and all plots. Results are deterministic (fixed seeds) up to minor
floating-point and thread-scheduling variation.

---

## Tests

```bash
pip install pytest && pytest -q
```

The suite is **hermetic** — it synthesises tiny NSL-KDD-format files, so the core
tests (schema, category mapping, no-leakage preprocessing, metrics, a real
Random-Forest fit, an MLP forward/backward pass, bundle round-trip) run without
any network access. CI additionally does a smoke train on the real downloaded
dataset.

---

## Project layout

```
netsentinel/
├── netsentinel/
│   ├── data.py          # NSL-KDD download, schema, attack-category taxonomy
│   ├── preprocess.py    # one-hot + standardise, leakage-safe
│   ├── models.py        # RandomForest + XGBoost factories
│   ├── nn.py            # PyTorch MLP with sklearn-style API
│   ├── evaluate.py      # metrics + confusion-matrix / ROC plots
│   ├── pipeline.py      # train → evaluate → save bundle/plots
│   └── cli.py           # train / evaluate / predict
├── tests/               # hermetic test suite
├── docs/plots/          # generated confusion matrices + ROC curves
└── .github/workflows/   # CI
```

---

## Honest scope & limitations

- **NSL-KDD is a benchmark, not live traffic.** It's the standard academic
  dataset (and the right one for a reproducible, comparable baseline), but it's
  derived from 1998-era captures. It validates the *methodology*, not production
  readiness on modern encrypted traffic.
- **Rare classes are genuinely hard.** With only tens of U2R samples, per-class
  recall on U2R/R2L is low for every model — reported, not hidden.
- **No live-capture layer.** This is an offline detection/benchmarking pipeline,
  not a packet sniffer. A `UNSW-NB15` loader and a streaming front-end are the
  natural next steps (the preprocessing is written to extend to other datasets).

---

## References

- M. Tavallaee, E. Bagheri, W. Lu, A. Ghorbani, *"A Detailed Analysis of the
  KDD CUP 99 Data Set"*, IEEE CISDA, 2009 — the NSL-KDD dataset.

## License

[MIT](LICENSE) © 2026 Loay Hakimi
