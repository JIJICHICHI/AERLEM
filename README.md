# AERLEM

Official core implementation of **AERLEM: Fine-Grained Human–AI Collaborative Text Detection via Adaptive Evidence Routing and Local Expression Modeling**.

This release contains the complete standard AERLEM path only. It intentionally excludes datasets, checkpoints, experiment outputs, ablations, leave-one-domain-out experiments, and batch-scheduling scripts. No numerical result is claimed by this repository.

## Model

AERLEM predicts four provenance classes: human-written and human-edited (`HH`), human-written and AI-edited (`HA`), AI-written and human-edited (`AH`), and AI-written and AI-edited (`AA`). Its standard architecture contains:

- independent content and expression RoBERTa encoders;
- five heterogeneous evidence experts (`rst`, `content_linguistic`, `lexical`, `rhythm_pos`, and `regularity`);
- two document-dependent routers over the shared expert pool;
- 64-token local expression windows summarized by mean, standard deviation, maximum, and the 10th/50th/90th percentiles;
- a zero-initialized local residual added to the expression representation;
- supervised creator/editor heads and representation-level gated fusion;
- weighted four-way cross entropy, creator/editor supervision, AH–AA margins, and AA one-vs-rest ranking.

## Installation

Python 3.10 or newer is recommended. Install a PyTorch build suitable for your CUDA driver first, following the [official PyTorch instructions](https://pytorch.org/get-started/locally/). Then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch  # or install the CUDA-specific wheel recommended for your system
python -m pip install -r requirements.txt
```

## Data preparation

The dataset itself and third-party feature extractors are not redistributed. Create the following layout:

```text
data/hart/
├── train.tsv
├── dev.tsv
├── test.tsv
└── features/
    ├── train.npz
    ├── dev.npz
    └── test.npz
```

Each TSV must contain a header and three tab-separated columns:

```text
id\ttext\tlabel
sample-0001\tExample document.\tHH
```

Labels are fixed to `HH=0`, `HA=1`, `AH=2`, and `AA=3`. Each NPZ archive must contain:

- `ids`: string IDs in exactly the same order as the TSV;
- `rst`: `[N, 414]` RST features in the reference setup;
- `content_linguistic`: `[N, 70]` content-oriented linguistic features;
- `lexical`: `[N, 8]` lexical expression features;
- `rhythm_pos`: `[N, 21]` rhythm/POS expression features;
- `regularity`: `[N, 11]` regularity expression features;
- `availability`: optional boolean `[N, 5]` mask in the order above.

The loader validates unique IDs, exact TSV/NPZ row alignment, labels, dimensions, and split consistency before training. Fit any feature normalization only on the training split, then apply it unchanged to development and test data. Do not use test labels for feature fitting, model selection, or threshold tuning.

## Training

Edit only the portable paths and hyperparameters in `configs/aerlem_roberta_base.yaml`, then run:

```bash
python train.py --config configs/aerlem_roberta_base.yaml
```

Training starts both encoders from `roberta-base`, uses the development split for early stopping, and writes the selected checkpoint under the configured `output_dir`. The example configuration mirrors the standard AERLEM setup; local paths are deliberately absent.

## Evaluation

```bash
python evaluate.py \
  --config configs/aerlem_roberta_base.yaml \
  --checkpoint outputs/aerlem_seed43/best.pt \
  --split test
```

The evaluator writes probabilities and reports Macro-F1, Macro-AUROC, accuracy, average TPR at 1% FPR, and class-wise HH/HA/AH/AA TPR at 1% FPR. The checkpoint must be selected on the development split before test evaluation.

## Verification

Run the included offline unit test and syntax checks:

```bash
python -m compileall -q aerlem train.py evaluate.py
python -m pytest -q
```

## Repository scope

This repository is a minimal research release. It has no ablation flags or alternative experimental architectures. Generated data, weights, predictions, outputs, logs, caches, and environment files are ignored by Git.
