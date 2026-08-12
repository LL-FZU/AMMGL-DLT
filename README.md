# AMMGL-DLT

This repository provides the implementation and processed benchmark data for
AMMGL-DLT, an adaptive multimodal and multi-level graph learning framework for
drug-lncRNA target relationship prediction.

## Repository structure

- `code/`: model implementation, data loading, hyperparameter optimization,
  training, ablation analysis, and prediction scripts.
- `datasets/`: processed association matrix and precomputed feature matrices.
- `requirements.txt`: Python package requirements.

## Data

The processed benchmark data are included under `datasets/`:

- `datasets/raw/lncrna_drug_01matrix_ENSEMBL_ID_776_115.csv`
- `datasets/features/lncRNA/Kmer2vec/`
- `datasets/features/lncRNA/pseknc/`
- `datasets/features/drug/maccs/`
- `datasets/features/drug/graph/`

Default paths are configured relative to the repository root in
`code/config.py`.

## Installation

```bash
pip install -r requirements.txt
```

## Hyperparameter optimization

```bash
python code/tune.py --device cuda --output_dir results/tuning --n_trials 80
```

Each Optuna trial is evaluated using the fixed five-fold cross-validation
protocol. The optimization objective is the mean of AUROC and AUPR.

## Model training

```bash
python code/train_gcn.py \
  --model_type full \
  --best_params results/tuning/best_params.json \
  --device cuda \
  --output_dir results/full_model
```

## Ablation analysis

```bash
python code/run_ablation.py \
  --best_params results/tuning/best_params.json \
  --device cuda \
  --output_dir results/ablation
```

## Candidate ranking

```bash
python code/predict.py \
  --best_params results/tuning/best_params.json \
  --model_dir results/full_model \
  --output_dir results/prediction
```

The prediction script scores candidate drug-lncRNA pairs and exports ranked
unknown relationships for downstream case-study analysis.
