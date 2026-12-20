# AMMGL-DLT

Adaptive multimodal and multi-level graph learning for candidate drug–lncRNA target association ranking.

This revision evaluates a fixed configuration. It does not reuse Optuna results or regenerate historical scores. See [实验说明](EXPERIMENTS_ZH.md) for the protocol, output files and migration notes.

## Quick start

Run from the repository root with Python 3.10+ and a recent PyTorch installation. The precomputed inputs under `datasets/` are sufficient. Use a new output directory per run.

```bash
python -m pip install -r requirements-eval.txt
python -m unittest discover -s tests -v
python code/train_gcn.py --device cpu --epochs 2 --output_dir results/smoke
```

The last command is only a smoke test. For the full repeated evaluation and separate validation-only diagnostics, run

```bash
python code/train_gcn.py --seeds 42 123 2024 3407 2026 --output_dir results/main
python code/sensitivity_analysis.py --seed 42 --output_dir results/sensitivity
python code/run_ablation.py --mode structure --seeds 42 123 2024 3407 2026 --output_dir results/ablations
python code/paired_comparison.py results/main results/ablations/structure/gcn_all --output_dir results/paired_gcn
```

By default training uses CUDA when available. Use `--device cpu` to force CPU. The paired example compares the full model with its GCN-only ablation. Independent methods must first run on the exported partitions.

## Graph training and diagnostics

New runs default to **--propagation masked**. Before each training step, remove the queried batch from the training matrix and derive both the GIP graphs and bipartite edges again. Evaluation uses the full training context. Off-diagonal GIP edges require a shared neighbor. Self-loops, symmetric normalization and a residual path preserve node attributes. Attention uses a separate softmax per destination and head. Use legacy, residual and supported for stepwise comparisons. A config containing an older graph section without a propagation field defaults to legacy.

Check how much ranking can be explained by endpoint degrees alone. The logistic control removes each training pair from its own degree counts. The conditional comparison restricts ranking to each drug, optionally matching the lncRNA training degree.

~~~bash
python code/degree_control.py results/main results/degrees
python code/within_drug.py results/main results/within_full
python code/within_drug.py results/degrees results/within_degrees
~~~

## Protocol

- For each seed, draw a unique 1:1 pool from the complement of all known positives and partition both classes into five outer folds. Each pair is tested once in that repeat. Each outer development set has its own 75:25 training/validation split.
- Build both GIP graphs and the bipartite graph exclusively from training positives. Select the checkpoint by inner validation AUPR (average precision) and the decision threshold by validation F1. Only then evaluate the outer test set.
- The sensitivity script evaluates inner validation pairs only. The shaded ranges show descriptive sample SD across folds. Do not choose the main configuration using pooled fold plots.
- All runs store pair IDs, split seeds, configuration, per-epoch training loss and validation scores. Main runs also store test predictions, thresholds, entity overlap counts, degree controls and checkpoints. The experimental protocol is association-level CV. It does not establish cold-start generalization.
- GCN depth equals the number of propagations. The previous one-layer setting applied two propagations. Each MAGIF module passes the two gated views, their product and their absolute difference to its MLP, in that order. With 128-dimensional views the input width is 512. The decoder applies the same four operations to the final lncRNA and drug embeddings. The uniform control freezes both views at equal weight for each entity type. Train the new architecture from scratch. For inference with earlier two-term checkpoints, predict.py pads the two direct-view blocks with zero weights.

## Candidate ranking

```bash
python code/predict.py --model_dir results/main/seed_42 --output_dir results/prediction
```

Ranking uses all known edges for graph construction. This is a separate case study and must never be used to compute cross-validation metrics. Use only trusted checkpoints. For feature generation, the optional dependencies are listed in `requirements.txt`.
