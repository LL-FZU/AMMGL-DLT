"""One-factor-at-a-time diagnostics with fixed inner validation pairs."""
import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from train_gcn import GCNTrainer, common_args, configurations

GRID = {
    "hidden_dim": [32, 64, 128, 256, 512],
    "gcn_num_layers": [1, 2, 3, 4],
    "gat_num_heads": [1, 2, 4, 8, 16],
    "dropout": [0., .1, .2, .3, .4, .5],
}
TITLES = ["Hidden dimension", "GCN layers", "Attention heads", "Dropout"]


def vary(base, factor, value):
    cfg = copy.deepcopy(base)
    if factor == "hidden_dim":
        cfg.model.hidden_dim = cfg.model.magif_out_dim = value
    elif factor == "dropout":
        # FullModel uses one rate for fusion, GCN and decoder, plus GAT attention.
        cfg.model.gcn_dropout = cfg.model.gat_dropout = cfg.model.magif_dropout = value
    else:
        setattr(cfg.model, factor, value)
    return cfg


def plot(summary, root):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.3), layout="constrained")
    for ax, name, title in zip(axes.flat, GRID, TITLES):
        data = summary[summary.factor == name].sort_values("value")
        x = list(range(len(data)))
        for key, label, color, marker in [("auc", "AUROC", "#275A92", "o"),
                                           ("aupr", "AUPR", "#B84F25", "s")]:
            y, sd = data[key + "_mean"], data[key + "_sd"]
            ax.plot(x, y, color=color, marker=marker, label=label, markersize=4)
            ax.fill_between(x, y - sd, y + sd, alpha=.13, color=color)
        ax.set_xticks(x, [f"{v:g}" for v in data.value])
        ax.set(xlabel=title, ylabel="Validation score")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.25)
    axes[0, 0].legend(frameon=False, fontsize=9)
    for suffix in ("pdf", "png"):
        fig.savefig(root / ("sensitivity." + suffix), dpi=300)
    plt.close(fig)


def run(args, grid=GRID):
    root = Path(args.output_dir)
    records = []
    for base in configurations(args):
        seed = base.kfold.random_state
        cache = {}
        expected = None
        for factor, values in grid.items():
            for value in values:
                cfg = vary(base, factor, value)
                key = tuple(vars(cfg.model).items())
                if key not in cache:
                    cfg.output_dir = str(root / f"seed_{seed}" / f"{factor}_{value}")
                    trainer = GCNTrainer(cfg, "full", args.device, verbose=False)
                    rows = trainer.train(validation_only=True)["fold_metrics"]
                    hashes = [r["split_sha256"] for r in rows]
                    if expected is not None and hashes != expected:
                        raise RuntimeError("Validation pairs changed during the sweep")
                    expected = hashes
                    cache[key] = (rows, cfg.output_dir)
                rows, source = cache[key]
                records.extend(dict(factor=factor, value=value, source=source, **r) for r in rows)
                print(f"Validation complete: seed={seed} {factor}={value}", flush=True)
    df = pd.DataFrame(records)
    df.to_csv(root / "validation_folds.csv", index=False)
    summary = df.groupby(["factor", "value"], as_index=False).agg(
        auc_mean=("val_auc", "mean"), auc_sd=("val_auc", "std"),
        aupr_mean=("val_aupr", "mean"), aupr_sd=("val_aupr", "std"),
        n=("fold", "size"))
    summary.to_csv(root / "sensitivity.csv", index=False)
    plot(summary, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, "results/sensitivity")
    run(parser.parse_args())
