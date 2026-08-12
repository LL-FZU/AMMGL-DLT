import os
import sys
import json
import argparse
from copy import deepcopy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(__file__))

from config import get_default_config
from tune import load_data_once, run_fold


def evaluate_param_list(param_name, values, base_params, cfg, device, data):
    records = []

    for value in values:
        params = deepcopy(base_params)
        params[param_name] = value

        auc_list = []
        aupr_list = []

        print(f"\n[Running] {param_name} = {value}")

        for fold_idx in range(cfg.kfold.n_splits):
            auc, aupr = run_fold(
                params=params,
                fold_idx=fold_idx,
                data=data,
                cfg=cfg,
                device=device,
                trial=None
            )
            auc_list.append(auc)
            aupr_list.append(aupr)

        auc_mean = float(np.mean(auc_list))
        auc_std = float(np.std(auc_list))
        aupr_mean = float(np.mean(aupr_list))
        aupr_std = float(np.std(aupr_list))

        print(
            f"[Result] {param_name}={value} | "
            f"AUROC={auc_mean:.4f}±{auc_std:.4f} | "
            f"AUPR={aupr_mean:.4f}±{aupr_std:.4f}"
        )

        records.append({
            "param_name": param_name,
            "param_value": value,
            "auc_mean": auc_mean,
            "auc_std": auc_std,
            "aupr_mean": aupr_mean,
            "aupr_std": aupr_std,
        })

    return pd.DataFrame(records)


def _format_axis(ax, param_name):
    title_map = {
        "lr": "Learning rate",
        "hidden_dim": "Hidden dimension",
        "dropout": "Dropout",
        "gat_dropout": "GAT dropout",
    }
    xlabel_map = {
        "lr": "Learning rate",
        "hidden_dim": "Hidden dimension",
        "dropout": "Dropout",
        "gat_dropout": "GAT dropout",
    }

    ax.set_title(title_map.get(param_name, param_name))
    ax.set_xlabel(xlabel_map.get(param_name, param_name))
    ax.set_ylabel("Mean AUROC")
    ax.grid(True, linestyle="--", alpha=0.4)

    if param_name == "lr":
        ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))


def plot_sensitivity_4subplots(df_dict, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=220)
    axes = axes.flatten()

    plot_order = ["lr", "hidden_dim", "dropout", "gat_dropout"]

    for ax, param_name in zip(axes, plot_order):
        df = df_dict[param_name]
        x = df["param_value"].tolist()
        y = df["auc_mean"].tolist()
        yerr = df["auc_std"].tolist()

        ax.errorbar(
            x, y, yerr=yerr,
            marker="o",
            linewidth=1.8,
            markersize=5,
            capsize=3,
            color="#1f77b4"
        )

        best_idx = int(np.argmax(y))
        ax.scatter(
            [x[best_idx]],
            [y[best_idx]],
            color="red",
            s=45,
            zorder=3,
            label="Best"
        )

        _format_axis(ax, param_name)
        ax.legend(frameon=False, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter sensitivity analysis")
    parser.add_argument(
        "--best_params",
        type=str,
        default="./code/results/tuning/best_params.json",
        help="Path to best_params.json"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results/sensitivity",
        help="Directory to save sensitivity results"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda or cpu"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.best_params, "r", encoding="utf-8") as f:
        best_info = json.load(f)

    base_params = best_info["params"]

    # 建议取值：
    # lr 依据 Optuna 搜索空间
    # hidden_dim / dropout / gat_dropout 依据候选范围做单因素分析
    search_values = {
        "lr": [7e-5, 2e-4, 5e-4, 8e-4, 1.2e-3],
        "hidden_dim": [64, 128, 256],
        "dropout": [0.0, 0.1, 0.2, 0.3],
        "gat_dropout": [0.0, 0.1, 0.2, 0.3],
    }

    cfg = get_default_config()
    cfg.training.device = args.device
    cfg.training.seed = 42
    device = torch.device(args.device)

    print("[Info] Loading data...")
    data = load_data_once(cfg)

    all_results = {}
    merged = []

    for param_name, values in search_values.items():
        df = evaluate_param_list(
            param_name=param_name,
            values=values,
            base_params=base_params,
            cfg=cfg,
            device=device,
            data=data
        )
        all_results[param_name] = df
        merged.append(df)

        csv_path = os.path.join(args.output_dir, f"{param_name}_sensitivity.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"[Saved] {csv_path}")

    merged_df = pd.concat(merged, ignore_index=True)
    merged_csv = os.path.join(args.output_dir, "sensitivity_summary.csv")
    merged_df.to_csv(merged_csv, index=False, encoding="utf-8-sig")
    print(f"[Saved] {merged_csv}")

    fig_path_png = os.path.join(args.output_dir, "hyperparameter_sensitivity_4subplots.png")
    plot_sensitivity_4subplots(all_results, fig_path_png)
    print(f"[Saved] {fig_path_png}")


if __name__ == "__main__":
    main()
