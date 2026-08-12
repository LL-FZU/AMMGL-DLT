import os

import json

import csv

import argparse

from copy import deepcopy

from statistics import mean, pstdev


from config import get_default_config

from train_gcn import GCNTrainer


def apply_best_params(cfg, best_params_path: str):

    with open(best_params_path, "r", encoding="utf-8") as f:

        best = json.load(f)

    p = best["params"]

    cfg.training.learning_rate = p["lr"]

    cfg.model.hidden_dim = p["hidden_dim"]

    cfg.model.magif_out_dim = p["hidden_dim"]

    cfg.model.gcn_num_layers = p["gcn_num_layers"]

    cfg.model.gat_num_heads = p["gat_num_heads"]

    cfg.model.gcn_dropout = p["dropout"]

    cfg.model.gat_dropout = p["gat_dropout"]

    cfg.training.weight_decay = p["weight_decay"]

    cfg.training.batch_size = int(p["batch_size"])

    cfg.graph.gip_gamma = p.get("gip_gamma", cfg.graph.gip_gamma)

    cfg.graph.neg_sample_ratio = p["neg_sample_ratio"]


def all_features_on():

    return {
        "lnc_kmer2vec": True,
        "lnc_pseknc": True,
        "drug_maccs": True,
        "drug_graph": True,
    }


def structure_experiments():

    fm = all_features_on()

    return [
        {
            "name": "baseline_all",
            "model_type": "baseline",
            "feature_mask": deepcopy(fm),
        },
        {"name": "gcn_all", "model_type": "gcn", "feature_mask": deepcopy(fm)},
        {
            "name": "gat_only_all",
            "model_type": "gat_only",
            "feature_mask": deepcopy(fm),
        },
        {"name": "full_all", "model_type": "full", "feature_mask": deepcopy(fm)},
    ]


def baseline_9grid_experiments():

    lnc_states = {
        "both": {"lnc_kmer2vec": True, "lnc_pseknc": True},
        "only_kmer2vec": {"lnc_kmer2vec": True, "lnc_pseknc": False},
        "only_pseknc": {"lnc_kmer2vec": False, "lnc_pseknc": True},
    }

    drug_states = {
        "both": {"drug_maccs": True, "drug_graph": True},
        "only_maccs": {"drug_maccs": True, "drug_graph": False},
        "only_graph": {"drug_maccs": False, "drug_graph": True},
    }

    experiments = []

    for lnc_name, lnc_mask in lnc_states.items():

        for drug_name, drug_mask in drug_states.items():

            feature_mask = {**lnc_mask, **drug_mask}

            experiments.append(
                {
                    "name": f"baseline_lnc_{lnc_name}_drug_{drug_name}",
                    "model_type": "baseline",
                    "feature_mask": feature_mask,
                }
            )

    return experiments


def summarize_runs(run_rows):

    grouped = {}

    for row in run_rows:

        grouped.setdefault(row["exp_name"], []).append(row)

    out = []

    for exp_name, rows in grouped.items():

        aucs = [r["auc_mean"] for r in rows]

        auprs = [r["aupr_mean"] for r in rows]

        f1s = [r["f1_mean"] for r in rows]

        recalls = [r["recall_mean"] for r in rows]

        mccs = [r["mcc_mean"] for r in rows]

        out.append(
            {
                "exp_name": exp_name,
                "model_type": rows[0]["model_type"],
                "feature_mask": rows[0]["feature_mask"],
                "n_seeds": len(rows),
                "auc_mean": mean(aucs),
                "auc_std": pstdev(aucs) if len(aucs) > 1 else 0.0,
                "aupr_mean": mean(auprs),
                "aupr_std": pstdev(auprs) if len(auprs) > 1 else 0.0,
                "f1_mean": mean(f1s),
                "f1_std": pstdev(f1s) if len(f1s) > 1 else 0.0,
                "recall_mean": mean(recalls),
                "recall_std": pstdev(recalls) if len(recalls) > 1 else 0.0,
                "mcc_mean": mean(mccs),
                "mcc_std": pstdev(mccs) if len(mccs) > 1 else 0.0,
            }
        )

    return out


def write_csv(path, rows, fieldnames):

    with open(path, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        writer.writeheader()

        for row in rows:

            writer.writerow(row)


def run_suite(experiments, suite_name, args):

    suite_dir = os.path.join(args.output_dir, suite_name)

    os.makedirs(suite_dir, exist_ok=True)

    run_rows = []

    for exp in experiments:

        for seed in args.seeds:

            cfg = get_default_config()

            apply_best_params(cfg, args.best_params)

            cfg.training.seed = seed

            if args.epochs is not None:

                cfg.training.epochs = args.epochs

            run_dir = os.path.join(suite_dir, exp["name"], f"seed_{seed}")

            os.makedirs(run_dir, exist_ok=True)

            cfg.output_dir = run_dir

            print("\n" + "=" * 90)

            print(
                f"[Ablation:{suite_name}] exp={exp['name']} | model={exp['model_type']} | seed={seed}"
            )

            print(f"[Ablation:{suite_name}] feature_mask={exp['feature_mask']}")

            print("=" * 90)

            trainer = GCNTrainer(
                cfg,
                model_type=exp["model_type"],
                device=args.device,
                verbose=True,
                feature_mask=exp["feature_mask"],
            )

            summary = trainer.train()

            summary_path = os.path.join(run_dir, "summary.json")

            with open(summary_path, "w", encoding="utf-8") as f:

                json.dump(summary, f, indent=2, ensure_ascii=False)

            run_rows.append(
                {
                    "suite": suite_name,
                    "exp_name": exp["name"],
                    "model_type": exp["model_type"],
                    "seed": seed,
                    "feature_mask": json.dumps(exp["feature_mask"], ensure_ascii=False),
                    "auc_mean": summary["auc_mean"],
                    "auc_std": summary["auc_std"],
                    "aupr_mean": summary["aupr_mean"],
                    "aupr_std": summary["aupr_std"],
                    "f1_mean": summary["f1_mean"],
                    "f1_std": summary["f1_std"],
                    "recall_mean": summary["recall_mean"],
                    "recall_std": summary["recall_std"],
                    "mcc_mean": summary["mcc_mean"],
                    "mcc_std": summary["mcc_std"],
                }
            )

    per_seed_csv = os.path.join(suite_dir, "ablation_per_seed.csv")

    write_csv(
        per_seed_csv,
        run_rows,
        fieldnames=[
            "suite",
            "exp_name",
            "model_type",
            "seed",
            "feature_mask",
            "auc_mean",
            "auc_std",
            "aupr_mean",
            "aupr_std",
            "f1_mean",
            "f1_std",
            "recall_mean",
            "recall_std",
            "mcc_mean",
            "mcc_std",
        ],
    )

    agg_rows = summarize_runs(run_rows)

    for row in agg_rows:

        row["suite"] = suite_name

        row["feature_mask"] = json.dumps(row["feature_mask"], ensure_ascii=False)

    summary_csv = os.path.join(suite_dir, "ablation_summary.csv")

    write_csv(
        summary_csv,
        agg_rows,
        fieldnames=[
            "suite",
            "exp_name",
            "model_type",
            "feature_mask",
            "n_seeds",
            "auc_mean",
            "auc_std",
            "aupr_mean",
            "aupr_std",
            "f1_mean",
            "f1_std",
            "recall_mean",
            "recall_std",
            "mcc_mean",
            "mcc_std",
        ],
    )

    summary_json = os.path.join(suite_dir, "ablation_summary.json")

    with open(summary_json, "w", encoding="utf-8") as f:

        json.dump(agg_rows, f, indent=2, ensure_ascii=False)

    print(f"\n[{suite_name}] 完成")

    print(f"  - 单次结果: {per_seed_csv}")

    print(f"  - 聚合结果: {summary_csv}")

    print(f"  - 聚合JSON: {summary_json}")

    return run_rows, agg_rows


def main():

    parser = argparse.ArgumentParser(description="一键运行结构消融 + baseline 9组合消融")

    parser.add_argument(
        "--best_params",
        type=str,
        default="./results/tuning/best_params.json",
        help="tune.py 输出最优参数 JSON 路径",
    )

    parser.add_argument("--device", type=str, default="cuda", help="设备: cuda/cpu")

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
        help="随机种子列表，例如: --seeds 42 123 2024",
    )

    parser.add_argument(
        "--output_dir", type=str, default="./results/ablation", help="总输出目录"
    )

    parser.add_argument("--epochs", type=int, default=None, help="可选覆盖训练轮数（调试时可减小）")

    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["both", "structure", "baseline_9grid"],
        help="both: 同时跑结构消融+9组合；structure: 仅结构；baseline_9grid: 仅9组合",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    all_run_rows = []

    all_agg_rows = []

    if args.mode in ("both", "structure"):

        run_rows, agg_rows = run_suite(structure_experiments(), "structure", args)

        all_run_rows.extend(run_rows)

        all_agg_rows.extend(agg_rows)

    if args.mode in ("both", "baseline_9grid"):

        run_rows, agg_rows = run_suite(
            baseline_9grid_experiments(), "baseline_9grid", args
        )

        all_run_rows.extend(run_rows)

        all_agg_rows.extend(agg_rows)

    if args.mode == "both":

        merged_per_seed = os.path.join(args.output_dir, "all_ablation_per_seed.csv")

        write_csv(
            merged_per_seed,
            all_run_rows,
            fieldnames=[
                "suite",
                "exp_name",
                "model_type",
                "seed",
                "feature_mask",
                "auc_mean",
                "auc_std",
                "aupr_mean",
                "aupr_std",
                "f1_mean",
                "f1_std",
                "recall_mean",
                "recall_std",
                "mcc_mean",
                "mcc_std",
            ],
        )

        merged_summary = os.path.join(args.output_dir, "all_ablation_summary.csv")

        write_csv(
            merged_summary,
            all_agg_rows,
            fieldnames=[
                "suite",
                "exp_name",
                "model_type",
                "feature_mask",
                "n_seeds",
                "auc_mean",
                "auc_std",
                "aupr_mean",
                "aupr_std",
                "f1_mean",
                "f1_std",
                "recall_mean",
                "recall_std",
                "mcc_mean",
                "mcc_std",
            ],
        )

        merged_json = os.path.join(args.output_dir, "all_ablation_summary.json")

        with open(merged_json, "w", encoding="utf-8") as f:

            json.dump(all_agg_rows, f, indent=2, ensure_ascii=False)

        print("\n全部消融完成（结构 + baseline 9组合）")

        print(f"  - 总单次结果: {merged_per_seed}")

        print(f"  - 总聚合结果: {merged_summary}")

        print(f"  - 总聚合JSON: {merged_json}")


if __name__ == "__main__":

    main()
