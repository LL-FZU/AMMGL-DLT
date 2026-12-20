"""Shared evaluation protocol for structural and input-view ablations."""
import argparse
from copy import deepcopy
from pathlib import Path

import pandas as pd

from train_gcn import GCNTrainer, METRICS, common_args, configurations, write_json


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
        {"name": "concat_all", "model_type": "concat", "feature_mask": deepcopy(fm)},
        {"name": "gcn_all", "model_type": "gcn", "feature_mask": deepcopy(fm)},
        {
            "name": "gat_only_all",
            "model_type": "gat_only",
            "feature_mask": deepcopy(fm),
        },
        {"name": "uniform_all", "model_type": "uniform", "feature_mask": deepcopy(fm)},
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, "results/ablation")
    parser.add_argument("--mode", default="both", choices=["both", "structure", "baseline_9grid"])
    args = parser.parse_args()
    root = Path(args.output_dir)
    suites = {"structure": structure_experiments(), "baseline_9grid": baseline_9grid_experiments()}
    rows, hashes, summaries = [], {}, []
    for suite, experiments in suites.items():
        if args.mode not in ("both", suite):
            continue
        for exp in experiments:
            for cfg in configurations(args):
                seed = cfg.kfold.random_state
                cfg.output_dir = str(root / suite / exp["name"] / f"seed_{seed}")
                res = GCNTrainer(cfg, exp["model_type"], args.device, feature_mask=exp["feature_mask"]).train()
                checks = [r["split_sha256"] for r in res["fold_metrics"]]
                if hashes.setdefault(seed, checks) != checks:
                    raise ValueError("Different samples across ablations")
                row = dict(suite=suite, exp_name=exp["name"], model_type=exp["model_type"], seed=seed)
                for name in METRICS:
                    for suffix in ("_mean", "_std"):
                        row[name + suffix] = res[name + suffix]
                rows.append(row)
        df = pd.DataFrame([r for r in rows if r["suite"] == suite])
        df.to_csv(root / suite / "ablation_per_seed.csv", index=False)
        summary = []
        for name, sub in df.groupby("exp_name", sort=False):
            row = dict(suite=suite, exp_name=name, model_type=sub.model_type.iloc[0], n_seeds=len(sub))
            for metric in METRICS:
                values = sub[metric + "_mean"]
                row[metric + "_mean"] = float(values.mean())
                row[metric + "_std"] = float(values.std()) if len(values) > 1 else None
            summary.append(row)
        pd.DataFrame(summary).to_csv(root / suite / "ablation_summary.csv", index=False)
        write_json(root / suite / "ablation_summary.json", summary)
        summaries.extend(summary)
    if args.mode == "both":
        pd.DataFrame(rows).to_csv(root / "all_ablation_per_seed.csv", index=False)
        pd.DataFrame(summaries).to_csv(root / "all_ablation_summary.csv", index=False)
        write_json(root / "all_ablation_summary.json", summaries)


if __name__ == "__main__":
    main()
