"""Assess conditional ranking within drug, holding lncRNA context degree fixed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def pair_counts(group):
    pos = group.loc[group.y_true == 1, "y_score"].to_numpy()
    neg = group.loc[group.y_true == 0, "y_score"].to_numpy()
    diff = pos[:, None] - neg[None, :]
    if not diff.size:
        return None
    return dict(n_positive=len(pos), n_proxy_negative=len(neg), comparisons=diff.size,
                concordant=int((diff > 0).sum()), tied=int((diff == 0).sum()),
                score_range=float(np.ptp(group.y_score.to_numpy())))


def evaluate(predictions):
    rows = []
    for (seed, fold, drug), g in predictions.groupby(["split_seed", "fold", "drug_idx"]):
        subsets = [("all", -1, g)]
        subsets.extend(("same_degree", d, sub) for d, sub in g.groupby("lnc_train_degree"))
        for scope, degree, part in subsets:
            counts = pair_counts(part)
            if counts:
                rows.append(dict(split_seed=seed, fold=fold, drug_idx=drug, drug=g.drug.iloc[0],
                                 scope=scope, lnc_degree=degree, **counts))
    return pd.DataFrame(rows)


def summarize(groups):
    rows = []
    for scope, df in (("all", groups[groups.scope == "all"]),
                      ("same_degree", groups[groups.scope == "same_degree"]),
                      ("zero_degree", groups[groups.lnc_degree == 0])):
        for (seed, fold), group in df.groupby(["split_seed", "fold"]):
            n = int(group.comparisons.sum())
            score = (group.concordant.sum() + group.tied.sum() * 0.5) / n
            rows.append(dict(split_seed=seed, fold=fold, scope=scope, n_groups=len(group),
                             near_ties=int((group.score_range <= 1e-6).sum()),
                             comparisons=n, conditional_auc=score))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Parent of seed_*/ prediction folders")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = sorted(args.source.glob("seed_*/fold*_test_predictions.csv"))
    if not files:
        parser.error("Missing test predictions")
    pred = pd.concat([pd.read_csv(file, keep_default_na=False) for file in files])
    if pred.duplicated(["split_seed", "lnc_idx", "drug_idx"]).any():
        raise ValueError("Duplicate test pair in a repeat")
    if "lnc_train_degree" not in pred:
        parser.error("Predictions must contain lnc_train_degree")
    # Recover the original float32 neural scores from the CSV representation.
    pred["y_score"] = pred.y_score.astype(np.float32).astype(float)
    groups = evaluate(pred)
    if groups.empty:
        parser.error("No eligible groups")
    folds = summarize(groups)
    args.output.mkdir(parents=True, exist_ok=False)
    groups.to_csv(args.output / "groups.csv", index=False)
    folds.to_csv(args.output / "folds.csv", index=False)
    print(folds.groupby("scope").agg({"conditional_auc": "mean", "comparisons": "sum",
                                      "n_groups": "sum", "near_ties": "sum"}))


if __name__ == "__main__":
    main()
