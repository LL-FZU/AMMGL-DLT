"""A two-endpoint degree-only diagnostic on exported internal splits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from train_gcn import classification, ranking, threshold_for_f1


def degree_features(train, pairs):
    """Count context positives only. Remove the queried edge also for fitting."""
    train_pos = train[train.label == 1]
    keys = ["lnc_idx", "drug_idx"]
    present = pd.MultiIndex.from_frame(pairs[keys]).isin(
        pd.MultiIndex.from_frame(train_pos[keys]))
    columns = []
    for key in keys:
        degree = pairs[key].map(train_pos[key].value_counts()).fillna(0).to_numpy() - present
        columns.extend([np.log1p(degree), degree == 0])
    return np.column_stack(columns)


def evaluate(path):
    frame = pd.read_csv(path)
    keys = ["lnc_idx", "drug_idx"]
    if (frame.duplicated(keys).any() or frame.split_seed.nunique() != 1 or
            frame.fold.nunique() != 1 or set(frame.split) != {"train", "val", "test"}):
        raise ValueError(f"Invalid split: {path}")
    train, val, test = [frame[frame.split == k] for k in ("train", "val", "test")]
    model = LogisticRegression(C=1., solver="lbfgs", max_iter=1000)
    model.fit(degree_features(train, train), train.label)
    vp = model.predict_proba(degree_features(train, val))[:, 1]
    threshold = threshold_for_f1(val.label.to_numpy(), vp)
    y = test.label.to_numpy()
    p = model.predict_proba(degree_features(train, test))[:, 1]
    row = dict(split_seed=int(frame.split_seed.iloc[0]), fold=int(frame.fold.iloc[0]),
               split_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               threshold=threshold, **ranking(y, p), **classification(y, p, threshold))
    features = degree_features(train, test)
    return row, test.rename(columns={"label": "y_true"}).assign(
        y_score=p, threshold=threshold, lnc_train_degree=np.rint(np.expm1(features[:, 0])),
        drug_train_degree=np.rint(np.expm1(features[:, 2])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory with seed_*/fold*_splits.csv")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = sorted(args.source.glob("seed_*/fold*_splits.csv"))
    if not files:
        parser.error("No split files found")
    args.output.mkdir(exist_ok=False, parents=True)
    rows = []
    for file in files:
        row, pred = evaluate(file)
        rows.append(row)
        folder = args.output / file.parent.name
        folder.mkdir(exist_ok=True)
        pred.to_csv(folder / f"fold{row['fold']}_test_predictions.csv", index=False)
    df = pd.DataFrame(rows)
    for seed, group in df.groupby("split_seed"):
        group.to_csv(args.output / f"seed_{seed}" / "fold_metrics.csv", index=False)
    means = df.groupby("split_seed")[["auc", "aupr", "f1", "precision", "recall"]].mean()
    means.to_csv(args.output / "repeat_means.csv")
    print(means.agg(["mean", "std"]))


if __name__ == "__main__":
    main()
