"""Approximate corrected paired test for aligned repeated cross-validation results."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

KEYS = ["split_seed", "fold"]
SCORES = ["auc", "aupr", "f1", "precision", "recall"]


def read_runs(folder):
    files = sorted(folder.glob("seed_*/fold_metrics.csv"))
    if len(files) < 2:
        raise ValueError("Need at least two repeated partitions under seed_*/")
    frames = []
    for file in files:
        run = pd.read_csv(file)
        if run.split_seed.nunique() != 1 or set(run.fold) != set(range(len(run))):
            raise ValueError(f"Invalid fold numbering: {file}")
        if len(run) < 2 or run.split_sha256.isna().any():
            raise ValueError("Missing split identifiers or folds")
        frames.append(run)
    df = pd.concat(frames).set_index(KEYS, verify_integrity=True).sort_index()
    if df.groupby(level="split_seed").size().nunique() != 1:
        raise ValueError("Different numbers of folds")
    if not np.isfinite(df[SCORES]).all().all():
        raise ValueError("Missing or invalid metrics")
    return df


def compare(a, b):
    if not a.split_sha256.equals(b.split_sha256):
        raise ValueError("Unpaired experiments: check seeds, folds and split hashes")
    k = a.index.get_level_values("fold").nunique()
    diff = a[SCORES] - b[SCORES]
    n = len(diff)
    # Nadeau-Bengio correction with the outer test/development ratio.
    se = diff.std(ddof=1) * np.sqrt(1 / n + 1 / (k - 1))
    delta = diff.mean()
    half = t.ppf(.975, n - 1) * se
    p = 2 * t.sf((delta / se.where(se > 0)).abs(), n - 1)
    table = pd.DataFrame(dict(mean_delta=delta, ci_low=delta - half,
                              ci_high=delta + half, p_two_sided=p,
                              wins=(diff > 0).sum(), ties=(diff == 0).sum(), n=n))
    table.loc[se == 0, ["ci_low", "ci_high"]] = np.nan
    return diff, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    diff, table = compare(read_runs(args.model), read_runs(args.reference))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    diff.to_csv(args.output_dir / "paired_deltas.csv")
    table.to_csv(args.output_dir / "paired_summary.csv", index_label="metric")
    print(table)
