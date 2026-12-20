"""Fixed-configuration evaluation. The only selection data are inner validation pairs."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, TensorDataset

from config import Config
from data.propagation import MODES, context_inputs
from data import LncDrugDataset, GraphBuilder
from models import BaselineModel, FullModel, GATOnlyModel, GCNModel
from models.concat import NoMAGIFConcatModel
from utils import set_seed

MODELS = dict(full=FullModel, gcn=GCNModel, gat_only=GATOnlyModel,
              baseline=BaselineModel, concat=NoMAGIFConcatModel, uniform=FullModel)
FEATURES = ("lnc_kmer2vec", "lnc_pseknc", "drug_maccs", "drug_graph")
METRICS = ("auc", "aupr", "f1", "precision", "recall", "mcc")


def ranking(y, p):
    return {"auc": float(roc_auc_score(y, p)), "aupr": float(average_precision_score(y, p))}


def threshold_for_f1(y, p):
    # Inclusive grid. In a tie choose the smallest threshold.
    grid = np.arange(5, 96) / 100
    pred = p[:, None] >= grid
    f1 = 2 * (pred * y[:, None]).sum(0) / (y.sum() + pred.sum(0))
    return float(grid[f1.argmax()])


def classification(y, p, threshold):
    pred = p >= threshold
    return {"f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, pred))}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def split_frame(graph, lnc_ids, drug_ids, fold, seed, names):
    frames = []
    for name in names:
        i, j, y = graph["pairs"][name]
        frames.append(pd.DataFrame(dict(split_seed=seed, fold=fold, split=name,
                                        lnc_idx=i, drug_idx=j, lncRNA=np.asarray(lnc_ids)[i],
                                        drug=np.asarray(drug_ids)[j], label=y.astype(int))))
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated(["lnc_idx", "drug_idx"]).any():
        raise ValueError("Duplicate pair in fold")
    return frame


def predict_scores(model, forward, loader, device):
    model.eval()
    with torch.no_grad():
        probs = [torch.sigmoid(forward(i.to(device), j.to(device))).cpu()
                 for i, j, _ in loader]
    return torch.cat(probs).numpy()


class GCNTrainer:
    def __init__(self, cfg, model_type="full", device="cpu", verbose=True, feature_mask=None):
        self.cfg, self.kind, self.device = cfg, model_type, torch.device(device)
        self.verbose = verbose
        self.root = Path(cfg.output_dir)
        self.mask = {name: True for name in FEATURES}
        self.mask.update(feature_mask or {})
        self.data = LncDrugDataset(**vars(cfg.data), verbose=False)
        self.assoc = self.data.get_association_matrix()
        self.ids = self.data.get_ids()
        arrays = (*self.data.get_lnc_features(), *self.data.get_drug_features())
        self.features = tuple(torch.as_tensor(a if self.mask[k] else np.zeros_like(a),
                                              dtype=torch.float32, device=self.device)
                              for k, a in zip(FEATURES, arrays))
        self.builder = GraphBuilder(gip_gamma=cfg.graph.gip_gamma,
                                    similarity_threshold=cfg.graph.similarity_threshold,
                                    neg_sample_ratio=cfg.graph.neg_sample_ratio,
                                    n_splits=cfg.kfold.n_splits, verbose=False)
        t = cfg.training
        if t.early_stopping_metric not in ("auc", "aupr"):
            raise ValueError("early_stopping_metric must be auc or aupr")
        if min(t.epochs, t.early_stopping_patience) < 1 or t.batch_size < 2:
            raise ValueError("Require positive epochs/patience and batch_size >= 2")
        if t.optimizer.lower() != "adam" or t.use_scheduler or not t.use_early_stopping:
            raise ValueError("Protocol uses Adam with constant learning rate and early stopping")
        if not cfg.kfold.shuffle:
            raise ValueError("Repeated CV requires shuffled folds")

    def make_model(self, graph):
        g = self.cfg.graph
        if g.propagation not in MODES:
            raise ValueError(f"Unknown propagation mode: {g.propagation}")
        supported = g.propagation in ("supported", "masked")
        m = self.cfg.model
        params = {name + "_dim": x.shape[1] for name, x in zip(FEATURES, self.features)}
        params.update(hidden_dim=m.hidden_dim, activation=m.activation,
                      dropout=m.magif_dropout if self.kind in ("baseline", "concat")
                      else m.gcn_dropout)
        if self.kind != "concat":
            params["feat_dim"] = m.magif_out_dim
        if self.kind in ("gcn", "full", "uniform"):
            params["gcn_num_layers"] = m.gcn_num_layers
            if g.propagation != "legacy":
                params["use_residual"] = True
        if self.kind in ("gat_only", "full", "uniform"):
            if supported:
                params["stable_attention"] = True
            params.update(gat_num_heads=m.gat_num_heads, gat_dropout=m.gat_dropout)
        model = MODELS[self.kind](**params).to(self.device)
        if self.kind == "uniform":
            for branch in (model.dual_magif.lnc_magif, model.dual_magif.drug_magif):
                for gate in (branch.gate1, branch.gate2):
                    torch.nn.init.zeros_(gate.weight)
                    torch.nn.init.zeros_(gate.bias)
                    gate.requires_grad_(False)
        if self.kind in ("baseline", "concat"):
            a, b, c, d = self.features

            def forward(i, j):
                return model(a[i], b[i], c[j], d[j])
        elif supported:
            matrix = torch.as_tensor(graph["train_association_matrix"], device=self.device)
            args = (matrix, "full" if self.kind == "uniform" else self.kind, g.gip_gamma, g.similarity_threshold)
            fixed = context_inputs(*args)

            def forward(i, j):
                # Evaluation always uses only the original training positives.
                hide = model.training and g.propagation == "masked"
                inputs = context_inputs(*args, exclude=(i, j)) if hide else fixed
                return model(*self.features, *inputs, i, j)
        else:
            inputs = list(self.features)
            if self.kind in ("gcn", "full", "uniform"):
                inputs.extend(torch.as_tensor(graph[key], device=self.device)
                              for key in ("lnc_graph", "drug_graph"))
            if self.kind in ("gat_only", "full", "uniform"):
                inputs.append(torch.as_tensor(graph["bipartite_graph"]["edge_index"],
                                              device=self.device, dtype=torch.long))

            def forward(i, j):
                return model(*inputs, i, j)
        return model, params, forward

    def train_fold(self, fold, validation_only=False):
        t = self.cfg.training
        split_seed = self.cfg.kfold.random_state
        init_seed = t.seed + fold
        set_seed(init_seed)
        graph = self.builder.build_fold_graphs(self.assoc, fold_idx=fold, random_state=split_seed)
        names = ("train", "val") if validation_only else ("train", "val", "test")
        frame = split_frame(graph, *self.ids, fold, split_seed, names)
        raw = frame.to_csv(index=False, lineterminator="\n").encode()
        digest = hashlib.sha256(raw).hexdigest()
        (self.root / f"fold{fold}_splits.csv").write_bytes(raw)
        loaders = {}
        for name in names:
            ds = TensorDataset(*(torch.from_numpy(x) for x in graph["pairs"][name]))
            # Use a dedicated shuffle stream, independent of feature dimensions and dropout.
            if name == "train" and len(ds) % t.batch_size == 1:
                raise ValueError("Choose a batch size that avoids singleton BatchNorm batches")
            loaders[name] = DataLoader(ds, batch_size=t.batch_size, shuffle=name == "train",
                                       generator=torch.Generator().manual_seed(init_seed))
        model, params, forward = self.make_model(graph)
        opt = torch.optim.Adam(model.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        best_score, history = -np.inf, []
        vy = graph["pairs"]["val"][2]
        for epoch in range(1, t.epochs + 1):
            model.train()
            total = 0.0
            for i, j, y in loaders["train"]:
                opt.zero_grad()
                loss = loss_fn(forward(i.to(self.device), j.to(self.device)), y.to(self.device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at fold {fold}, epoch {epoch}")
                loss.backward()
                opt.step()
                total += loss.item() * len(y)
            prob = predict_scores(model, forward, loaders["val"], self.device)
            scores = ranking(vy, prob)
            history.append(dict(epoch=epoch, train_loss=total / len(loaders["train"].dataset),
                                val_auc=scores["auc"], val_aupr=scores["aupr"]))
            value = scores[t.early_stopping_metric]
            if value > best_score:
                best_score, best_epoch = value, epoch
                best_val, best_prob = scores, prob
                if not validation_only:
                    weights = copy.deepcopy(model.state_dict())
            if epoch - best_epoch >= t.early_stopping_patience:
                break
        pd.DataFrame(history).to_csv(self.root / f"fold{fold}_history.csv", index=False)
        row = dict(fold=fold, split_seed=split_seed, init_seed=init_seed, split_sha256=digest,
                   best_epoch=best_epoch, val_auc=best_val["auc"], val_aupr=best_val["aupr"])
        if validation_only:
            return row
        threshold = threshold_for_f1(vy, best_prob)
        model.load_state_dict(weights)
        # Single outer test pass, only after weights and threshold are frozen.
        p = predict_scores(model, forward, loaders["test"], self.device)
        i, j, y = graph["pairs"]["test"]
        row.update(threshold=threshold, **ranking(y, p), **classification(y, p, threshold))
        train = graph["train_association_matrix"]
        drug_degree = train.sum(axis=0)[j]
        lnc_degree = train.sum(axis=1)[i]
        for seen_lnc in (False, True):
            for seen_drug in (False, True):
                group = (lnc_degree > 0) == seen_lnc
                group &= (drug_degree > 0) == seen_drug
                row[f"positive_seen_lnc{int(seen_lnc)}_drug{int(seen_drug)}"] = int(y[group].sum())
        for side, degree in (("drug", drug_degree), ("lnc", lnc_degree)):
            row.update({f"{side}_degree_{key}": val for key, val in ranking(y, degree).items()})
        pred = frame[frame.split == "test"].copy().rename(columns={"label": "y_true"})
        pred["y_score"], pred["threshold"] = p, threshold
        pred["drug_train_degree"], pred["lnc_train_degree"] = drug_degree, lnc_degree
        pred.to_csv(self.root / f"fold{fold}_test_predictions.csv", index=False)
        torch.save(dict(protocol=2, fold_idx=fold, model_type=self.kind, model_cfg=params,
                        model_state=model.state_dict(), best_t=threshold, val_auc=row["val_auc"],
                        test_metrics={k: row[k] for k in METRICS}, graph_cfg=vars(self.cfg.graph),
                        feature_mask=self.mask), self.root / f"model_fold{fold}.pt")
        return row

    def train(self, validation_only=False):
        self.root.mkdir(parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            raise FileExistsError(f"Use a fresh output directory to avoid mixing runs: {self.root}")
        write_json(self.root / "config.json", dict(**self.cfg.to_dict(), model_type=self.kind,
                   device=str(self.device), feature_mask=self.mask, validation_only=validation_only,
                   numpy_version=np.__version__, torch_version=str(torch.__version__)))
        rows = []
        for f in range(self.cfg.kfold.n_splits):
            row = self.train_fold(f, validation_only)
            rows.append(row)
            if self.verbose:
                print(row, flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(self.root / "fold_metrics.csv", index=False)
        summary = dict(fold_metrics=rows, model_type=self.kind, feature_mask=self.mask,
                       n_folds=len(rows), seed=self.cfg.training.seed,
                       split_seed=self.cfg.kfold.random_state, validation_only=validation_only)
        if not validation_only:
            pred = pd.concat(pd.read_csv(self.root / f"fold{f}_test_predictions.csv",
                                         keep_default_na=False) for f in range(len(rows)))
            if pred.duplicated(["lnc_idx", "drug_idx"]).any():
                raise ValueError("Outer test folds overlap")
            summary["prediction_file"] = "all_test_predictions.csv"
            pred.to_csv(self.root / summary["prediction_file"], index=False)
        for key in (("val_auc", "val_aupr") if validation_only else METRICS):
            summary[key + "_mean"] = float(df[key].mean())
            summary[key + "_std"] = float(df[key].std(ddof=1))
        write_json(self.root / "summary.json", summary)
        return summary


def common_args(parser, default_dir):
    parser.add_argument("--propagation", choices=MODES, help="Graph protocol (default masked for new runs)")
    parser.add_argument("--config", help="Optional fixed Config JSON")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", default=default_dir)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--init_seed", type=int, help="Hold initialization seed fixed across splits")
    parser.add_argument("--epochs", type=int, help="Maximum epochs, including early stopping")


def configurations(args):
    base = Config.load(args.config) if args.config else Config()
    if getattr(args, "propagation", None):
        base.graph.propagation = args.propagation
    seeds = args.seeds or [args.seed if args.seed is not None else base.kfold.random_state]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeat seeds must be distinct")
    for seed in seeds:
        cfg = copy.deepcopy(base)
        cfg.kfold.random_state = seed
        if args.init_seed is not None:
            cfg.training.seed = args.init_seed
        elif args.seeds or args.seed is not None:
            cfg.training.seed = seed
        cfg.training.device = args.device
        if args.epochs is not None:
            cfg.training.epochs = args.epochs
        yield cfg


def main(default_model="full"):
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, f"results/{default_model}")
    parser.add_argument("--model_type", choices=MODELS, default=default_model)
    for name in FEATURES:
        parser.add_argument("--disable_" + name, action="store_true")
    args = parser.parse_args()
    mask = {name: not getattr(args, "disable_" + name) for name in FEATURES}
    root = Path(args.output_dir)
    rows = []
    for cfg in configurations(args):
        seed = cfg.kfold.random_state
        cfg.output_dir = str(root / f"seed_{seed}" if args.seeds else root)
        trainer = GCNTrainer(cfg, args.model_type, args.device, feature_mask=mask)
        summary = trainer.train()
        rows.extend(summary["fold_metrics"])
        plot_history(trainer.root)
    if args.seeds:
        df = pd.DataFrame(rows)
        df.to_csv(root / "all_folds.csv", index=False)
        means = df.groupby("split_seed")[list(METRICS)].mean()
        means.to_csv(root / "repeat_means.csv")
        if len(means) > 1:
            means.agg(["mean", "std"]).T.to_csv(root / "repeat_summary.csv")


def plot_history(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for i, file in enumerate(sorted(root.glob("fold*_history.csv"))):
        df = pd.read_csv(file)
        for ax, key in zip(axes, ("train_loss", "val_aupr")):
            ax.plot(df.epoch, df[key], label=f"Fold {i + 1}")
    for ax, title in zip(axes, ("Training loss", "Validation AUPR")):
        ax.set(xlabel="Epoch", ylabel=title)
        ax.grid(axis="y", alpha=.25)
    axes[1].legend(fontsize=8)
    fig.savefig(root / "convergence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
