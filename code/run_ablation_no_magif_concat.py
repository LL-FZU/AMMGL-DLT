import os

import json

import csv

import copy

import argparse

from statistics import mean, pstdev


import numpy as np

import torch

import torch.nn as nn

import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    recall_score,
)


from config import get_default_config

from data.dataset import LncDrugDataset

from data.graph_builder import GraphBuilder

from train_gcn import ImprovedEarlyStopping

from utils import set_seed, Logger, print_model_info, count_parameters


class NoMAGIFConcatModel(nn.Module):
    def __init__(
        self,
        lnc_kmer2vec_dim: int = 256,
        lnc_pseknc_dim: int = 154,
        drug_maccs_dim: int = 166,
        drug_graph_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
        num_layers: int = 2,
    ):

        super().__init__()

        if activation == "relu":

            act_layer = nn.ReLU

        elif activation == "elu":

            act_layer = nn.ELU

        elif activation == "gelu":

            act_layer = nn.GELU

        else:

            raise ValueError(f"未知的激活函数：{activation}")

        self.lnc_feat_dim = lnc_kmer2vec_dim + lnc_pseknc_dim

        self.drug_feat_dim = drug_maccs_dim + drug_graph_dim

        self.pair_feat_dim = self.lnc_feat_dim + self.drug_feat_dim

        layers = []

        in_dim = self.pair_feat_dim

        for _ in range(num_layers):

            layers.append(nn.Linear(in_dim, hidden_dim))

            if use_batch_norm:

                layers.append(nn.BatchNorm1d(hidden_dim))

            layers.append(act_layer())

            layers.append(nn.Dropout(dropout))

            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        lnc_kmer2vec: torch.Tensor,
        lnc_pseknc: torch.Tensor,
        drug_maccs: torch.Tensor,
        drug_graph: torch.Tensor,
    ) -> torch.Tensor:

        lnc_feat = torch.cat([lnc_kmer2vec, lnc_pseknc], dim=1)

        drug_feat = torch.cat([drug_maccs, drug_graph], dim=1)

        pair_feat = torch.cat([lnc_feat, drug_feat], dim=1)

        logits = self.mlp(pair_feat).squeeze(1)

        return logits


class NoMAGIFConcatTrainer:
    def __init__(self, cfg, device="cuda", verbose=True, feature_mask=None):

        self.cfg = cfg

        self.device = device

        self.verbose = verbose

        self.model_type = "baseline_no_magif_concat"

        default_mask = {
            "lnc_kmer2vec": True,
            "lnc_pseknc": True,
            "drug_maccs": True,
            "drug_graph": True,
        }

        self.feature_mask = (
            default_mask if feature_mask is None else {**default_mask, **feature_mask}
        )

        log_path = os.path.join(cfg.output_dir, "train_baseline_no_magif_concat.log")

        self.logger = Logger(log_path)

        if verbose:

            self.logger.log(f"[INFO] 模型类型：{self.model_type}")

            self.logger.log(f"[INFO] 设备：{device}")

            self.logger.log(f"[INFO] 输出目录：{cfg.output_dir}")

    def load_data(self):

        if self.verbose:

            self.logger.log("\n[INFO] 加载数据...")

        self.dataset = LncDrugDataset(
            lnc_kmer2vec_dir=self.cfg.data.lnc_kmer2vec_dir,
            lnc_pseknc_dir=self.cfg.data.lnc_pseknc_dir,
            drug_maccs_dir=self.cfg.data.drug_maccs_dir,
            drug_graph_dir=self.cfg.data.drug_graph_dir,
            association_matrix_path=self.cfg.data.association_matrix_path,
            verbose=self.verbose,
        )

        self.lnc_kmer2vec, self.lnc_pseknc = self.dataset.get_lnc_features()

        self.drug_maccs, self.drug_graph = self.dataset.get_drug_features()

        self.assoc = self.dataset.get_association_matrix()

        self.lnc_ids, self.drug_ids = self.dataset.get_ids()

        if not self.feature_mask["lnc_kmer2vec"]:

            self.lnc_kmer2vec = np.zeros_like(self.lnc_kmer2vec)

        if not self.feature_mask["lnc_pseknc"]:

            self.lnc_pseknc = np.zeros_like(self.lnc_pseknc)

        if not self.feature_mask["drug_maccs"]:

            self.drug_maccs = np.zeros_like(self.drug_maccs)

        if not self.feature_mask["drug_graph"]:

            self.drug_graph = np.zeros_like(self.drug_graph)

        if self.verbose:

            self.logger.log("[INFO] 数据加载完成")

            self.logger.log(f"  lncRNA: {len(self.lnc_ids)}")

            self.logger.log(f"  drug: {len(self.drug_ids)}")

            self.logger.log(f"  已知关联: {int(self.assoc.sum())}")

    def prepare_fold_data(self, fold_idx):

        builder = GraphBuilder(
            gip_gamma=self.cfg.graph.gip_gamma,
            neg_sample_ratio=self.cfg.graph.neg_sample_ratio,
            n_splits=self.cfg.kfold.n_splits,
            verbose=False,
        )

        fold_graphs = builder.build_fold_graphs(
            association_matrix=self.assoc,
            fold_idx=fold_idx,
            train_ratio=0.6,
            val_ratio=0.2,
            random_state=self.cfg.training.seed + fold_idx,
        )

        train_edges = fold_graphs["train_edges"]

        val_edges = fold_graphs["val_edges"]

        test_edges = fold_graphs["test_edges"]

        neg_edges = fold_graphs["neg_edges"]

        neg_lnc_idx, neg_drug_idx = neg_edges

        n_neg = len(neg_lnc_idx)

        rng = np.random.default_rng(self.cfg.training.seed)

        neg_perm = rng.permutation(n_neg)

        neg_lnc_idx = neg_lnc_idx[neg_perm]

        neg_drug_idx = neg_drug_idx[neg_perm]

        n_train_pos = len(train_edges[0])

        n_val_pos = len(val_edges[0])

        n_test_pos = len(test_edges[0])

        n_pos_total = n_train_pos + n_val_pos + n_test_pos

        n_train_neg = int(n_neg * n_train_pos / n_pos_total)

        n_val_neg = int(n_neg * n_val_pos / n_pos_total)

        n_test_neg = n_neg - n_train_neg - n_val_neg

        train_neg_lnc = neg_lnc_idx[:n_train_neg]

        train_neg_drug = neg_drug_idx[:n_train_neg]

        val_neg_lnc = neg_lnc_idx[n_train_neg : n_train_neg + n_val_neg]

        val_neg_drug = neg_drug_idx[n_train_neg : n_train_neg + n_val_neg]

        test_neg_lnc = neg_lnc_idx[n_train_neg + n_val_neg :]

        test_neg_drug = neg_drug_idx[n_train_neg + n_val_neg :]

        train_lnc_idx = np.concatenate([train_edges[0], train_neg_lnc])

        train_drug_idx = np.concatenate([train_edges[1], train_neg_drug])

        train_labels = np.concatenate(
            [
                np.ones(n_train_pos, dtype=np.float32),
                np.zeros(n_train_neg, dtype=np.float32),
            ]
        )

        perm = np.random.permutation(len(train_labels))

        train_lnc_idx = train_lnc_idx[perm]

        train_drug_idx = train_drug_idx[perm]

        train_labels = train_labels[perm]

        val_lnc_idx = np.concatenate([val_edges[0], val_neg_lnc])

        val_drug_idx = np.concatenate([val_edges[1], val_neg_drug])

        val_labels = np.concatenate(
            [
                np.ones(n_val_pos, dtype=np.float32),
                np.zeros(n_val_neg, dtype=np.float32),
            ]
        )

        test_lnc_idx = np.concatenate([test_edges[0], test_neg_lnc])

        test_drug_idx = np.concatenate([test_edges[1], test_neg_drug])

        test_labels = np.concatenate(
            [
                np.ones(n_test_pos, dtype=np.float32),
                np.zeros(n_test_neg, dtype=np.float32),
            ]
        )

        if self.verbose:

            self.logger.log(f"\n[INFO] 准备 Fold {fold_idx} 数据...")

            self.logger.log(
                f"  训练样本: {len(train_labels)} (正: {int((train_labels == 1).sum())}, 负: {int((train_labels == 0).sum())})"
            )

            self.logger.log(
                f"  验证样本: {len(val_labels)} (正: {int((val_labels == 1).sum())}, 负: {int((val_labels == 0).sum())})"
            )

            self.logger.log(
                f"  测试样本: {len(test_labels)} (正: {int((test_labels == 1).sum())}, 负: {int((test_labels == 0).sum())})"
            )

        return {
            "train": (train_lnc_idx, train_drug_idx, train_labels),
            "val": (val_lnc_idx, val_drug_idx, val_labels),
            "test": (test_lnc_idx, test_drug_idx, test_labels),
        }

    def create_dataloaders(self, fold_data, batch_size):

        dataloaders = {}

        for split in ["train", "val", "test"]:

            lnc_idx, drug_idx, labels = fold_data[split]

            lnc_kmer = torch.from_numpy(self.lnc_kmer2vec[lnc_idx]).float()

            lnc_pseknc = torch.from_numpy(self.lnc_pseknc[lnc_idx]).float()

            drug_maccs = torch.from_numpy(self.drug_maccs[drug_idx]).float()

            drug_graph = torch.from_numpy(self.drug_graph[drug_idx]).float()

            labels_tensor = torch.from_numpy(labels).float()

            dataset = TensorDataset(
                lnc_kmer, lnc_pseknc, drug_maccs, drug_graph, labels_tensor
            )

            dataloaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split == "train"),
                num_workers=0,
            )

        return dataloaders

    def train_epoch(self, model, dataloader, optimizer, criterion):

        model.train()

        total_loss = 0.0

        n_samples = 0

        for batch in dataloader:

            lnc_kmer, lnc_pseknc, drug_maccs, drug_graph, labels = batch

            lnc_kmer = lnc_kmer.to(self.device)

            lnc_pseknc = lnc_pseknc.to(self.device)

            drug_maccs = drug_maccs.to(self.device)

            drug_graph = drug_graph.to(self.device)

            labels = labels.to(self.device)

            logits = model(lnc_kmer, lnc_pseknc, drug_maccs, drug_graph)

            loss = criterion(logits, labels)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * len(labels)

            n_samples += len(labels)

        return total_loss / n_samples

    def evaluate(self, model, dataloader, threshold=0.5):

        model.eval()

        all_labels = []

        all_probs = []

        with torch.no_grad():

            for batch in dataloader:

                lnc_kmer, lnc_pseknc, drug_maccs, drug_graph, labels = batch

                lnc_kmer = lnc_kmer.to(self.device)

                lnc_pseknc = lnc_pseknc.to(self.device)

                drug_maccs = drug_maccs.to(self.device)

                drug_graph = drug_graph.to(self.device)

                logits = model(lnc_kmer, lnc_pseknc, drug_maccs, drug_graph)

                probs = torch.sigmoid(logits)

                all_labels.append(labels.cpu().numpy())

                all_probs.append(probs.cpu().numpy())

        all_labels = np.concatenate(all_labels)

        all_probs = np.concatenate(all_probs)

        auc = roc_auc_score(all_labels, all_probs)

        aupr = average_precision_score(all_labels, all_probs)

        preds = (all_probs >= threshold).astype(int)

        f1 = f1_score(all_labels, preds, zero_division=0)

        recall = recall_score(all_labels, preds, zero_division=0)

        mcc = matthews_corrcoef(all_labels, preds)

        return {
            "auc": auc,
            "aupr": aupr,
            "f1": f1,
            "recall": recall,
            "mcc": mcc,
            "_labels": all_labels,
            "_probs": all_probs,
        }

    def find_best_threshold(self, model, dataloader):

        result = self.evaluate(model, dataloader, threshold=0.5)

        labels, probs = result["_labels"], result["_probs"]

        best_t, best_f1 = 0.5, 0.0

        for t in np.arange(0.05, 0.95, 0.01):

            preds = (probs >= t).astype(int)

            f = f1_score(labels, preds, zero_division=0)

            if f > best_f1:

                best_f1, best_t = f, t

        return float(best_t)

    def train_fold(self, fold_idx):

        self.logger.log(f"\n{'=' * 60}")

        self.logger.log(f"Fold {fold_idx}")

        self.logger.log(f"{'=' * 60}")

        fold_data = self.prepare_fold_data(fold_idx)

        dataloaders = self.create_dataloaders(fold_data, self.cfg.training.batch_size)

        model = NoMAGIFConcatModel(
            lnc_kmer2vec_dim=self.lnc_kmer2vec.shape[1],
            lnc_pseknc_dim=self.lnc_pseknc.shape[1],
            drug_maccs_dim=self.drug_maccs.shape[1],
            drug_graph_dim=self.drug_graph.shape[1],
            hidden_dim=self.cfg.model.hidden_dim,
            dropout=self.cfg.model.magif_dropout,
            activation=self.cfg.model.activation,
            use_batch_norm=self.cfg.model.use_batch_norm,
            num_layers=2,
        ).to(self.device)

        if fold_idx == 0:

            print_model_info(model)

            self.logger.log(f"\n模型参数量：{count_parameters(model):,}\n")

        optimizer = optim.Adam(
            model.parameters(),
            lr=self.cfg.training.learning_rate,
            weight_decay=self.cfg.training.weight_decay,
        )

        criterion = nn.BCEWithLogitsLoss()

        early_stopping = ImprovedEarlyStopping(
            patience=self.cfg.training.early_stopping_patience,
            metric=self.cfg.training.early_stopping_metric,
            mode="max",
            verbose=True,
        )

        best_metrics = None

        best_state = None

        for epoch in range(self.cfg.training.epochs):

            train_loss = self.train_epoch(
                model, dataloaders["train"], optimizer, criterion
            )

            val_metrics = self.evaluate(model, dataloaders["val"])

            if epoch % self.cfg.training.log_interval == 0:

                self.logger.log(
                    f"Epoch {epoch:3d} | "
                    f"train_loss: {train_loss:.4f} | "
                    f"val_auc: {val_metrics['auc']:.4f} | "
                    f"val_aupr: {val_metrics['aupr']:.4f} | "
                    f"val_f1: {val_metrics['f1']:.4f} | "
                    f"val_recall: {val_metrics['recall']:.4f} | "
                    f"val_mcc: {val_metrics['mcc']:.4f}"
                )

            metric_val = val_metrics.get(self.cfg.training.early_stopping_metric, 0)

            if best_metrics is None or metric_val > best_metrics.get(
                self.cfg.training.early_stopping_metric, -np.inf
            ):

                best_metrics = val_metrics

                best_state = copy.deepcopy(model.state_dict())

            if early_stopping(val_metrics, epoch):

                break

        if best_state is not None:

            model.load_state_dict(best_state)

            self.logger.log(
                f"  [BestModel] 恢复 Epoch {early_stopping.best_epoch} 的模型"
                f"（val_{self.cfg.training.early_stopping_metric}"
                f"={early_stopping.best_score:.4f}）"
            )

        best_t = self.find_best_threshold(model, dataloaders["val"])

        self.logger.log(f"  [Threshold] 最优阈值 t*={best_t:.2f}（来自验证集 F1 最大化）")

        test_metrics = self.evaluate(model, dataloaders["test"], threshold=best_t)

        self.logger.log(f"\n[Test Results]  (threshold={best_t:.2f})")

        self.logger.log(f"  AUC:    {test_metrics['auc']:.4f}")

        self.logger.log(f"  AUPR:   {test_metrics['aupr']:.4f}")

        self.logger.log(f"  F1:     {test_metrics['f1']:.4f}")

        self.logger.log(f"  Recall: {test_metrics['recall']:.4f}")

        self.logger.log(f"  MCC:    {test_metrics['mcc']:.4f}")

        ckpt_path = os.path.join(self.cfg.output_dir, f"model_fold{fold_idx}.pt")

        torch.save(
            {
                "fold_idx": fold_idx,
                "model_state": model.state_dict(),
                "best_t": best_t,
                "val_auc": early_stopping.best_score,
                "test_metrics": {
                    k: v for k, v in test_metrics.items() if not k.startswith("_")
                },
                "model_cfg": {
                    "lnc_kmer2vec_dim": self.lnc_kmer2vec.shape[1],
                    "lnc_pseknc_dim": self.lnc_pseknc.shape[1],
                    "drug_maccs_dim": self.drug_maccs.shape[1],
                    "drug_graph_dim": self.drug_graph.shape[1],
                    "hidden_dim": self.cfg.model.hidden_dim,
                    "dropout": self.cfg.model.magif_dropout,
                },
            },
            ckpt_path,
        )

        self.logger.log(f"  [Saved] 模型已保存：{ckpt_path}")

        return test_metrics

    def train(self):

        set_seed(self.cfg.training.seed)

        self.load_data()

        all_test_metrics = []

        for fold_idx in range(self.cfg.kfold.n_splits):

            test_metrics = self.train_fold(fold_idx)

            all_test_metrics.append(test_metrics)

        avg_auc = np.mean([m["auc"] for m in all_test_metrics])

        avg_aupr = np.mean([m["aupr"] for m in all_test_metrics])

        avg_f1 = np.mean([m["f1"] for m in all_test_metrics])

        avg_recall = np.mean([m["recall"] for m in all_test_metrics])

        avg_mcc = np.mean([m["mcc"] for m in all_test_metrics])

        std_auc = np.std([m["auc"] for m in all_test_metrics])

        std_aupr = np.std([m["aupr"] for m in all_test_metrics])

        std_f1 = np.std([m["f1"] for m in all_test_metrics])

        std_recall = np.std([m["recall"] for m in all_test_metrics])

        std_mcc = np.std([m["mcc"] for m in all_test_metrics])

        return {
            "auc_mean": float(avg_auc),
            "auc_std": float(std_auc),
            "aupr_mean": float(avg_aupr),
            "aupr_std": float(std_aupr),
            "f1_mean": float(avg_f1),
            "f1_std": float(std_f1),
            "recall_mean": float(avg_recall),
            "recall_std": float(std_recall),
            "mcc_mean": float(avg_mcc),
            "mcc_std": float(std_mcc),
            "fold_metrics": [
                {k: float(v) for k, v in m.items() if not k.startswith("_")}
                for m in all_test_metrics
            ],
            "n_folds": int(self.cfg.kfold.n_splits),
            "model_type": self.model_type,
            "feature_mask": self.feature_mask,
            "seed": int(self.cfg.training.seed),
        }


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


def write_csv(path, rows, fieldnames):

    with open(path, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        writer.writeheader()

        for row in rows:

            writer.writerow(row)


def summarize_runs(run_rows):

    aucs = [r["auc_mean"] for r in run_rows]

    auprs = [r["aupr_mean"] for r in run_rows]

    f1s = [r["f1_mean"] for r in run_rows]

    recalls = [r["recall_mean"] for r in run_rows]

    mccs = [r["mcc_mean"] for r in run_rows]

    return {
        "exp_name": "baseline_no_magif_concat",
        "model_type": "baseline_no_magif_concat",
        "n_seeds": len(run_rows),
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


def main():

    parser = argparse.ArgumentParser(description="运行 baseline 去掉 MAGIF 后的直接拼接消融实验")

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
        "--output_dir",
        type=str,
        default="./results/ablation_no_magif_concat",
        help="输出目录",
    )

    parser.add_argument("--epochs", type=int, default=None, help="可选覆盖训练轮数（调试时可减小）")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    run_rows = []

    for seed in args.seeds:

        cfg = get_default_config()

        apply_best_params(cfg, args.best_params)

        cfg.training.seed = seed

        if args.epochs is not None:

            cfg.training.epochs = args.epochs

        run_dir = os.path.join(args.output_dir, f"seed_{seed}")

        os.makedirs(run_dir, exist_ok=True)

        cfg.output_dir = run_dir

        print("\n" + "=" * 90)

        print(f"[Ablation:no_magif_concat] seed={seed}")

        print("[Ablation:no_magif_concat] model=baseline_no_magif_concat")

        print("=" * 90)

        trainer = NoMAGIFConcatTrainer(
            cfg, device=args.device, verbose=True, feature_mask=None,
        )

        summary = trainer.train()

        summary_path = os.path.join(run_dir, "summary.json")

        with open(summary_path, "w", encoding="utf-8") as f:

            json.dump(summary, f, indent=2, ensure_ascii=False)

        run_rows.append(
            {
                "exp_name": "baseline_no_magif_concat",
                "model_type": "baseline_no_magif_concat",
                "seed": seed,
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

    per_seed_csv = os.path.join(args.output_dir, "ablation_per_seed.csv")

    write_csv(
        per_seed_csv,
        run_rows,
        fieldnames=[
            "exp_name",
            "model_type",
            "seed",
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

    summary_row = summarize_runs(run_rows)

    summary_csv = os.path.join(args.output_dir, "ablation_summary.csv")

    write_csv(
        summary_csv,
        [summary_row],
        fieldnames=[
            "exp_name",
            "model_type",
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

    summary_json = os.path.join(args.output_dir, "ablation_summary.json")

    with open(summary_json, "w", encoding="utf-8") as f:

        json.dump(summary_row, f, indent=2, ensure_ascii=False)

    print("\nno_magif_concat 消融完成")

    print(f"  - 单次结果: {per_seed_csv}")

    print(f"  - 聚合结果: {summary_csv}")

    print(f"  - 聚合JSON: {summary_json}")


if __name__ == "__main__":

    main()
