import os

import random

import numpy as np

import torch

from typing import Dict, List, Tuple

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)


def set_seed(seed: int = 42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> Dict[str, float]:

    metrics = {}

    try:

        metrics["auc"] = roc_auc_score(y_true, y_score)

    except:

        metrics["auc"] = 0.0

    try:

        metrics["aupr"] = average_precision_score(y_true, y_score)

    except:

        metrics["aupr"] = 0.0

    metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)

    metrics["acc"] = accuracy_score(y_true, y_pred)

    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)

    metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)

    return metrics


def print_metrics(metrics: Dict[str, float], prefix: str = ""):

    if prefix:

        print(f"\n{prefix}")

    print(f"  AUC:       {metrics['auc']:.4f}")

    print(f"  AUPR:      {metrics['aupr']:.4f}")

    print(f"  F1:        {metrics['f1']:.4f}")

    print(f"  Accuracy:  {metrics['acc']:.4f}")

    print(f"  Precision: {metrics['precision']:.4f}")

    print(f"  Recall:    {metrics['recall']:.4f}")


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    path: str,
):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str,
    device: str = "cuda",
) -> Tuple[int, Dict[str, float]]:

    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint["epoch"], checkpoint["metrics"]


class EarlyStopping:
    def __init__(
        self,
        patience: int = 15,
        metric: str = "auc",
        mode: str = "max",
        verbose: bool = True,
    ):

        self.patience = patience

        self.metric = metric

        self.mode = mode

        self.verbose = verbose

        self.counter = 0

        self.best_score = None

        self.early_stop = False

        self.best_epoch = 0

        if mode == "max":

            self.is_better = lambda new, best: new > best

            self.best_score = -np.inf

        else:

            self.is_better = lambda new, best: new < best

            self.best_score = np.inf

    def __call__(self, metrics: Dict[str, float], epoch: int) -> bool:

        score = metrics.get(self.metric, None)

        if score is None:

            raise ValueError(f"指标 {self.metric} 不存在")

        if self.is_better(score, self.best_score):

            self.best_score = score

            self.best_epoch = epoch

            self.counter = 0

            if self.verbose:

                print(
                    f"[EarlyStopping] 新的最佳 {self.metric}: {score:.4f} (epoch {epoch})"
                )

        else:

            self.counter += 1

            if self.verbose:

                print(
                    f"[EarlyStopping] {self.metric} 未改善 ({self.counter}/{self.patience})"
                )

            if self.counter >= self.patience:

                self.early_stop = True

                if self.verbose:

                    print(f"[EarlyStopping] 触发早停！最佳 epoch: {self.best_epoch}")

        return self.early_stop


class Logger:
    def __init__(self, log_path: str):

        self.log_path = log_path

        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        with open(log_path, "w", encoding="utf-8") as f:

            f.write("")

    def log(self, message: str, print_console: bool = True):

        if print_console:

            print(message)

        with open(self.log_path, "a", encoding="utf-8") as f:

            f.write(message + "\n")


def normalize_adjacency(
    adj: torch.Tensor, add_self_loop: bool = True, norm_type: str = "sym"
) -> torch.Tensor:

    if add_self_loop:

        adj = adj + torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype)

    if norm_type == "none":

        return adj

    deg = adj.sum(dim=1)

    if norm_type == "sym":

        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-8), -0.5)

        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0

        norm = deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)

    elif norm_type == "rw":

        deg_inv = torch.pow(deg.clamp(min=1e-8), -1.0)

        deg_inv[torch.isinf(deg_inv)] = 0.0

        norm = deg_inv.view(-1, 1) * adj

    else:

        raise ValueError(f"未知的归一化类型：{norm_type}")

    return norm


def get_device(device_str: str = "cuda") -> torch.device:

    if device_str == "cuda" and torch.cuda.is_available():

        return torch.device("cuda")

    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_info(model: torch.nn.Module):

    n_params = count_parameters(model)

    print(f"\n{'='*60}")

    print(f"模型参数量：{n_params:,}")

    print(f"{'='*60}\n")
