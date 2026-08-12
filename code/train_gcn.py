"""Train AMMGL-DLT and related ablation variants."""
"""
python train_gcn.py \
    --model_type full \
    --best_params ./results/tuning/best_params.json \
    --device cuda \
    --output_dir ./results/full_best

    python train_gcn.py \
    --model_type baseline \
    --best_params ./results/tuning/best_params.json \
    --device cuda \
    --output_dir ./results/baseline_best
"""
import os
import sys
import copy
import json
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef, recall_score
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from config import get_default_config
from data.dataset import LncDrugDataset
from data.graph_builder import GraphBuilder
from models.baseline_model import BaselineModel
from models.gcn_model import GCNModel
from models.full_model import FullModel
from models.gat_only_model import GATOnlyModel
from utils import set_seed, Logger, print_model_info, count_parameters


def write_csv(path, rows, fieldnames):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_fold_predictions(output_dir, fold_idx, eval_labels, eval_probs):
    rows = []
    for sample_idx, (label, prob) in enumerate(zip(eval_labels, eval_probs)):
        rows.append({
            'fold': int(fold_idx),
            'sample_idx': int(sample_idx),
            'y_true': float(label),
            'y_score': float(prob),
        })

    save_path = os.path.join(output_dir, f'fold{fold_idx}_test_predictions.csv')
    write_csv(save_path, rows, ['fold', 'sample_idx', 'y_true', 'y_score'])
    return save_path


def merge_prediction_files(output_dir, prediction_files):
    rows = []
    for path in prediction_files:
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows.extend(reader)

    merged_path = os.path.join(output_dir, 'all_test_predictions.csv')
    write_csv(merged_path, rows, ['fold', 'sample_idx', 'y_true', 'y_score'])
    return merged_path


class ImprovedEarlyStopping:
    """
    改进的早停机制，提供详细的日志信息。
    
    记录：
    - current epoch
    - best epoch
    - patience counter
    - actual stop epoch
    """
    
    def __init__(self, 
                 patience: int = 15,
                 metric: str = 'auc',
                 mode: str = 'max',
                 verbose: bool = True):
        """
        Args:
            patience: 容忍轮数
            metric: 监控的指标
            mode: 'max' 或 'min'
            verbose: 是否打印信息
        """
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = None
        self.stop_epoch = None
        
        if mode == 'max':
            self.is_better = lambda new, best: new > best
            self.best_score = -np.inf
        else:
            self.is_better = lambda new, best: new < best
            self.best_score = np.inf
    
    def __call__(self, metrics: dict, epoch: int) -> bool:
        """
        检查是否应该早停。
        
        Args:
            metrics: 当前指标
            epoch: 当前轮数
        
        Returns:
            是否应该早停
        """
        score = metrics.get(self.metric, None)
        if score is None:
            raise ValueError(f"指标 {self.metric} 不存在")
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                print(f"  [EarlyStopping] Epoch {epoch}: {self.metric}={score:.4f} (best)")
        else:
            self.counter += 1
            if self.verbose:
                print(f"  [EarlyStopping] Epoch {epoch}: {self.metric}={score:.4f} "
                      f"(patience {self.counter}/{self.patience})")
            
            if self.counter >= self.patience:
                self.early_stop = True
                self.stop_epoch = epoch
                if self.verbose:
                    print(f"  [EarlyStopping] 触发早停！")
                    print(f"    - Current epoch: {epoch}")
                    print(f"    - Best epoch: {self.best_epoch}")
                    print(f"    - Patience counter: {self.counter}/{self.patience}")
                    print(f"    - Stop epoch: {self.stop_epoch}")
        
        return self.early_stop


class GCNTrainer:
    """
    GCN 模型训练器。
    
    支持：
    1. Baseline 模型（MAGIF + Decoder）
    2. GCN 模型（MAGIF + GCN + Decoder）
    3. Full 模型（MAGIF + GCN + GAT + Decoder）
    4. GAT-only 模型（MAGIF + GAT + Decoder）
    """
    
    def __init__(self, cfg, model_type='gcn', device='cuda', verbose=True, feature_mask=None):
        """
        Args:
            cfg: 配置对象
            model_type: 'baseline' 或 'gcn'
            device: 计算设备
            verbose: 是否打印信息
        """
        self.cfg = cfg
        self.model_type = model_type
        self.device = device
        self.verbose = verbose
        
        assert model_type in ['baseline', 'gcn', 'full', 'gat_only'], "model_type 必须为 'baseline'、'gcn'、'gat_only' 或 'full'"

        default_mask = {
            'lnc_kmer2vec': True,
            'lnc_pseknc': True,
            'drug_maccs': True,
            'drug_graph': True,
        }
        self.feature_mask = default_mask if feature_mask is None else {**default_mask, **feature_mask}
        
        # 创建日志
        log_path = os.path.join(cfg.output_dir, f'train_{model_type}.log')
        self.logger = Logger(log_path)
        
        if verbose:
            self.logger.log(f"[INFO] 模型类型：{model_type}")
            self.logger.log(f"[INFO] 设备：{device}")
            self.logger.log(f"[INFO] 输出目录：{cfg.output_dir}")
    
    def load_data(self):
        """加载数据"""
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

        if not self.feature_mask['lnc_kmer2vec']:
            self.lnc_kmer2vec = np.zeros_like(self.lnc_kmer2vec)
        if not self.feature_mask['lnc_pseknc']:
            self.lnc_pseknc = np.zeros_like(self.lnc_pseknc)
        if not self.feature_mask['drug_maccs']:
            self.drug_maccs = np.zeros_like(self.drug_maccs)
        if not self.feature_mask['drug_graph']:
            self.drug_graph = np.zeros_like(self.drug_graph)
        
        if self.verbose:
            self.logger.log(f"[INFO] 数据加载完成")
            self.logger.log(f"  lncRNA: {len(self.lnc_ids)}")
            self.logger.log(f"  drug: {len(self.drug_ids)}")
            self.logger.log(f"  已知关联: {int(self.assoc.sum())}")
    
    def prepare_fold_data(self, fold_idx):
        """准备某一折的数据"""
        if self.verbose:
            self.logger.log(f"\n[INFO] 准备 Fold {fold_idx} 数据...")
        
        # 构建图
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
        
        train_edges = fold_graphs['train_edges']
        val_edges = fold_graphs['val_edges']
        test_edges = fold_graphs['test_edges']
        neg_edges = fold_graphs['neg_edges']
        
        # 同质图（用于 GCN）
        lnc_graph = fold_graphs['lnc_graph']
        drug_graph = fold_graphs['drug_graph']
        
        # ---- 把负样本按正样本数量比例分配到 train / val / test ----
        neg_lnc_idx, neg_drug_idx = neg_edges
        n_neg = len(neg_lnc_idx)

        # 打乱负样本
        rng = np.random.default_rng(self.cfg.training.seed)
        neg_perm = rng.permutation(n_neg)
        neg_lnc_idx  = neg_lnc_idx[neg_perm]
        neg_drug_idx = neg_drug_idx[neg_perm]

        # 各集合正样本数
        n_train_pos = len(train_edges[0])
        n_val_pos   = len(val_edges[0])
        n_test_pos  = len(test_edges[0])
        n_pos_total = n_train_pos + n_val_pos + n_test_pos

        # 按正样本比例分配负样本
        n_train_neg = int(n_neg * n_train_pos / n_pos_total)
        n_val_neg   = int(n_neg * n_val_pos   / n_pos_total)
        # 剩余全给 test，保证负样本不浪费
        n_test_neg  = n_neg - n_train_neg - n_val_neg

        train_neg_lnc  = neg_lnc_idx[:n_train_neg]
        train_neg_drug = neg_drug_idx[:n_train_neg]

        val_neg_lnc    = neg_lnc_idx[n_train_neg:n_train_neg + n_val_neg]
        val_neg_drug   = neg_drug_idx[n_train_neg:n_train_neg + n_val_neg]

        test_neg_lnc   = neg_lnc_idx[n_train_neg + n_val_neg:]
        test_neg_drug  = neg_drug_idx[n_train_neg + n_val_neg:]

        # ---- 拼接正负样本 ----
        # 训练集
        train_lnc_idx  = np.concatenate([train_edges[0], train_neg_lnc])
        train_drug_idx = np.concatenate([train_edges[1], train_neg_drug])
        train_labels   = np.concatenate([
            np.ones(n_train_pos,  dtype=np.float32),
            np.zeros(n_train_neg, dtype=np.float32),
        ])
        perm = np.random.permutation(len(train_labels))
        train_lnc_idx  = train_lnc_idx[perm]
        train_drug_idx = train_drug_idx[perm]
        train_labels   = train_labels[perm]

        # 验证集
        val_lnc_idx  = np.concatenate([val_edges[0], val_neg_lnc])
        val_drug_idx = np.concatenate([val_edges[1], val_neg_drug])
        val_labels   = np.concatenate([
            np.ones(n_val_pos,  dtype=np.float32),
            np.zeros(n_val_neg, dtype=np.float32),
        ])

        # 测试集
        test_lnc_idx  = np.concatenate([test_edges[0], test_neg_lnc])
        test_drug_idx = np.concatenate([test_edges[1], test_neg_drug])
        test_labels   = np.concatenate([
            np.ones(n_test_pos,  dtype=np.float32),
            np.zeros(n_test_neg, dtype=np.float32),
        ])
        
        if self.verbose:
            self.logger.log(f"  训练样本: {len(train_labels)} (正: {int((train_labels == 1).sum())}, 负: {int((train_labels == 0).sum())})")
            self.logger.log(f"  验证样本: {len(val_labels)} (正: {int((val_labels == 1).sum())}, 负: {int((val_labels == 0).sum())})")
            self.logger.log(f"  测试样本: {len(test_labels)} (正: {int((test_labels == 1).sum())}, 负: {int((test_labels == 0).sum())})")
        
        # 训练边二部图 edge_index，供异质图 GAT 使用（只含训练正边，无泄漏）
        train_edge_index = np.stack(
            [fold_graphs['train_edges'][0], fold_graphs['train_edges'][1]], axis=0
        )  # (2, E_train)

        return {
            'train': (train_lnc_idx, train_drug_idx, train_labels),
            'val': (val_lnc_idx, val_drug_idx, val_labels),
            'test': (test_lnc_idx, test_drug_idx, test_labels),
            'lnc_graph': lnc_graph,
            'drug_graph': drug_graph,
            'train_edge_index': train_edge_index,  # (2, E_train) 训练正边，用于 HeteroGAT
        }
    
    def create_dataloaders(self, fold_data, batch_size):
        """创建数据加载器。
        
        - baseline 模式：dataset 包含切片后的特征（旧接口）
        - gcn 模式：dataset 只包含边索引，全量特征在 train_epoch/evaluate 中直接使用
        """
        dataloaders = {}
        
        for split in ['train', 'val', 'test']:
            lnc_idx, drug_idx, labels = fold_data[split]
            
            lnc_idx_tensor  = torch.from_numpy(lnc_idx).long()
            drug_idx_tensor = torch.from_numpy(drug_idx).long()
            labels_tensor   = torch.from_numpy(labels).float()
            
            if self.model_type == 'baseline':
                # baseline 直接切片特征放入 dataset
                lnc_kmer   = torch.from_numpy(self.lnc_kmer2vec[lnc_idx]).float()
                lnc_pseknc = torch.from_numpy(self.lnc_pseknc[lnc_idx]).float()
                drug_maccs = torch.from_numpy(self.drug_maccs[drug_idx]).float()
                drug_graph = torch.from_numpy(self.drug_graph[drug_idx]).float()
                dataset = TensorDataset(lnc_kmer, lnc_pseknc, drug_maccs, drug_graph, labels_tensor)
            else:
                # gcn / gat_only / full 模式只存边索引，全量特征在 forward 中使用
                dataset = TensorDataset(lnc_idx_tensor, drug_idx_tensor, labels_tensor)
            
            shuffle = (split == 'train')
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=0,
            )
            
            dataloaders[split] = dataloader
        
        return dataloaders
    
    def _gcn_forward(self, model, lnc_idx, drug_idx,
                      lnc_adj, drug_adj):
        """
        图模型前向传播：使用全量特征 + 边索引。
        全量特征 tensor 在 train_fold 中预先转到 device 并缓存。
        """
        if self.model_type == 'full':
            return model(
                self._lnc_kmer2vec_all,
                self._lnc_pseknc_all,
                self._drug_maccs_all,
                self._drug_graph_all,
                lnc_adj,
                drug_adj,
                self._train_edge_index,
                lnc_idx,
                drug_idx,
            )
        if self.model_type == 'gat_only':
            return model(
                self._lnc_kmer2vec_all,
                self._lnc_pseknc_all,
                self._drug_maccs_all,
                self._drug_graph_all,
                self._train_edge_index,
                lnc_idx,
                drug_idx,
            )

        return model(
            self._lnc_kmer2vec_all,
            self._lnc_pseknc_all,
            self._drug_maccs_all,
            self._drug_graph_all,
            lnc_adj,
            drug_adj,
            lnc_idx,
            drug_idx,
        )

    def train_epoch(self, model, dataloader, optimizer, criterion,
                    lnc_adj=None, drug_adj=None):
        """训练一个 epoch"""
        model.train()
        total_loss = 0.0
        n_samples = 0

        for batch in dataloader:
            if self.model_type == 'baseline':
                lnc_kmer, lnc_pseknc, drug_maccs, drug_graph, labels = batch
                lnc_kmer    = lnc_kmer.to(self.device)
                lnc_pseknc  = lnc_pseknc.to(self.device)
                drug_maccs  = drug_maccs.to(self.device)
                drug_graph  = drug_graph.to(self.device)
                labels      = labels.to(self.device)
                logits = model(lnc_kmer, lnc_pseknc, drug_maccs, drug_graph)
            else:  # gcn
                lnc_idx, drug_idx, labels = batch
                lnc_idx  = lnc_idx.to(self.device)
                drug_idx = drug_idx.to(self.device)
                labels   = labels.to(self.device)
                logits   = self._gcn_forward(model, lnc_idx, drug_idx,
                                             lnc_adj, drug_adj)

            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            n_samples  += len(labels)

        return total_loss / n_samples

    def evaluate(self, model, dataloader, lnc_adj=None, drug_adj=None, threshold=0.5):
        """评估模型，threshold 用于 F1/Recall/MCC 计算（默认 0.5）"""
        model.eval()
        all_labels = []
        all_probs  = []

        with torch.no_grad():
            for batch in dataloader:
                if self.model_type == 'baseline':
                    lnc_kmer, lnc_pseknc, drug_maccs, drug_graph, labels = batch
                    lnc_kmer   = lnc_kmer.to(self.device)
                    lnc_pseknc = lnc_pseknc.to(self.device)
                    drug_maccs = drug_maccs.to(self.device)
                    drug_graph = drug_graph.to(self.device)
                    logits = model(lnc_kmer, lnc_pseknc, drug_maccs, drug_graph)
                else:  # gcn
                    lnc_idx, drug_idx, labels = batch
                    lnc_idx  = lnc_idx.to(self.device)
                    drug_idx = drug_idx.to(self.device)
                    logits   = self._gcn_forward(model, lnc_idx, drug_idx,
                                                 lnc_adj, drug_adj)

                probs = torch.sigmoid(logits)
                all_labels.append(labels.cpu().numpy())
                all_probs.append(probs.cpu().numpy())

        all_labels = np.concatenate(all_labels)
        all_probs  = np.concatenate(all_probs)

        auc  = roc_auc_score(all_labels, all_probs)
        aupr = average_precision_score(all_labels, all_probs)
        preds  = (all_probs >= threshold).astype(int)
        f1     = f1_score(all_labels, preds, zero_division=0)
        recall = recall_score(all_labels, preds, zero_division=0)
        mcc    = matthews_corrcoef(all_labels, preds)

        return {'auc': auc, 'aupr': aupr, 'f1': f1, 'recall': recall, 'mcc': mcc,
                '_labels': all_labels, '_probs': all_probs}

    def find_best_threshold(self, model, dataloader, lnc_adj=None, drug_adj=None):
        """在验证集上搜索使 F1 最大的阈值（步长 0.01）"""
        result = self.evaluate(model, dataloader, lnc_adj, drug_adj, threshold=0.5)
        labels, probs = result['_labels'], result['_probs']

        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.05, 0.95, 0.01):
            preds = (probs >= t).astype(int)
            f = f1_score(labels, preds, zero_division=0)
            if f > best_f1:
                best_f1, best_t = f, t
        return float(best_t)
    
    def train_fold(self, fold_idx):
        """训练某一折"""
        self.logger.log(f"\n{'='*60}")
        self.logger.log(f"Fold {fold_idx}")
        self.logger.log(f"{'='*60}")
        
        # 准备数据
        fold_data = self.prepare_fold_data(fold_idx)
        dataloaders = self.create_dataloaders(fold_data, self.cfg.training.batch_size)
        
        # 转换邻接矩阵为 torch tensor，并移到 device
        lnc_adj  = torch.from_numpy(fold_data['lnc_graph']).float().to(self.device)
        drug_adj = torch.from_numpy(fold_data['drug_graph']).float().to(self.device)

        # GCN / full / gat_only 模式：预先将全量特征转到 device 并缓存，供 _gcn_forward 使用
        if self.model_type in ('gcn', 'full', 'gat_only'):
            self._lnc_kmer2vec_all = torch.from_numpy(self.lnc_kmer2vec).float().to(self.device)
            self._lnc_pseknc_all   = torch.from_numpy(self.lnc_pseknc).float().to(self.device)
            self._drug_maccs_all   = torch.from_numpy(self.drug_maccs).float().to(self.device)
            self._drug_graph_all   = torch.from_numpy(self.drug_graph).float().to(self.device)

        # full / gat_only 模式：缓存训练边二部图 edge_index（只含训练正边，无信息泄漏）
        if self.model_type in ('full', 'gat_only'):
            self._train_edge_index = torch.from_numpy(
                fold_data['train_edge_index']
            ).long().to(self.device)  # (2, E_train)

        # 创建模型
        if self.model_type == 'baseline':
            model = BaselineModel(
                lnc_kmer2vec_dim=self.lnc_kmer2vec.shape[1],
                lnc_pseknc_dim=self.lnc_pseknc.shape[1],
                drug_maccs_dim=self.drug_maccs.shape[1],
                drug_graph_dim=self.drug_graph.shape[1],
                hidden_dim=self.cfg.model.hidden_dim,
                feat_dim=self.cfg.model.magif_out_dim,
                dropout=self.cfg.model.magif_dropout,
                activation=self.cfg.model.activation,
                use_batch_norm=self.cfg.model.use_batch_norm,
                decoder_num_layers=2,
            ).to(self.device)
        elif self.model_type == 'gcn':
            model = GCNModel(
                lnc_kmer2vec_dim=self.lnc_kmer2vec.shape[1],
                lnc_pseknc_dim=self.lnc_pseknc.shape[1],
                drug_maccs_dim=self.drug_maccs.shape[1],
                drug_graph_dim=self.drug_graph.shape[1],
                hidden_dim=self.cfg.model.hidden_dim,
                feat_dim=self.cfg.model.magif_out_dim,
                gcn_num_layers=self.cfg.model.gcn_num_layers,
                dropout=self.cfg.model.gcn_dropout,
                activation=self.cfg.model.activation,
                use_batch_norm=True,  # GCN 中 BN 已替换为 LayerNorm，可安全启用
                use_residual=False,
                decoder_num_layers=2,
            ).to(self.device)
        elif self.model_type == 'gat_only':
            model = GATOnlyModel(
                lnc_kmer2vec_dim=self.lnc_kmer2vec.shape[1],
                lnc_pseknc_dim=self.lnc_pseknc.shape[1],
                drug_maccs_dim=self.drug_maccs.shape[1],
                drug_graph_dim=self.drug_graph.shape[1],
                hidden_dim=self.cfg.model.hidden_dim,
                feat_dim=self.cfg.model.magif_out_dim,
                gat_num_heads=self.cfg.model.gat_num_heads,
                dropout=self.cfg.model.gcn_dropout,
                gat_dropout=self.cfg.model.gat_dropout,
                activation=self.cfg.model.activation,
                decoder_num_layers=2,
            ).to(self.device)
        else:  # full
            model = FullModel(
                lnc_kmer2vec_dim=self.lnc_kmer2vec.shape[1],
                lnc_pseknc_dim=self.lnc_pseknc.shape[1],
                drug_maccs_dim=self.drug_maccs.shape[1],
                drug_graph_dim=self.drug_graph.shape[1],
                hidden_dim=self.cfg.model.hidden_dim,
                feat_dim=self.cfg.model.magif_out_dim,
                gcn_num_layers=self.cfg.model.gcn_num_layers,
                gat_num_heads=self.cfg.model.gat_num_heads,
                dropout=self.cfg.model.gcn_dropout,
                gat_dropout=self.cfg.model.gat_dropout,
                activation=self.cfg.model.activation,
                use_residual=False,
                decoder_num_layers=2,
            ).to(self.device)
        
        if fold_idx == 0:
            print_model_info(model)
            self.logger.log(f"\n模型参数量：{count_parameters(model):,}\n")
        
        # 优化器
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.cfg.training.learning_rate,
            weight_decay=self.cfg.training.weight_decay,
        )
        
        # 损失函数
        criterion = nn.BCEWithLogitsLoss()
        
        # 早停
        early_stopping = ImprovedEarlyStopping(
            patience=self.cfg.training.early_stopping_patience,
            metric=self.cfg.training.early_stopping_metric,
            mode='max',
            verbose=True,
        )
        
        # 训练循环
        best_metrics = None
        best_state   = None   # 保存验证集最优模型权重
        
        for epoch in range(self.cfg.training.epochs):
            # 训练
            train_loss = self.train_epoch(
                model, dataloaders['train'], optimizer, criterion,
                lnc_adj, drug_adj
            )
            
            # 验证
            val_metrics = self.evaluate(model, dataloaders['val'], lnc_adj, drug_adj)
            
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
            
            # 如果是新的最优，保存模型权重
            metric_val = val_metrics.get(self.cfg.training.early_stopping_metric, 0)
            if best_metrics is None or metric_val > best_metrics.get(
                    self.cfg.training.early_stopping_metric, -np.inf):
                best_metrics = val_metrics
                best_state   = copy.deepcopy(model.state_dict())
            
            # 早停检查
            if early_stopping(val_metrics, epoch):
                break
        
        # 恢复验证集最优模型
        if best_state is not None:
            model.load_state_dict(best_state)
            self.logger.log(
                f"  [BestModel] 恢复 Epoch {early_stopping.best_epoch} 的模型"
                f"（val_{self.cfg.training.early_stopping_metric}"
                f"={early_stopping.best_score:.4f}）"
            )

        # 在验证集上搜索最优 F1 阈值（无信息泄漏）
        best_t = self.find_best_threshold(model, dataloaders['val'], lnc_adj, drug_adj)
        self.logger.log(f"  [Threshold] 最优阈值 t*={best_t:.2f}（来自验证集 F1 最大化）")

        # 用最优阈值评估测试集
        test_metrics = self.evaluate(model, dataloaders['test'], lnc_adj, drug_adj,
                                     threshold=best_t)
        pred_path = save_fold_predictions(self.cfg.output_dir, fold_idx, test_metrics['_labels'], test_metrics['_probs'])
        self.logger.log(f"  [Saved] 测试预测已保存：{pred_path}")

        self.logger.log(f"\n[Test Results]  (threshold={best_t:.2f})")
        self.logger.log(f"  AUC:    {test_metrics['auc']:.4f}")
        self.logger.log(f"  AUPR:   {test_metrics['aupr']:.4f}")
        self.logger.log(f"  F1:     {test_metrics['f1']:.4f}")
        self.logger.log(f"  Recall: {test_metrics['recall']:.4f}")
        self.logger.log(f"  MCC:    {test_metrics['mcc']:.4f}")

        # 保存模型权重到磁盘（供案例研究预测脚本使用）
        ckpt_path = os.path.join(self.cfg.output_dir, f'model_fold{fold_idx}.pt')
        torch.save({
            'fold_idx':    fold_idx,
            'model_state': model.state_dict(),
            'best_t':      best_t,
            'val_auc':     early_stopping.best_score,
            'test_metrics': {k: v for k, v in test_metrics.items()
                             if not k.startswith('_')},
            'model_cfg': {
                'lnc_kmer2vec_dim': self.lnc_kmer2vec.shape[1],
                'lnc_pseknc_dim':   self.lnc_pseknc.shape[1],
                'drug_maccs_dim':   self.drug_maccs.shape[1],
                'drug_graph_dim':   self.drug_graph.shape[1],
                'hidden_dim':       self.cfg.model.hidden_dim,
                'feat_dim':         self.cfg.model.magif_out_dim,
                'gcn_num_layers':   self.cfg.model.gcn_num_layers,
                'gat_num_heads':    self.cfg.model.gat_num_heads,
                'dropout':          self.cfg.model.gcn_dropout,
                'gat_dropout':      self.cfg.model.gat_dropout,
            },
        }, ckpt_path)
        self.logger.log(f"  [Saved] 模型已保存：{ckpt_path}")

        return test_metrics
    
    def train(self):
        """训练所有折"""
        set_seed(self.cfg.training.seed)
        
        self.load_data()
        
        all_test_metrics = []
        prediction_files = []
        
        for fold_idx in range(self.cfg.kfold.n_splits):
            test_metrics = self.train_fold(fold_idx)
            all_test_metrics.append(test_metrics)
            prediction_files.append(os.path.join(self.cfg.output_dir, f'fold{fold_idx}_test_predictions.csv'))
        
        merged_pred_path = merge_prediction_files(self.cfg.output_dir, prediction_files)
        self.logger.log(f'[INFO] 汇总测试预测已保存：{merged_pred_path}')
        
        # 汇总结果
        self.logger.log(f"\n{'='*60}")
        self.logger.log(f"5-Fold 平均结果")
        self.logger.log(f"{'='*60}")
        
        avg_auc  = np.mean([m['auc']    for m in all_test_metrics])
        avg_aupr = np.mean([m['aupr']   for m in all_test_metrics])
        avg_f1   = np.mean([m['f1']     for m in all_test_metrics])
        avg_recall = np.mean([m['recall'] for m in all_test_metrics])
        avg_mcc  = np.mean([m['mcc']    for m in all_test_metrics])
        
        std_auc  = np.std([m['auc']    for m in all_test_metrics])
        std_aupr = np.std([m['aupr']   for m in all_test_metrics])
        std_f1   = np.std([m['f1']     for m in all_test_metrics])
        std_recall = np.std([m['recall'] for m in all_test_metrics])
        std_mcc  = np.std([m['mcc']    for m in all_test_metrics])
        
        summary = {
            'auc_mean': float(avg_auc),
            'auc_std': float(std_auc),
            'aupr_mean': float(avg_aupr),
            'aupr_std': float(std_aupr),
            'f1_mean': float(avg_f1),
            'f1_std': float(std_f1),
            'recall_mean': float(avg_recall),
            'recall_std': float(std_recall),
            'mcc_mean': float(avg_mcc),
            'mcc_std': float(std_mcc),
            'fold_metrics': [
                {k: float(v) for k, v in m.items() if not k.startswith('_')}
                for m in all_test_metrics
            ],
            'n_folds': int(self.cfg.kfold.n_splits),
            'model_type': self.model_type,
            'feature_mask': self.feature_mask,
            'seed': int(self.cfg.training.seed),
            'prediction_file': os.path.basename(merged_pred_path),
        }
        return summary


def main():
    parser = argparse.ArgumentParser(description='GCN 模型训练')
    parser.add_argument('--model_type', type=str, default='gcn',
                        choices=['baseline', 'gcn', 'gat_only', 'full'],
                        help='模型类型：baseline / gcn / gat_only / full')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--best_params', type=str, default=None,
                        help='tune.py 输出的最优参数 JSON 路径（如 ./results/tuning/best_params.json）')
    parser.add_argument('--device', type=str, default='cuda', help='计算设备')
    parser.add_argument('--output_dir', type=str, default='./results', help='输出目录')
    parser.add_argument('--seed', type=int, default=None, help='随机种子（不传则使用 config 中的值）')
    parser.add_argument('--disable_lnc_kmer2vec', action='store_true', help='关闭 lncRNA kmer2vec 特征')
    parser.add_argument('--disable_lnc_pseknc', action='store_true', help='关闭 lncRNA pseknc 特征')
    parser.add_argument('--disable_drug_maccs', action='store_true', help='关闭 drug maccs 特征')
    parser.add_argument('--disable_drug_graph', action='store_true', help='关闭 drug graph 特征')

    args = parser.parse_args()

    # 加载配置
    if args.config:
        from config import Config
        cfg = Config.load(args.config)
    else:
        cfg = get_default_config()

    # 覆盖参数
    cfg.output_dir = args.output_dir
    if args.seed is not None:
        cfg.training.seed = args.seed

    # 加载调优最优参数（覆盖 cfg 中对应字段）
    if args.best_params:
        with open(args.best_params, 'r', encoding='utf-8') as f:
            best = json.load(f)
        p = best['params']
        cfg.training.learning_rate  = p['lr']
        cfg.model.hidden_dim        = p['hidden_dim']
        cfg.model.magif_out_dim     = p['hidden_dim']
        cfg.model.gcn_num_layers    = p['gcn_num_layers']
        cfg.model.gat_num_heads     = p['gat_num_heads']
        cfg.model.gcn_dropout       = p['dropout']
        cfg.model.gat_dropout       = p['gat_dropout']
        cfg.training.weight_decay   = p['weight_decay']
        cfg.training.batch_size     = int(p['batch_size'])
        cfg.graph.gip_gamma         = p.get('gip_gamma', cfg.graph.gip_gamma)
        cfg.graph.neg_sample_ratio  = p['neg_sample_ratio']
        best_obj = best.get('objective', best.get('value', None))
        if best_obj is not None:
            print(f'[INFO] 已加载最优参数：{args.best_params}  (objective={best_obj:.4f})')
        else:
            print(f'[INFO] 已加载最优参数：{args.best_params}')

    feature_mask = {
        'lnc_kmer2vec': not args.disable_lnc_kmer2vec,
        'lnc_pseknc': not args.disable_lnc_pseknc,
        'drug_maccs': not args.disable_drug_maccs,
        'drug_graph': not args.disable_drug_graph,
    }

    # 创建输出目录
    os.makedirs(cfg.output_dir, exist_ok=True)

    # 训练
    trainer = GCNTrainer(
        cfg,
        model_type=args.model_type,
        device=args.device,
        verbose=True,
        feature_mask=feature_mask,
    )
    summary = trainer.train()

    summary_path = os.path.join(cfg.output_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'[INFO] 已保存汇总结果：{summary_path}')


if __name__ == '__main__':
    main()

