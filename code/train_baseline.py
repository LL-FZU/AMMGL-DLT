import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef, recall_score
import argparse
from pathlib import Path

# 添加代码目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from config import get_default_config
from data.dataset import LncDrugDataset
from data.graph_builder import GraphBuilder, NegativeSampler
from models.baseline_model import BaselineModel
from utils import set_seed, EarlyStopping, Logger, print_model_info


class BaselineTrainer:
    """
    Baseline 模型训练器。
    
    职责：
    1. 数据加载与准备
    2. 模型训练与验证
    3. 评估指标计算
    4. 模型保存与加载
    """
    
    def __init__(self, cfg, device='cuda', verbose=True):
        """
        Args:
            cfg: 配置对象
            device: 计算设备
            verbose: 是否打印信息
        """
        self.cfg = cfg
        self.device = device
        self.verbose = verbose
        
        # 创建日志
        log_path = os.path.join(cfg.output_dir, 'train.log')
        self.logger = Logger(log_path)
        
        if verbose:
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
        
        if self.verbose:
            self.logger.log(f"[INFO] 数据加载完成")
            self.logger.log(f"  lncRNA: {len(self.lnc_ids)}")
            self.logger.log(f"  drug: {len(self.drug_ids)}")
            self.logger.log(f"  已知关联: {int(self.assoc.sum())}")
    
    def prepare_fold_data(self, fold_idx):
        """准备某一折的数据"""
        if self.verbose:
            self.logger.log(f"\n[INFO] 准备 Fold {fold_idx} 数据...")
        
        # 构建图（用于获取边划分）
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
        
        n_lnc, n_drug = self.assoc.shape
        
        # ========== 准备训练数据 ==========
        train_lnc_idx, train_drug_idx = train_edges
        train_labels = np.ones(len(train_lnc_idx), dtype=np.float32)
        
        # 为训练集采样负样本（与训练正样本数量相同，不是所有正样本）
        train_neg_sampler = NegativeSampler(neg_sample_ratio=1.0, verbose=False)
        train_neg_lnc, train_neg_drug = train_neg_sampler.sample_negative_edges(
            (train_lnc_idx, train_drug_idx),  # 只排除训练正边
            n_lnc, n_drug,
            random_state=self.cfg.training.seed + fold_idx
        )
        neg_lnc_idx, neg_drug_idx = train_neg_lnc, train_neg_drug
        neg_labels = np.zeros(len(neg_lnc_idx), dtype=np.float32)
        
        train_lnc_idx = np.concatenate([train_lnc_idx, neg_lnc_idx])
        train_drug_idx = np.concatenate([train_drug_idx, neg_drug_idx])
        train_labels = np.concatenate([train_labels, neg_labels])
        
        # 打乱
        perm = np.random.permutation(len(train_labels))
        train_lnc_idx = train_lnc_idx[perm]
        train_drug_idx = train_drug_idx[perm]
        train_labels = train_labels[perm]
        
        # ========== 准备验证数据（需要包含负样本用于评估）==========
        val_lnc_idx, val_drug_idx = val_edges
        val_labels = np.ones(len(val_lnc_idx), dtype=np.float32)
        
        # 为验证集采样负样本（与验证正样本数量相同）
        # 关键：只排除验证正边，不排除训练和测试的正边
        val_neg_sampler = NegativeSampler(neg_sample_ratio=1.0, verbose=False)
        val_neg_lnc, val_neg_drug = val_neg_sampler.sample_negative_edges(
            (val_lnc_idx, val_drug_idx),  # 只排除验证正边
            n_lnc, n_drug,
            random_state=self.cfg.training.seed + fold_idx + 1000
        )
        val_neg_labels = np.zeros(len(val_neg_lnc), dtype=np.float32)
        
        val_lnc_idx = np.concatenate([val_lnc_idx, val_neg_lnc])
        val_drug_idx = np.concatenate([val_drug_idx, val_neg_drug])
        val_labels = np.concatenate([val_labels, val_neg_labels])
        
        # 打乱
        perm = np.random.permutation(len(val_labels))
        val_lnc_idx = val_lnc_idx[perm]
        val_drug_idx = val_drug_idx[perm]
        val_labels = val_labels[perm]
        
        # ========== 准备测试数据（需要包含负样本用于评估）==========
        test_lnc_idx, test_drug_idx = test_edges
        test_labels = np.ones(len(test_lnc_idx), dtype=np.float32)
        
        # 为测试集采样负样本（与测试正样本数量相同）
        # 关键：只排除测试正边，不排除训练和验证的正边
        test_neg_sampler = NegativeSampler(neg_sample_ratio=1.0, verbose=False)
        test_neg_lnc, test_neg_drug = test_neg_sampler.sample_negative_edges(
            (test_lnc_idx, test_drug_idx),  # 只排除测试正边
            n_lnc, n_drug,
            random_state=self.cfg.training.seed + fold_idx + 2000
        )
        test_neg_labels = np.zeros(len(test_neg_lnc), dtype=np.float32)
        
        test_lnc_idx = np.concatenate([test_lnc_idx, test_neg_lnc])
        test_drug_idx = np.concatenate([test_drug_idx, test_neg_drug])
        test_labels = np.concatenate([test_labels, test_neg_labels])
        
        # 打乱
        perm = np.random.permutation(len(test_labels))
        test_lnc_idx = test_lnc_idx[perm]
        test_drug_idx = test_drug_idx[perm]
        test_labels = test_labels[perm]
        
        if self.verbose:
            self.logger.log(f"  训练样本: {len(train_labels)} (正: {(train_labels == 1).sum()}, 负: {(train_labels == 0).sum()})")
            self.logger.log(f"  验证样本: {len(val_labels)} (正: {(val_labels == 1).sum()}, 负: {(val_labels == 0).sum()})")
            self.logger.log(f"  测试样本: {len(test_labels)} (正: {(test_labels == 1).sum()}, 负: {(test_labels == 0).sum()})")
        
        return {
            'train': (train_lnc_idx, train_drug_idx, train_labels),
            'val': (val_lnc_idx, val_drug_idx, val_labels),
            'test': (test_lnc_idx, test_drug_idx, test_labels),
        }
    
    def create_dataloaders(self, fold_data, batch_size):
        """创建数据加载器"""
        dataloaders = {}
        
        for split in ['train', 'val', 'test']:
            lnc_idx, drug_idx, labels = fold_data[split]
            
            # 获取特征
            lnc_kmer = torch.from_numpy(self.lnc_kmer2vec[lnc_idx]).float()
            lnc_pseknc = torch.from_numpy(self.lnc_pseknc[lnc_idx]).float()
            drug_maccs = torch.from_numpy(self.drug_maccs[drug_idx]).float()
            drug_graph = torch.from_numpy(self.drug_graph[drug_idx]).float()
            labels_tensor = torch.from_numpy(labels).float()
            
            dataset = TensorDataset(lnc_kmer, lnc_pseknc, drug_maccs, drug_graph, labels_tensor)
            
            shuffle = (split == 'train')
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=0,
            )
            
            dataloaders[split] = dataloader
        
        return dataloaders
    
    def train_epoch(self, model, dataloader, optimizer, criterion):
        """训练一个 epoch"""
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
            
            # 前向传播
            logits = model(lnc_kmer, lnc_pseknc, drug_maccs, drug_graph)
            
            # 计算损失
            loss = criterion(logits, labels)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * len(labels)
            n_samples += len(labels)
        
        avg_loss = total_loss / n_samples
        return avg_loss
    
    def evaluate(self, model, dataloader):
        """评估模型"""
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
                
                # 前向传播
                logits = model(lnc_kmer, lnc_pseknc, drug_maccs, drug_graph)
                probs = torch.sigmoid(logits)
                
                all_labels.append(labels.cpu().numpy())
                all_probs.append(probs.cpu().numpy())
        
        all_labels = np.concatenate(all_labels)
        all_probs = np.concatenate(all_probs)
        
        # 计算指标（添加异常处理）
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except Exception as e:
            auc = 0.0
            self.logger.log(f"  [WARNING] AUC 计算失败：{e}")
        
        try:
            aupr = average_precision_score(all_labels, all_probs)
        except Exception as e:
            aupr = 0.0
            self.logger.log(f"  [WARNING] AUPR 计算失败：{e}")
        
        # 使用 0.5 作为阈值计算 F1、Recall 和 MCC
        preds = (all_probs >= 0.5).astype(int)
        f1 = f1_score(all_labels, preds, zero_division=0)
        recall = recall_score(all_labels, preds, zero_division=0)
        mcc = matthews_corrcoef(all_labels, preds)
        
        metrics = {
            'auc': auc,
            'aupr': aupr,
            'f1': f1,
            'recall': recall,
            'mcc': mcc,
        }
        
        return metrics
    
    def train_fold(self, fold_idx):
        """训练某一折"""
        self.logger.log(f"\n{'='*60}")
        self.logger.log(f"Fold {fold_idx}")
        self.logger.log(f"{'='*60}")
        
        # 准备数据
        fold_data = self.prepare_fold_data(fold_idx)
        dataloaders = self.create_dataloaders(fold_data, self.cfg.training.batch_size)
        
        # 创建模型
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
        
        if fold_idx == 0:
            print_model_info(model)
            self.logger.log(f"\n模型参数量：{sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")
        
        # 优化器
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.cfg.training.learning_rate,
            weight_decay=self.cfg.training.weight_decay,
        )
        
        # 损失函数
        criterion = nn.BCEWithLogitsLoss()
        
        # 早停
        early_stopping = EarlyStopping(
            patience=self.cfg.training.early_stopping_patience,
            metric='f1',  # 改用 F1 作为早停指标，更稳健
            mode='max',
            verbose=False,
        )
        
        # 训练循环
        best_metrics = None
        
        for epoch in range(self.cfg.training.epochs):
            # 训练
            train_loss = self.train_epoch(model, dataloaders['train'], optimizer, criterion)
            
            # 验证
            val_metrics = self.evaluate(model, dataloaders['val'])
            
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
            
            # 早停检查
            if early_stopping(val_metrics, epoch):
                self.logger.log(f"[EarlyStopping] 在 epoch {early_stopping.best_epoch} 停止")
                break
            
            best_metrics = val_metrics
        
        # 测试
        test_metrics = self.evaluate(model, dataloaders['test'])
        
        self.logger.log(f"\n[Test Results]")
        self.logger.log(f"  AUC:    {test_metrics['auc']:.4f}")
        self.logger.log(f"  AUPR:   {test_metrics['aupr']:.4f}")
        self.logger.log(f"  F1:     {test_metrics['f1']:.4f}")
        self.logger.log(f"  Recall: {test_metrics['recall']:.4f}")
        self.logger.log(f"  MCC:    {test_metrics['mcc']:.4f}")
        
        return test_metrics
    
    def train(self):
        """训练所有折"""
        set_seed(self.cfg.training.seed)
        
        self.load_data()
        
        all_test_metrics = []
        
        for fold_idx in range(self.cfg.kfold.n_splits):
            test_metrics = self.train_fold(fold_idx)
            all_test_metrics.append(test_metrics)
        
        # 汇总结果
        self.logger.log(f"\n{'='*60}")
        self.logger.log(f"5-Fold 平均结果")
        self.logger.log(f"{'='*60}")
        
        avg_auc = np.mean([m['auc'] for m in all_test_metrics])
        avg_aupr = np.mean([m['aupr'] for m in all_test_metrics])
        avg_f1 = np.mean([m['f1'] for m in all_test_metrics])
        avg_recall = np.mean([m['recall'] for m in all_test_metrics])
        avg_mcc = np.mean([m['mcc'] for m in all_test_metrics])
        
        std_auc = np.std([m['auc'] for m in all_test_metrics])
        std_aupr = np.std([m['aupr'] for m in all_test_metrics])
        std_f1 = np.std([m['f1'] for m in all_test_metrics])
        std_recall = np.std([m['recall'] for m in all_test_metrics])
        std_mcc = np.std([m['mcc'] for m in all_test_metrics])
        
        self.logger.log(f"AUC:    {avg_auc:.4f} ± {std_auc:.4f}")
        self.logger.log(f"AUPR:   {avg_aupr:.4f} ± {std_aupr:.4f}")
        self.logger.log(f"F1:     {avg_f1:.4f} ± {std_f1:.4f}")
        self.logger.log(f"Recall: {avg_recall:.4f} ± {std_recall:.4f}")
        self.logger.log(f"MCC:    {avg_mcc:.4f} ± {std_mcc:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Baseline 模型训练')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--device', type=str, default='cuda', help='计算设备')
    parser.add_argument('--output_dir', type=str, default='./results', help='输出目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    
    # 加载配置
    if args.config:
        from config import Config
        cfg = Config.load(args.config)
    else:
        cfg = get_default_config()
    
    # 覆盖参数
    cfg.output_dir = args.output_dir
    cfg.training.seed = args.seed
    
    # 创建输出目录
    os.makedirs(cfg.output_dir, exist_ok=True)
    
    # 训练
    trainer = BaselineTrainer(cfg, device=args.device, verbose=True)
    trainer.train()


if __name__ == '__main__':
    main()

