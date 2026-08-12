import torch
import torch.nn as nn
from .magif import DualMAGIF
from .gcn import DualGCN
from .decoder import PairDecoder
from typing import Tuple


class GCNModel(nn.Module):
    """
    完整的 GCN 模型：离线特征 -> MAGIF -> 同质图 GCN -> Decoder
    
    关键设计：
    - MAGIF 和 GCN 都作用在「全图所有节点」上，输入维度为 (N, D)
    - Decoder 只作用在「batch 指定的边对应节点」上，输入维度为 (batch_size, D)
    
    正确的调用流程：
      Step 1. lnc_all_feat: (N_lnc, D_lnc*)  # 全量特征
              drug_all_feat: (N_drug, D_drug*)
      Step 2. MAGIF -> lnc_fused: (N_lnc, 128), drug_fused: (N_drug, 128)
      Step 3. GCN   -> lnc_gcn:  (N_lnc, 128), drug_gcn:  (N_drug, 128)
      Step 4. 取 batch 节点: lnc_gcn[lnc_idx], drug_gcn[drug_idx]  # (batch_size, 128)
      Step 5. Decoder -> logits: (batch_size,)
    
    forward() 接收的是全量特征 + 全图邻接矩阵 + batch 边索引。
    """
    
    def __init__(self,
                 lnc_kmer2vec_dim: int = 256,
                 lnc_pseknc_dim: int = 154,
                 drug_maccs_dim: int = 166,
                 drug_graph_dim: int = 128,
                 hidden_dim: int = 128,
                 feat_dim: int = 128,
                 gcn_num_layers: int = 2,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 use_batch_norm: bool = True,
                 use_residual: bool = False,
                 decoder_num_layers: int = 2):
        super().__init__()
        
        self.feat_dim = feat_dim
        
        # ========== MAGIF 融合（全图节点） ==========
        self.dual_magif = DualMAGIF(
            lnc_in_dim1=lnc_kmer2vec_dim,
            lnc_in_dim2=lnc_pseknc_dim,
            drug_in_dim1=drug_maccs_dim,
            drug_in_dim2=drug_graph_dim,
            hidden_dim=hidden_dim,
            out_dim=feat_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
        )
        
        # ========== 同质图 GCN（全图） ==========
        self.dual_gcn = DualGCN(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            out_dim=feat_dim,
            num_layers=gcn_num_layers,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            use_residual=use_residual,
        )
        
        # ========== Pair Decoder（batch 边对） ==========
        self.decoder = PairDecoder(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            num_layers=decoder_num_layers,
        )
    
    def encode(self,
               lnc_kmer2vec_all: torch.Tensor,
               lnc_pseknc_all: torch.Tensor,
               drug_maccs_all: torch.Tensor,
               drug_graph_all: torch.Tensor,
               lnc_adj: torch.Tensor,
               drug_adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对全图所有节点进行编码（MAGIF + GCN）。
        
        Args:
            lnc_kmer2vec_all: (N_lnc, 256)  全量 lncRNA kmer2vec
            lnc_pseknc_all:   (N_lnc, 154)  全量 lncRNA pseknc
            drug_maccs_all:   (N_drug, 166) 全量 drug maccs
            drug_graph_all:   (N_drug, 128) 全量 drug graph
            lnc_adj:          (N_lnc, N_lnc)
            drug_adj:         (N_drug, N_drug)
        
        Returns:
            lnc_emb: (N_lnc, 128)
            drug_emb: (N_drug, 128)
        """
        # Step 1: MAGIF 融合全图节点特征
        lnc_fused, drug_fused = self.dual_magif(
            lnc_kmer2vec_all, lnc_pseknc_all,
            drug_maccs_all, drug_graph_all
        )  # (N_lnc, 128), (N_drug, 128)
        
        # Step 2: GCN 在全图上传播
        lnc_emb, drug_emb = self.dual_gcn(
            lnc_fused, lnc_adj,
            drug_fused, drug_adj
        )  # (N_lnc, 128), (N_drug, 128)
        
        return lnc_emb, drug_emb
    
    def forward(self,
                lnc_kmer2vec_all: torch.Tensor,
                lnc_pseknc_all: torch.Tensor,
                drug_maccs_all: torch.Tensor,
                drug_graph_all: torch.Tensor,
                lnc_adj: torch.Tensor,
                drug_adj: torch.Tensor,
                lnc_idx: torch.Tensor,
                drug_idx: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            lnc_kmer2vec_all: (N_lnc, 256)  全量特征
            lnc_pseknc_all:   (N_lnc, 154)
            drug_maccs_all:   (N_drug, 166)
            drug_graph_all:   (N_drug, 128)
            lnc_adj:          (N_lnc, N_lnc)
            drug_adj:         (N_drug, N_drug)
            lnc_idx:          (batch_size,)  当前 batch 边的 lncRNA 节点索引
            drug_idx:         (batch_size,)  当前 batch 边的 drug 节点索引
        
        Returns:
            logits: (batch_size,)
        """
        # Step 1+2: 全图编码
        lnc_emb, drug_emb = self.encode(
            lnc_kmer2vec_all, lnc_pseknc_all,
            drug_maccs_all, drug_graph_all,
            lnc_adj, drug_adj
        )  # (N_lnc, 128), (N_drug, 128)
        
        # Step 3: 取出 batch 对应的节点表示
        lnc_batch = lnc_emb[lnc_idx]   # (batch_size, 128)
        drug_batch = drug_emb[drug_idx] # (batch_size, 128)
        
        # Step 4: Decoder
        logits = self.decoder(lnc_batch, drug_batch)  # (batch_size,)
        
        return logits


class GCNModelWithProb(nn.Module):
    """GCN 模型（带概率输出）"""
    
    def __init__(self, **kwargs):
        super().__init__()
        self.model = GCNModel(**kwargs)
    
    def encode(self, *args, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model.encode(*args, **kwargs)
    
    def forward(self, *args, **kwargs) -> torch.Tensor:
        logits = self.model(*args, **kwargs)
        return torch.sigmoid(logits)
