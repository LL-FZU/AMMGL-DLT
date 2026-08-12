import torch
import torch.nn as nn
from .magif import DualMAGIF
from .decoder import PairDecoder, PairDecoderWithProb
from typing import Tuple, Optional


class BaselineModel(nn.Module):
    """
    Baseline 模型：离线特征 -> MAGIF -> Decoder
    
    不涉及图传播，只做特征融合和配对解码。
    
    架构：
    1. lncRNA MAGIF：kmer2vec + pseknc -> (N_lnc, 128)
    2. drug MAGIF：maccs + graph -> (N_drug, 128)
    3. Pair Decoder：(z_l, z_d) -> logits
    
    输入：
        lnc_kmer2vec: (batch_size, 256)
        lnc_pseknc: (batch_size, 154)
        drug_maccs: (batch_size, 166)
        drug_graph: (batch_size, 128)
    
    输出：
        logits: (batch_size,)  # 关联 logits
    """
    
    def __init__(self,
                 lnc_kmer2vec_dim: int = 256,
                 lnc_pseknc_dim: int = 154,
                 drug_maccs_dim: int = 166,
                 drug_graph_dim: int = 128,
                 hidden_dim: int = 128,
                 feat_dim: int = 128,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 use_batch_norm: bool = True,
                 decoder_num_layers: int = 2):
        """
        Args:
            lnc_kmer2vec_dim: lncRNA kmer2vec 维度
            lnc_pseknc_dim: lncRNA PseKNC 维度
            drug_maccs_dim: drug MACCS 维度
            drug_graph_dim: drug graph embedding 维度
            hidden_dim: MAGIF 隐层维度
            feat_dim: MAGIF 输出维度（融合特征维度）
            dropout: dropout 比例
            activation: 激活函数
            use_batch_norm: 是否使用 batch norm
            decoder_num_layers: Decoder MLP 层数
        """
        super().__init__()
        
        self.lnc_kmer2vec_dim = lnc_kmer2vec_dim
        self.lnc_pseknc_dim = lnc_pseknc_dim
        self.drug_maccs_dim = drug_maccs_dim
        self.drug_graph_dim = drug_graph_dim
        self.hidden_dim = hidden_dim
        self.feat_dim = feat_dim
        
        # ========== MAGIF 融合 ==========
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
        
        # ========== Pair Decoder ==========
        self.decoder = PairDecoder(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            num_layers=decoder_num_layers,
        )
    
    def forward(self,
                lnc_kmer2vec: torch.Tensor,
                lnc_pseknc: torch.Tensor,
                drug_maccs: torch.Tensor,
                drug_graph: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            lnc_kmer2vec: (batch_size, 256)
            lnc_pseknc: (batch_size, 154)
            drug_maccs: (batch_size, 166)
            drug_graph: (batch_size, 128)
        
        Returns:
            logits: (batch_size,)
        """
        # ========== MAGIF 融合 ==========
        lnc_fused, drug_fused = self.dual_magif(
            lnc_kmer2vec, lnc_pseknc,
            drug_maccs, drug_graph
        )
        # lnc_fused: (batch_size, 128)
        # drug_fused: (batch_size, 128)
        
        # ========== Pair Decoder ==========
        logits = self.decoder(lnc_fused, drug_fused)
        # logits: (batch_size,)
        
        return logits
    
    def get_fused_features(self,
                           lnc_kmer2vec: torch.Tensor,
                           lnc_pseknc: torch.Tensor,
                           drug_maccs: torch.Tensor,
                           drug_graph: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取融合特征（用于调试或后续使用）。
        
        Args:
            lnc_kmer2vec: (batch_size, 256)
            lnc_pseknc: (batch_size, 154)
            drug_maccs: (batch_size, 166)
            drug_graph: (batch_size, 128)
        
        Returns:
            (lnc_fused, drug_fused)
                lnc_fused: (batch_size, 128)
                drug_fused: (batch_size, 128)
        """
        lnc_fused, drug_fused = self.dual_magif(
            lnc_kmer2vec, lnc_pseknc,
            drug_maccs, drug_graph
        )
        return lnc_fused, drug_fused


class BaselineModelWithProb(nn.Module):
    """
    Baseline 模型（带概率输出）。
    
    在 BaselineModel 基础上添加 sigmoid 激活，输出概率。
    """
    
    def __init__(self,
                 lnc_kmer2vec_dim: int = 256,
                 lnc_pseknc_dim: int = 154,
                 drug_maccs_dim: int = 166,
                 drug_graph_dim: int = 128,
                 hidden_dim: int = 128,
                 feat_dim: int = 128,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 use_batch_norm: bool = True,
                 decoder_num_layers: int = 2):
        """
        Args:
            lnc_kmer2vec_dim: lncRNA kmer2vec 维度
            lnc_pseknc_dim: lncRNA PseKNC 维度
            drug_maccs_dim: drug MACCS 维度
            drug_graph_dim: drug graph embedding 维度
            hidden_dim: MAGIF 隐层维度
            feat_dim: MAGIF 输出维度
            dropout: dropout 比例
            activation: 激活函数
            use_batch_norm: 是否使用 batch norm
            decoder_num_layers: Decoder MLP 层数
        """
        super().__init__()
        
        self.model = BaselineModel(
            lnc_kmer2vec_dim=lnc_kmer2vec_dim,
            lnc_pseknc_dim=lnc_pseknc_dim,
            drug_maccs_dim=drug_maccs_dim,
            drug_graph_dim=drug_graph_dim,
            hidden_dim=hidden_dim,
            feat_dim=feat_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            decoder_num_layers=decoder_num_layers,
        )
    
    def forward(self,
                lnc_kmer2vec: torch.Tensor,
                lnc_pseknc: torch.Tensor,
                drug_maccs: torch.Tensor,
                drug_graph: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            lnc_kmer2vec: (batch_size, 256)
            lnc_pseknc: (batch_size, 154)
            drug_maccs: (batch_size, 166)
            drug_graph: (batch_size, 128)
        
        Returns:
            prob: (batch_size,)  # 概率 [0, 1]
        """
        logits = self.model(lnc_kmer2vec, lnc_pseknc, drug_maccs, drug_graph)
        prob = torch.sigmoid(logits)
        return prob
    
    def get_fused_features(self,
                           lnc_kmer2vec: torch.Tensor,
                           lnc_pseknc: torch.Tensor,
                           drug_maccs: torch.Tensor,
                           drug_graph: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取融合特征"""
        return self.model.get_fused_features(lnc_kmer2vec, lnc_pseknc, drug_maccs, drug_graph)

