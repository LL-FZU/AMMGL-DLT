import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class MAGIF(nn.Module):
    """
    模态自适应门控交互融合模块 (Modality-Adaptive Gated Interaction Fusion)
    
    职责：融合两路特征（如 kmer2vec + pseknc）
    
    机制：
    1. 模态独立投影：将两路特征投影到统一维度
    2. 门控权重：学习每个模态的重要性
    3. 交互融合：element-wise product + absolute difference
    4. 融合 MLP：进一步融合
    
    输入：
        feat1: (batch_size, D1)  # 第一路特征
        feat2: (batch_size, D2)  # 第二路特征
    
    输出：
        fused: (batch_size, out_dim)  # 融合特征
    """
    
    def __init__(self,
                 in_dim1: int,
                 in_dim2: int,
                 hidden_dim: int = 128,
                 out_dim: int = 128,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 use_batch_norm: bool = True):
        """
        Args:
            in_dim1: 第一路特征维度
            in_dim2: 第二路特征维度
            hidden_dim: 隐层维度
            out_dim: 输出维度
            dropout: dropout 比例
            activation: 激活函数 ('relu', 'elu', 'gelu')
            use_batch_norm: 是否使用 batch norm
        """
        super().__init__()
        
        self.in_dim1 = in_dim1
        self.in_dim2 = in_dim2
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.dropout_rate = dropout
        self.use_batch_norm = use_batch_norm
        
        # 激活函数
        if activation == 'relu':
            self.act = nn.ReLU()
        elif activation == 'elu':
            self.act = nn.ELU()
        elif activation == 'gelu':
            self.act = nn.GELU()
        else:
            raise ValueError(f"未知的激活函数：{activation}")
        
        # ========== 模态独立投影 ==========
        # 第一路特征投影
        self.proj1 = nn.Linear(in_dim1, hidden_dim)
        if use_batch_norm:
            self.bn1 = nn.LayerNorm(hidden_dim)
        
        # 第二路特征投影
        self.proj2 = nn.Linear(in_dim2, hidden_dim)
        if use_batch_norm:
            self.bn2 = nn.LayerNorm(hidden_dim)
        
        # ========== 门控权重 ==========
        # 学习每个模态的重要性权重
        self.gate1 = nn.Linear(hidden_dim, 1)
        self.gate2 = nn.Linear(hidden_dim, 1)
        
        # ========== 交互融合 ==========
        # 交互特征维度：hidden_dim (element-wise product) + hidden_dim (absolute difference)
        interaction_dim = hidden_dim * 2
        
        # 融合 MLP
        self.fusion_mlp = nn.Sequential(
            nn.Linear(interaction_dim, hidden_dim),
            self.act,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        
        if use_batch_norm:
            self.bn_fusion = nn.LayerNorm(out_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            feat1: (batch_size, in_dim1)
            feat2: (batch_size, in_dim2)
        
        Returns:
            fused: (batch_size, out_dim)
        """
        # ========== 模态独立投影 ==========
        proj1 = self.proj1(feat1)  # (batch_size, hidden_dim)
        if self.use_batch_norm:
            proj1 = self.bn1(proj1)
        proj1 = self.act(proj1)
        proj1 = self.dropout(proj1)
        
        proj2 = self.proj2(feat2)  # (batch_size, hidden_dim)
        if self.use_batch_norm:
            proj2 = self.bn2(proj2)
        proj2 = self.act(proj2)
        proj2 = self.dropout(proj2)
        
        # ========== 门控权重 ==========
        # 计算每个模态的门控权重
        gate1_logits = self.gate1(proj1)  # (batch_size, 1)
        gate2_logits = self.gate2(proj2)  # (batch_size, 1)
        
        # softmax 归一化
        gate_logits = torch.cat([gate1_logits, gate2_logits], dim=1)  # (batch_size, 2)
        gate_weights = F.softmax(gate_logits, dim=1)  # (batch_size, 2)
        
        gate1 = gate_weights[:, 0:1]  # (batch_size, 1)
        gate2 = gate_weights[:, 1:2]  # (batch_size, 1)
        
        # 加权投影特征
        weighted_proj1 = proj1 * gate1  # (batch_size, hidden_dim)
        weighted_proj2 = proj2 * gate2  # (batch_size, hidden_dim)
        
        # ========== 交互融合 ==========
        # Element-wise product
        interaction_prod = weighted_proj1 * weighted_proj2  # (batch_size, hidden_dim)
        
        # Absolute difference
        interaction_diff = torch.abs(weighted_proj1 - weighted_proj2)  # (batch_size, hidden_dim)
        
        # 拼接交互特征
        interaction = torch.cat([interaction_prod, interaction_diff], dim=1)  # (batch_size, hidden_dim*2)
        
        # ========== 融合 MLP ==========
        fused = self.fusion_mlp(interaction)  # (batch_size, out_dim)
        
        if self.use_batch_norm:
            fused = self.bn_fusion(fused)
        
        fused = self.dropout(fused)
        
        return fused


class DualMAGIF(nn.Module):
    """
    双路 MAGIF 融合器。
    
    同时对 lncRNA 和 drug 进行 MAGIF 融合。
    
    输入：
        lnc_feat1: (batch_size, D_lnc1)
        lnc_feat2: (batch_size, D_lnc2)
        drug_feat1: (batch_size, D_drug1)
        drug_feat2: (batch_size, D_drug2)
    
    输出：
        lnc_fused: (batch_size, out_dim)
        drug_fused: (batch_size, out_dim)
    """
    
    def __init__(self,
                 lnc_in_dim1: int,
                 lnc_in_dim2: int,
                 drug_in_dim1: int,
                 drug_in_dim2: int,
                 hidden_dim: int = 128,
                 out_dim: int = 128,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 use_batch_norm: bool = True):
        """
        Args:
            lnc_in_dim1: lncRNA 第一路特征维度
            lnc_in_dim2: lncRNA 第二路特征维度
            drug_in_dim1: drug 第一路特征维度
            drug_in_dim2: drug 第二路特征维度
            hidden_dim: 隐层维度
            out_dim: 输出维度
            dropout: dropout 比例
            activation: 激活函数
            use_batch_norm: 是否使用 batch norm
        """
        super().__init__()
        
        self.lnc_magif = MAGIF(
            in_dim1=lnc_in_dim1,
            in_dim2=lnc_in_dim2,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
        )
        
        self.drug_magif = MAGIF(
            in_dim1=drug_in_dim1,
            in_dim2=drug_in_dim2,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
        )
    
    def forward(self,
                lnc_feat1: torch.Tensor,
                lnc_feat2: torch.Tensor,
                drug_feat1: torch.Tensor,
                drug_feat2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播。
        
        Args:
            lnc_feat1: (batch_size, lnc_in_dim1)
            lnc_feat2: (batch_size, lnc_in_dim2)
            drug_feat1: (batch_size, drug_in_dim1)
            drug_feat2: (batch_size, drug_in_dim2)
        
        Returns:
            (lnc_fused, drug_fused)
                lnc_fused: (batch_size, out_dim)
                drug_fused: (batch_size, out_dim)
        """
        lnc_fused = self.lnc_magif(lnc_feat1, lnc_feat2)
        drug_fused = self.drug_magif(drug_feat1, drug_feat2)
        
        return lnc_fused, drug_fused

