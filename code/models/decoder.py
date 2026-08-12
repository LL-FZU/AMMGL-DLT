import torch
import torch.nn as nn
from typing import Optional


class PairDecoder(nn.Module):
    """
    配对解码器。
    
    职责：从 lncRNA 和 drug 的融合特征预测关联概率
    
    机制：
    1. 拼接特征：[z_l || z_d || z_l * z_d || |z_l - z_d|]
    2. MLP 解码：多层感知机
    3. 输出：logits 或概率
    
    输入：
        lnc_feat: (batch_size, feat_dim)  # lncRNA 融合特征
        drug_feat: (batch_size, feat_dim)  # drug 融合特征
    
    输出：
        logits: (batch_size,)  # 关联 logits
    """
    
    def __init__(self,
                 feat_dim: int = 128,
                 hidden_dim: int = 128,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 use_batch_norm: bool = True,
                 num_layers: int = 2):
        """
        Args:
            feat_dim: 输入特征维度（lncRNA 和 drug 的融合特征维度）
            hidden_dim: 隐层维度
            dropout: dropout 比例
            activation: 激活函数 ('relu', 'elu', 'gelu')
            use_batch_norm: 是否使用 batch norm
            num_layers: MLP 层数（不包括输出层）
        """
        super().__init__()
        
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.use_batch_norm = use_batch_norm
        self.num_layers = num_layers
        
        # 激活函数
        if activation == 'relu':
            self.act = nn.ReLU()
        elif activation == 'elu':
            self.act = nn.ELU()
        elif activation == 'gelu':
            self.act = nn.GELU()
        else:
            raise ValueError(f"未知的激活函数：{activation}")
        
        # ========== 特征拼接维度 ==========
        # [z_l || z_d || z_l * z_d || |z_l - z_d|]
        # = feat_dim + feat_dim + feat_dim + feat_dim = 4 * feat_dim
        pair_feat_dim = 4 * feat_dim
        
        # ========== MLP 解码器 ==========
        layers = []
        
        # 第一层：pair_feat_dim -> hidden_dim
        layers.append(nn.Linear(pair_feat_dim, hidden_dim))
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(self.act)
        layers.append(nn.Dropout(dropout))
        
        # 中间层：hidden_dim -> hidden_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(self.act)
            layers.append(nn.Dropout(dropout))
        
        # 输出层：hidden_dim -> 1
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, lnc_feat: torch.Tensor, drug_feat: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            lnc_feat: (batch_size, feat_dim)
            drug_feat: (batch_size, feat_dim)
        
        Returns:
            logits: (batch_size,)
        """
        # ========== 特征拼接 ==========
        # Concatenation
        concat_feat = torch.cat([lnc_feat, drug_feat], dim=1)  # (batch_size, 2*feat_dim)
        
        # Element-wise product
        prod_feat = lnc_feat * drug_feat  # (batch_size, feat_dim)
        
        # Absolute difference
        diff_feat = torch.abs(lnc_feat - drug_feat)  # (batch_size, feat_dim)
        
        # 拼接所有特征
        pair_feat = torch.cat([concat_feat, prod_feat, diff_feat], dim=1)  # (batch_size, 4*feat_dim)
        
        # ========== MLP 解码 ==========
        logits = self.mlp(pair_feat)  # (batch_size, 1)
        logits = logits.squeeze(1)  # (batch_size,)
        
        return logits


class PairDecoderWithProb(nn.Module):
    """
    配对解码器（带概率输出）。
    
    在 PairDecoder 基础上添加 sigmoid 激活，输出概率。
    """
    
    def __init__(self,
                 feat_dim: int = 128,
                 hidden_dim: int = 128,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 use_batch_norm: bool = True,
                 num_layers: int = 2):
        """
        Args:
            feat_dim: 输入特征维度
            hidden_dim: 隐层维度
            dropout: dropout 比例
            activation: 激活函数
            use_batch_norm: 是否使用 batch norm
            num_layers: MLP 层数
        """
        super().__init__()
        
        self.decoder = PairDecoder(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            num_layers=num_layers,
        )
    
    def forward(self, lnc_feat: torch.Tensor, drug_feat: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            lnc_feat: (batch_size, feat_dim)
            drug_feat: (batch_size, feat_dim)
        
        Returns:
            prob: (batch_size,)  # 概率 [0, 1]
        """
        logits = self.decoder(lnc_feat, drug_feat)
        prob = torch.sigmoid(logits)
        return prob

