import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class GCNLayer(nn.Module):
    """
    单层 GCN。
    
    公式：H' = σ(D^{-1/2} A D^{-1/2} H W + b)
    
    其中：
    - A: 邻接矩阵（已归一化）
    - H: 节点特征
    - W: 权重矩阵
    - σ: 激活函数
    """
    
    def __init__(self,
                 in_dim: int,
                 out_dim: int,
                 activation: str = 'relu',
                 use_bias: bool = True):
        """
        Args:
            in_dim: 输入特征维度
            out_dim: 输出特征维度
            activation: 激活函数 ('relu', 'elu', 'gelu', 'none')
            use_bias: 是否使用偏置
        """
        super().__init__()
        
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # 线性变换
        self.linear = nn.Linear(in_dim, out_dim, bias=use_bias)
        
        # 激活函数
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'elu':
            self.activation = nn.ELU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'none':
            self.activation = None
        else:
            raise ValueError(f"未知的激活函数：{activation}")
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            x: 节点特征 (N, in_dim)
            adj: 归一化后的邻接矩阵 (N, N)
        
        Returns:
            output: (N, out_dim)
        """
        # 线性变换
        x = self.linear(x)  # (N, out_dim)
        
        # 图卷积：A @ x
        x = torch.spmm(adj, x) if adj.is_sparse else torch.mm(adj, x)  # (N, out_dim)
        
        # 激活
        if self.activation is not None:
            x = self.activation(x)
        
        return x


class GCN(nn.Module):
    """
    多层 GCN。
    
    职责：对同质图进行卷积，聚合邻域信息
    
    输入：
        x: (N, in_dim)  # 节点特征
        adj: (N, N)     # 归一化邻接矩阵
    
    输出：
        out: (N, out_dim)  # 节点表示
    """
    
    def __init__(self,
                 in_dim: int,
                 hidden_dim: int = 128,
                 out_dim: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 use_batch_norm: bool = False,
                 use_residual: bool = False):
        """
        Args:
            in_dim: 输入特征维度
            hidden_dim: 隐层维度
            out_dim: 输出维度
            num_layers: GCN 层数（1 或 2）
            dropout: dropout 比例
            activation: 激活函数
            use_batch_norm: 是否使用 batch norm
            use_residual: 是否使用 residual 连接
        """
        super().__init__()
        
        assert num_layers in [1, 2], "GCN 层数必须为 1 或 2"
        
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.use_batch_norm = use_batch_norm
        self.use_residual = use_residual
        
        # ========== 第一层 ==========
        self.layer1 = GCNLayer(in_dim, hidden_dim, activation=activation)
        if use_batch_norm:
            self.bn1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        
        # ========== 第二层（可选）==========
        if num_layers == 2:
            self.layer2 = GCNLayer(hidden_dim, out_dim, activation=activation)
            if use_batch_norm:
                self.bn2 = nn.LayerNorm(out_dim)
            self.dropout2 = nn.Dropout(dropout)
        else:
            # 如果只有 1 层，直接投影到输出维度
            self.layer2 = GCNLayer(hidden_dim, out_dim, activation='none')
        
        # ========== Residual 连接 ==========
        if use_residual and in_dim == out_dim:
            self.residual = True
        else:
            self.residual = False
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            x: 节点特征 (N, in_dim)
            adj: 归一化邻接矩阵 (N, N)
        
        Returns:
            out: (N, out_dim)
        """
        # 保存输入用于 residual
        x_input = x
        
        # ========== 第一层 ==========
        x = self.layer1(x, adj)  # (N, hidden_dim)
        if self.use_batch_norm:
            x = self.bn1(x)
        x = self.dropout1(x)
        
        # ========== 第二层 ==========
        if self.num_layers == 2:
            x = self.layer2(x, adj)  # (N, out_dim)
            if self.use_batch_norm:
                x = self.bn2(x)
            x = self.dropout2(x)
        else:
            x = self.layer2(x, adj)  # (N, out_dim)
        
        # ========== Residual 连接 ==========
        if self.residual:
            x = x + x_input
        
        return x


class DualGCN(nn.Module):
    """
    双路 GCN - 同时对 lncRNA 和 drug 进行图卷积。
    
    职责：分别对 lncRNA 和 drug 的同质图进行卷积
    
    输入：
        lnc_feat: (N_lnc, feat_dim)
        lnc_adj: (N_lnc, N_lnc)
        drug_feat: (N_drug, feat_dim)
        drug_adj: (N_drug, N_drug)
    
    输出：
        lnc_out: (N_lnc, out_dim)
        drug_out: (N_drug, out_dim)
    """
    
    def __init__(self,
                 feat_dim: int = 128,
                 hidden_dim: int = 128,
                 out_dim: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 use_batch_norm: bool = False,
                 use_residual: bool = False):
        """
        Args:
            feat_dim: 输入特征维度
            hidden_dim: 隐层维度
            out_dim: 输出维度
            num_layers: GCN 层数
            dropout: dropout 比例
            activation: 激活函数
            use_batch_norm: 是否使用 batch norm
            use_residual: 是否使用 residual 连接
        """
        super().__init__()
        
        self.lnc_gcn = GCN(
            in_dim=feat_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            use_residual=use_residual,
        )
        
        self.drug_gcn = GCN(
            in_dim=feat_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            use_residual=use_residual,
        )
    
    def forward(self,
                lnc_feat: torch.Tensor,
                lnc_adj: torch.Tensor,
                drug_feat: torch.Tensor,
                drug_adj: torch.Tensor) -> tuple:
        """
        前向传播。
        
        Args:
            lnc_feat: (N_lnc, feat_dim)
            lnc_adj: (N_lnc, N_lnc)
            drug_feat: (N_drug, feat_dim)
            drug_adj: (N_drug, N_drug)
        
        Returns:
            (lnc_out, drug_out)
                lnc_out: (N_lnc, out_dim)
                drug_out: (N_drug, out_dim)
        """
        lnc_out = self.lnc_gcn(lnc_feat, lnc_adj)
        drug_out = self.drug_gcn(drug_feat, drug_adj)
        
        return lnc_out, drug_out

