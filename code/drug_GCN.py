"""Lightweight graph convolution encoder for molecular graphs."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # A 已经是正规化后的邻接（见 builder），此处只做一次消息传递
        return A @ self.lin(X)

class DrugGCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dims=(128, 128), out_dim: int = 256, readout: str = 'mean', drop: float = 0.1):
        super().__init__()
        dims = [in_dim] + list(hidden_dims)
        self.convs = nn.ModuleList([GraphConv(dims[i], dims[i+1]) for i in range(len(dims)-1)])
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(drop)
        self.readout = readout
        self.proj = nn.Linear(dims[-1], out_dim)

    def node_encode(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """编码节点特征，返回节点级表示 [N, H]。
        
        注意：dropout 的行为取决于 self.training 标志。
        在推理时应确保 self.eval() 已被调用，以禁用 dropout。
        """
        h = X
        for conv in self.convs:
            h = conv(h, A)
            h = self.act(h)
            h = self.dropout(h)
        return h  # [N, H]

    def graph_readout(self, H: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """图级读出：将节点表示聚合为图表示。
        
        Args:
            H: 节点表示 [N, H]
            mask: 节点掩码 [N]，用于处理 padding（可选）
            
        Returns:
            图表示 [H]
        """
        if mask is None:
            mask = torch.ones(H.size(0), device=H.device)
        if self.readout == 'sum':
            return (H * mask.unsqueeze(1)).sum(0)
        if self.readout == 'max':
            masked = H.masked_fill(mask.unsqueeze(1)==0, float('-inf'))
            return masked.max(0).values
        # 默认 mean
        denom = torch.clamp(mask.sum(), min=1.0)
        return (H * mask.unsqueeze(1)).sum(0) / denom

    def forward(self, X: torch.Tensor, A: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """前向传播：分子图 → 图级嵌入。
        
        Args:
            X: 原子特征 [N, F]
            A: 邻接矩阵（已归一化）[N, N]
            mask: 节点掩码 [N]（可选）
            
        Returns:
            图级嵌入 [out_dim]
            
        重要：推理时应确保 self.eval() 已被调用，以禁用 dropout。
        """
        H = self.node_encode(X, A)
        g = self.graph_readout(H, mask)     # [H]
        z = self.proj(g)                    # [out_dim]
        return z



