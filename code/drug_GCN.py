import torch

import torch.nn as nn

import torch.nn.functional as F


class GraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):

        super().__init__()

        self.lin = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:

        return A @ self.lin(X)


class DrugGCN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims=(128, 128),
        out_dim: int = 256,
        readout: str = "mean",
        drop: float = 0.1,
    ):

        super().__init__()

        dims = [in_dim] + list(hidden_dims)

        self.convs = nn.ModuleList(
            [GraphConv(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )

        self.act = nn.ReLU()

        self.dropout = nn.Dropout(drop)

        self.readout = readout

        self.proj = nn.Linear(dims[-1], out_dim)

    def node_encode(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:

        h = X

        for conv in self.convs:

            h = conv(h, A)

            h = self.act(h)

            h = self.dropout(h)

        return h

    def graph_readout(self, H: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:

        if mask is None:

            mask = torch.ones(H.size(0), device=H.device)

        if self.readout == "sum":

            return (H * mask.unsqueeze(1)).sum(0)

        if self.readout == "max":

            masked = H.masked_fill(mask.unsqueeze(1) == 0, float("-inf"))

            return masked.max(0).values

        denom = torch.clamp(mask.sum(), min=1.0)

        return (H * mask.unsqueeze(1)).sum(0) / denom

    def forward(
        self, X: torch.Tensor, A: torch.Tensor, mask: torch.Tensor = None
    ) -> torch.Tensor:

        H = self.node_encode(X, A)

        g = self.graph_readout(H, mask)

        z = self.proj(g)

        return z
