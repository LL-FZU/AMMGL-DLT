import torch

import torch.nn as nn

import torch.nn.functional as F

from typing import Optional


class GCNLayer(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, activation: str = "relu", use_bias: bool = True
    ):

        super().__init__()

        self.in_dim = in_dim

        self.out_dim = out_dim

        self.linear = nn.Linear(in_dim, out_dim, bias=use_bias)

        if activation == "relu":

            self.activation = nn.ReLU()

        elif activation == "elu":

            self.activation = nn.ELU()

        elif activation == "gelu":

            self.activation = nn.GELU()

        elif activation == "none":

            self.activation = None

        else:

            raise ValueError(f"未知的激活函数：{activation}")

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:

        x = self.linear(x)

        x = torch.spmm(adj, x) if adj.is_sparse else torch.mm(adj, x)

        if self.activation is not None:

            x = self.activation(x)

        return x


class GCN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = False,
        use_residual: bool = False,
    ):

        super().__init__()

        if num_layers < 1:
            raise ValueError("GCN needs at least one propagation layer")
        self.num_layers = num_layers
        self.residual = use_residual and in_dim == out_dim
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            width = out_dim if i == num_layers - 1 else hidden_dim
            self.layers.append(GCNLayer(in_dim if i == 0 else hidden_dim, width, activation))
        self.norms = nn.ModuleList(
            nn.LayerNorm(layer.out_dim) if use_batch_norm else nn.Identity()
            for layer in self.layers
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        initial = x
        for layer, norm in zip(self.layers, self.norms):
            x = self.dropout(norm(layer(x, adj)))
        return x + initial if self.residual else x


class DualGCN(nn.Module):
    def __init__(
        self,
        feat_dim: int = 128,
        hidden_dim: int = 128,
        out_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = False,
        use_residual: bool = False,
    ):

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

    def forward(
        self,
        lnc_feat: torch.Tensor,
        lnc_adj: torch.Tensor,
        drug_feat: torch.Tensor,
        drug_adj: torch.Tensor,
    ) -> tuple:

        lnc_out = self.lnc_gcn(lnc_feat, lnc_adj)

        drug_out = self.drug_gcn(drug_feat, drug_adj)

        return lnc_out, drug_out
