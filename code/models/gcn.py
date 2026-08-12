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

        assert num_layers in [1, 2], "GCN 层数必须为 1 或 2"

        self.in_dim = in_dim

        self.hidden_dim = hidden_dim

        self.out_dim = out_dim

        self.num_layers = num_layers

        self.dropout_rate = dropout

        self.use_batch_norm = use_batch_norm

        self.use_residual = use_residual

        self.layer1 = GCNLayer(in_dim, hidden_dim, activation=activation)

        if use_batch_norm:

            self.bn1 = nn.LayerNorm(hidden_dim)

        self.dropout1 = nn.Dropout(dropout)

        if num_layers == 2:

            self.layer2 = GCNLayer(hidden_dim, out_dim, activation=activation)

            if use_batch_norm:

                self.bn2 = nn.LayerNorm(out_dim)

            self.dropout2 = nn.Dropout(dropout)

        else:

            self.layer2 = GCNLayer(hidden_dim, out_dim, activation="none")

        if use_residual and in_dim == out_dim:

            self.residual = True

        else:

            self.residual = False

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:

        x_input = x

        x = self.layer1(x, adj)

        if self.use_batch_norm:

            x = self.bn1(x)

        x = self.dropout1(x)

        if self.num_layers == 2:

            x = self.layer2(x, adj)

            if self.use_batch_norm:

                x = self.bn2(x)

            x = self.dropout2(x)

        else:

            x = self.layer2(x, adj)

        if self.residual:

            x = x + x_input

        return x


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
