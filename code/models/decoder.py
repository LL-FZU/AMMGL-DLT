import torch

import torch.nn as nn

from typing import Optional


class PairDecoder(nn.Module):
    def __init__(
        self,
        feat_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
        num_layers: int = 2,
    ):

        super().__init__()

        self.feat_dim = feat_dim

        self.hidden_dim = hidden_dim

        self.dropout_rate = dropout

        self.use_batch_norm = use_batch_norm

        self.num_layers = num_layers

        if activation == "relu":

            self.act = nn.ReLU()

        elif activation == "elu":

            self.act = nn.ELU()

        elif activation == "gelu":

            self.act = nn.GELU()

        else:

            raise ValueError(f"未知的激活函数：{activation}")

        pair_feat_dim = 4 * feat_dim

        layers = []

        layers.append(nn.Linear(pair_feat_dim, hidden_dim))

        if use_batch_norm:

            layers.append(nn.BatchNorm1d(hidden_dim))

        layers.append(self.act)

        layers.append(nn.Dropout(dropout))

        for _ in range(num_layers - 1):

            layers.append(nn.Linear(hidden_dim, hidden_dim))

            if use_batch_norm:

                layers.append(nn.BatchNorm1d(hidden_dim))

            layers.append(self.act)

            layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(hidden_dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, lnc_feat: torch.Tensor, drug_feat: torch.Tensor) -> torch.Tensor:

        concat_feat = torch.cat([lnc_feat, drug_feat], dim=1)

        prod_feat = lnc_feat * drug_feat

        diff_feat = torch.abs(lnc_feat - drug_feat)

        pair_feat = torch.cat([concat_feat, prod_feat, diff_feat], dim=1)

        logits = self.mlp(pair_feat)

        logits = logits.squeeze(1)

        return logits


class PairDecoderWithProb(nn.Module):
    def __init__(
        self,
        feat_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
        num_layers: int = 2,
    ):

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

        logits = self.decoder(lnc_feat, drug_feat)

        prob = torch.sigmoid(logits)

        return prob
