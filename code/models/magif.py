import torch

import torch.nn as nn

import torch.nn.functional as F

from typing import Tuple


class MAGIF(nn.Module):
    def __init__(
        self,
        in_dim1: int,
        in_dim2: int,
        hidden_dim: int = 128,
        out_dim: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
    ):

        super().__init__()

        self.in_dim1 = in_dim1

        self.in_dim2 = in_dim2

        self.hidden_dim = hidden_dim

        self.out_dim = out_dim

        self.dropout_rate = dropout

        self.use_batch_norm = use_batch_norm

        if activation == "relu":

            self.act = nn.ReLU()

        elif activation == "elu":

            self.act = nn.ELU()

        elif activation == "gelu":

            self.act = nn.GELU()

        else:

            raise ValueError(f"未知的激活函数：{activation}")

        self.proj1 = nn.Linear(in_dim1, hidden_dim)

        if use_batch_norm:

            self.bn1 = nn.LayerNorm(hidden_dim)

        self.proj2 = nn.Linear(in_dim2, hidden_dim)

        if use_batch_norm:

            self.bn2 = nn.LayerNorm(hidden_dim)

        self.gate1 = nn.Linear(hidden_dim, 1)

        self.gate2 = nn.Linear(hidden_dim, 1)

        interaction_dim = hidden_dim * 4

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

        proj1 = self.proj1(feat1)

        if self.use_batch_norm:

            proj1 = self.bn1(proj1)

        proj1 = self.act(proj1)

        proj1 = self.dropout(proj1)

        proj2 = self.proj2(feat2)

        if self.use_batch_norm:

            proj2 = self.bn2(proj2)

        proj2 = self.act(proj2)

        proj2 = self.dropout(proj2)

        gate1_logits = self.gate1(proj1)

        gate2_logits = self.gate2(proj2)

        gate_logits = torch.cat([gate1_logits, gate2_logits], dim=1)

        gate_weights = F.softmax(gate_logits, dim=1)

        gate1 = gate_weights[:, 0:1]

        gate2 = gate_weights[:, 1:2]

        weighted_proj1 = proj1 * gate1

        weighted_proj2 = proj2 * gate2

        interaction_prod = weighted_proj1 * weighted_proj2

        interaction_diff = torch.abs(weighted_proj1 - weighted_proj2)

        # Eq. (3) retains both weighted views alongside their two interactions.
        interaction = torch.cat(
            [weighted_proj1, weighted_proj2, interaction_prod, interaction_diff], dim=1
        )

        fused = self.fusion_mlp(interaction)

        if self.use_batch_norm:

            fused = self.bn_fusion(fused)

        fused = self.dropout(fused)

        return fused


class DualMAGIF(nn.Module):
    def __init__(
        self,
        lnc_in_dim1: int,
        lnc_in_dim2: int,
        drug_in_dim1: int,
        drug_in_dim2: int,
        hidden_dim: int = 128,
        out_dim: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
    ):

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

    def forward(
        self,
        lnc_feat1: torch.Tensor,
        lnc_feat2: torch.Tensor,
        drug_feat1: torch.Tensor,
        drug_feat2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        lnc_fused = self.lnc_magif(lnc_feat1, lnc_feat2)

        drug_fused = self.drug_magif(drug_feat1, drug_feat2)

        return lnc_fused, drug_fused
