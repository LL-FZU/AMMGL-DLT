import torch
from torch import nn


class NoMAGIFConcatModel(nn.Module):
    def __init__(
        self,
        lnc_kmer2vec_dim: int = 256,
        lnc_pseknc_dim: int = 154,
        drug_maccs_dim: int = 166,
        drug_graph_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
        num_layers: int = 2,
    ):

        super().__init__()

        if activation == "relu":

            act_layer = nn.ReLU

        elif activation == "elu":

            act_layer = nn.ELU

        elif activation == "gelu":

            act_layer = nn.GELU

        else:

            raise ValueError(f"未知的激活函数：{activation}")

        self.lnc_feat_dim = lnc_kmer2vec_dim + lnc_pseknc_dim

        self.drug_feat_dim = drug_maccs_dim + drug_graph_dim

        self.pair_feat_dim = self.lnc_feat_dim + self.drug_feat_dim

        layers = []

        in_dim = self.pair_feat_dim

        for _ in range(num_layers):

            layers.append(nn.Linear(in_dim, hidden_dim))

            if use_batch_norm:

                layers.append(nn.BatchNorm1d(hidden_dim))

            layers.append(act_layer())

            layers.append(nn.Dropout(dropout))

            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        lnc_kmer2vec: torch.Tensor,
        lnc_pseknc: torch.Tensor,
        drug_maccs: torch.Tensor,
        drug_graph: torch.Tensor,
    ) -> torch.Tensor:

        lnc_feat = torch.cat([lnc_kmer2vec, lnc_pseknc], dim=1)

        drug_feat = torch.cat([drug_maccs, drug_graph], dim=1)

        pair_feat = torch.cat([lnc_feat, drug_feat], dim=1)

        logits = self.mlp(pair_feat).squeeze(1)

        return logits
