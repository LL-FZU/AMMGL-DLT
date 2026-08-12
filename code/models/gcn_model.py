import torch

import torch.nn as nn

from .magif import DualMAGIF

from .gcn import DualGCN

from .decoder import PairDecoder

from typing import Tuple


class GCNModel(nn.Module):
    def __init__(
        self,
        lnc_kmer2vec_dim: int = 256,
        lnc_pseknc_dim: int = 154,
        drug_maccs_dim: int = 166,
        drug_graph_dim: int = 128,
        hidden_dim: int = 128,
        feat_dim: int = 128,
        gcn_num_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
        use_residual: bool = False,
        decoder_num_layers: int = 2,
    ):

        super().__init__()

        self.feat_dim = feat_dim

        self.dual_magif = DualMAGIF(
            lnc_in_dim1=lnc_kmer2vec_dim,
            lnc_in_dim2=lnc_pseknc_dim,
            drug_in_dim1=drug_maccs_dim,
            drug_in_dim2=drug_graph_dim,
            hidden_dim=hidden_dim,
            out_dim=feat_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
        )

        self.dual_gcn = DualGCN(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            out_dim=feat_dim,
            num_layers=gcn_num_layers,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            use_residual=use_residual,
        )

        self.decoder = PairDecoder(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            num_layers=decoder_num_layers,
        )

    def encode(
        self,
        lnc_kmer2vec_all: torch.Tensor,
        lnc_pseknc_all: torch.Tensor,
        drug_maccs_all: torch.Tensor,
        drug_graph_all: torch.Tensor,
        lnc_adj: torch.Tensor,
        drug_adj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        lnc_fused, drug_fused = self.dual_magif(
            lnc_kmer2vec_all, lnc_pseknc_all, drug_maccs_all, drug_graph_all
        )

        lnc_emb, drug_emb = self.dual_gcn(lnc_fused, lnc_adj, drug_fused, drug_adj)

        return lnc_emb, drug_emb

    def forward(
        self,
        lnc_kmer2vec_all: torch.Tensor,
        lnc_pseknc_all: torch.Tensor,
        drug_maccs_all: torch.Tensor,
        drug_graph_all: torch.Tensor,
        lnc_adj: torch.Tensor,
        drug_adj: torch.Tensor,
        lnc_idx: torch.Tensor,
        drug_idx: torch.Tensor,
    ) -> torch.Tensor:

        lnc_emb, drug_emb = self.encode(
            lnc_kmer2vec_all,
            lnc_pseknc_all,
            drug_maccs_all,
            drug_graph_all,
            lnc_adj,
            drug_adj,
        )

        lnc_batch = lnc_emb[lnc_idx]

        drug_batch = drug_emb[drug_idx]

        logits = self.decoder(lnc_batch, drug_batch)

        return logits


class GCNModelWithProb(nn.Module):
    def __init__(self, **kwargs):

        super().__init__()

        self.model = GCNModel(**kwargs)

    def encode(self, *args, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:

        return self.model.encode(*args, **kwargs)

    def forward(self, *args, **kwargs) -> torch.Tensor:

        logits = self.model(*args, **kwargs)

        return torch.sigmoid(logits)
