import torch

import torch.nn as nn

from typing import Tuple


from .magif import DualMAGIF

from .gcn import DualGCN

from .hetero_gat import BipartiteHeteroGAT

from .decoder import PairDecoder


class FullModel(nn.Module):
    def __init__(
        self,
        lnc_kmer2vec_dim: int = 256,
        lnc_pseknc_dim: int = 154,
        drug_maccs_dim: int = 166,
        drug_graph_dim: int = 128,
        hidden_dim: int = 128,
        feat_dim: int = 128,
        gcn_num_layers: int = 2,
        gat_num_heads: int = 4,
        dropout: float = 0.1,
        gat_dropout: float = 0.1,
        activation: str = "relu",
        use_residual: bool = False,
        decoder_num_layers: int = 2,
        stable_attention: bool = False,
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
            use_batch_norm=True,
        )

        self.dual_gcn = DualGCN(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            out_dim=feat_dim,
            num_layers=gcn_num_layers,
            dropout=dropout,
            activation=activation,
            use_batch_norm=True,
            use_residual=use_residual,
        )

        self.hetero_gat = BipartiteHeteroGAT(
            feat_dim=feat_dim,
            num_heads=gat_num_heads,
            stable_attention=stable_attention,
            dropout=gat_dropout,
            activation=activation,
        )

        self.decoder = PairDecoder(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=True,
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
        train_edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        lnc_fused, drug_fused = self.dual_magif(
            lnc_kmer2vec_all, lnc_pseknc_all, drug_maccs_all, drug_graph_all,
        )

        H_lnc, H_drug = self.dual_gcn(lnc_fused, lnc_adj, drug_fused, drug_adj,)

        z_lnc, z_drug = self.hetero_gat(
            lnc_emb=H_lnc, drug_emb=H_drug, edge_index=train_edge_index,
        )

        return z_lnc, z_drug

    def forward(
        self,
        lnc_kmer2vec_all: torch.Tensor,
        lnc_pseknc_all: torch.Tensor,
        drug_maccs_all: torch.Tensor,
        drug_graph_all: torch.Tensor,
        lnc_adj: torch.Tensor,
        drug_adj: torch.Tensor,
        train_edge_index: torch.Tensor,
        lnc_idx: torch.Tensor,
        drug_idx: torch.Tensor,
    ) -> torch.Tensor:

        z_lnc, z_drug = self.encode(
            lnc_kmer2vec_all,
            lnc_pseknc_all,
            drug_maccs_all,
            drug_graph_all,
            lnc_adj,
            drug_adj,
            train_edge_index,
        )

        lnc_batch = z_lnc[lnc_idx]

        drug_batch = z_drug[drug_idx]

        logits = self.decoder(lnc_batch, drug_batch)

        return logits
