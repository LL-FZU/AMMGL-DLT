import torch
import torch.nn as nn
from typing import Tuple

from .magif import DualMAGIF
from .hetero_gat import BipartiteHeteroGAT
from .decoder import PairDecoder


class GATOnlyModel(nn.Module):
    """
    GAT-only 模型：
      离线特征 -> MAGIF -> 二部异质图GAT -> Decoder

    与 FullModel 的区别：不包含同质图 GCN 分支。
    """

    def __init__(
        self,
        lnc_kmer2vec_dim: int = 256,
        lnc_pseknc_dim: int = 154,
        drug_maccs_dim: int = 166,
        drug_graph_dim: int = 128,
        hidden_dim: int = 128,
        feat_dim: int = 128,
        gat_num_heads: int = 4,
        dropout: float = 0.1,
        gat_dropout: float = 0.1,
        activation: str = 'relu',
        decoder_num_layers: int = 2,
    ):
        super().__init__()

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

        self.hetero_gat = BipartiteHeteroGAT(
            feat_dim=feat_dim,
            num_heads=gat_num_heads,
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
        train_edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lnc_fused, drug_fused = self.dual_magif(
            lnc_kmer2vec_all, lnc_pseknc_all,
            drug_maccs_all, drug_graph_all,
        )

        z_lnc, z_drug = self.hetero_gat(
            lnc_emb=lnc_fused,
            drug_emb=drug_fused,
            edge_index=train_edge_index,
        )
        return z_lnc, z_drug

    def forward(
        self,
        lnc_kmer2vec_all: torch.Tensor,
        lnc_pseknc_all: torch.Tensor,
        drug_maccs_all: torch.Tensor,
        drug_graph_all: torch.Tensor,
        train_edge_index: torch.Tensor,
        lnc_idx: torch.Tensor,
        drug_idx: torch.Tensor,
    ) -> torch.Tensor:
        z_lnc, z_drug = self.encode(
            lnc_kmer2vec_all, lnc_pseknc_all,
            drug_maccs_all, drug_graph_all,
            train_edge_index,
        )

        lnc_batch = z_lnc[lnc_idx]
        drug_batch = z_drug[drug_idx]
        logits = self.decoder(lnc_batch, drug_batch)
        return logits

