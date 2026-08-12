import torch

import torch.nn as nn

from .magif import DualMAGIF

from .decoder import PairDecoder, PairDecoderWithProb

from typing import Tuple, Optional


class BaselineModel(nn.Module):
    def __init__(
        self,
        lnc_kmer2vec_dim: int = 256,
        lnc_pseknc_dim: int = 154,
        drug_maccs_dim: int = 166,
        drug_graph_dim: int = 128,
        hidden_dim: int = 128,
        feat_dim: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
        decoder_num_layers: int = 2,
    ):

        super().__init__()

        self.lnc_kmer2vec_dim = lnc_kmer2vec_dim

        self.lnc_pseknc_dim = lnc_pseknc_dim

        self.drug_maccs_dim = drug_maccs_dim

        self.drug_graph_dim = drug_graph_dim

        self.hidden_dim = hidden_dim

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

        self.decoder = PairDecoder(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            num_layers=decoder_num_layers,
        )

    def forward(
        self,
        lnc_kmer2vec: torch.Tensor,
        lnc_pseknc: torch.Tensor,
        drug_maccs: torch.Tensor,
        drug_graph: torch.Tensor,
    ) -> torch.Tensor:

        lnc_fused, drug_fused = self.dual_magif(
            lnc_kmer2vec, lnc_pseknc, drug_maccs, drug_graph
        )

        logits = self.decoder(lnc_fused, drug_fused)

        return logits

    def get_fused_features(
        self,
        lnc_kmer2vec: torch.Tensor,
        lnc_pseknc: torch.Tensor,
        drug_maccs: torch.Tensor,
        drug_graph: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        lnc_fused, drug_fused = self.dual_magif(
            lnc_kmer2vec, lnc_pseknc, drug_maccs, drug_graph
        )

        return lnc_fused, drug_fused


class BaselineModelWithProb(nn.Module):
    def __init__(
        self,
        lnc_kmer2vec_dim: int = 256,
        lnc_pseknc_dim: int = 154,
        drug_maccs_dim: int = 166,
        drug_graph_dim: int = 128,
        hidden_dim: int = 128,
        feat_dim: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
        decoder_num_layers: int = 2,
    ):

        super().__init__()

        self.model = BaselineModel(
            lnc_kmer2vec_dim=lnc_kmer2vec_dim,
            lnc_pseknc_dim=lnc_pseknc_dim,
            drug_maccs_dim=drug_maccs_dim,
            drug_graph_dim=drug_graph_dim,
            hidden_dim=hidden_dim,
            feat_dim=feat_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=use_batch_norm,
            decoder_num_layers=decoder_num_layers,
        )

    def forward(
        self,
        lnc_kmer2vec: torch.Tensor,
        lnc_pseknc: torch.Tensor,
        drug_maccs: torch.Tensor,
        drug_graph: torch.Tensor,
    ) -> torch.Tensor:

        logits = self.model(lnc_kmer2vec, lnc_pseknc, drug_maccs, drug_graph)

        prob = torch.sigmoid(logits)

        return prob

    def get_fused_features(
        self,
        lnc_kmer2vec: torch.Tensor,
        lnc_pseknc: torch.Tensor,
        drug_maccs: torch.Tensor,
        drug_graph: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        return self.model.get_fused_features(
            lnc_kmer2vec, lnc_pseknc, drug_maccs, drug_graph
        )
