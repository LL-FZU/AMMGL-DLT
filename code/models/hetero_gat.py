import torch

import torch.nn as nn

import torch.nn.functional as F

from typing import Tuple


class BipartiteHeteroGAT(nn.Module):
    def __init__(
        self,
        feat_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        activation: str = "relu",
        stable_attention: bool = False,
    ):

        super().__init__()

        assert (
            feat_dim % num_heads == 0
        ), f"feat_dim ({feat_dim}) 必须能被 num_heads ({num_heads}) 整除"

        self.stable_attention = stable_attention
        self.feat_dim = feat_dim

        self.num_heads = num_heads

        self.head_dim = feat_dim // num_heads

        self.dropout = dropout

        self.lnc_Q = nn.Linear(feat_dim, feat_dim, bias=False)

        self.drug_K = nn.Linear(feat_dim, feat_dim, bias=False)

        self.drug_V = nn.Linear(feat_dim, feat_dim, bias=False)

        self.drug_Q = nn.Linear(feat_dim, feat_dim, bias=False)

        self.lnc_K = nn.Linear(feat_dim, feat_dim, bias=False)

        self.lnc_V = nn.Linear(feat_dim, feat_dim, bias=False)

        self.lnc_out_proj = nn.Linear(feat_dim, feat_dim)

        self.drug_out_proj = nn.Linear(feat_dim, feat_dim)

        self.lnc_norm = nn.LayerNorm(feat_dim)

        self.drug_norm = nn.LayerNorm(feat_dim)

        self.attn_drop = nn.Dropout(dropout)

        if activation == "relu":

            self.act = nn.ReLU()

        elif activation == "elu":

            self.act = nn.ELU()

        elif activation == "gelu":

            self.act = nn.GELU()

        else:

            raise ValueError(f"未知激活函数：{activation}")

    def _sparse_attn_aggregate(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_idx: torch.Tensor,
        key_idx: torch.Tensor,
        n_query: int,
    ) -> torch.Tensor:

        E = query_idx.shape[0]

        H = self.num_heads

        d = self.head_dim

        scale = d ** -0.5

        q_e = query[query_idx]

        k_e = key[key_idx]

        v_e = value[key_idx]

        attn_score = (q_e * k_e).sum(dim=-1) * scale

        idx = query_idx[:, None].expand(E, H)
        denom = query.new_zeros((n_query, H))
        if self.stable_attention:
            # Each node/head has its own softmax, including very small logits.
            maxima = torch.full_like(denom, -torch.inf)
            maxima.scatter_reduce_(0, idx, attn_score.detach(), reduce="amax")
            attn_exp = torch.exp(attn_score - maxima[query_idx])
            denom.scatter_add_(0, idx, attn_exp)
            attn_w = attn_exp / denom[query_idx]
        else:
            # Preserve the exact numerical behavior of earlier checkpoints.
            attn_exp = torch.exp(attn_score - attn_score.max())
            denom.scatter_add_(0, idx, attn_exp)
            attn_w = attn_exp / (denom[query_idx] + 1e-9)

        attn_w = self.attn_drop(attn_w)

        weighted_v = attn_w.unsqueeze(-1) * v_e

        agg = torch.zeros(n_query, H, d, device=query.device, dtype=query.dtype)

        idx_expand = query_idx.unsqueeze(1).unsqueeze(2).expand(E, H, d)

        agg.scatter_add_(0, idx_expand, weighted_v)

        return agg

    def forward(
        self, lnc_emb: torch.Tensor, drug_emb: torch.Tensor, edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        N_lnc = lnc_emb.shape[0]

        N_drug = drug_emb.shape[0]

        H = self.num_heads

        d = self.head_dim

        lnc_idx_e = edge_index[0]

        drug_idx_e = edge_index[1]

        Q_lnc = self.lnc_Q(lnc_emb).view(N_lnc, H, d)

        K_drug = self.drug_K(drug_emb).view(N_drug, H, d)

        V_drug = self.drug_V(drug_emb).view(N_drug, H, d)

        agg_lnc = self._sparse_attn_aggregate(
            query=Q_lnc,
            key=K_drug,
            value=V_drug,
            query_idx=lnc_idx_e,
            key_idx=drug_idx_e,
            n_query=N_lnc,
        )

        agg_lnc = agg_lnc.reshape(N_lnc, H * d)

        msg_lnc = self.act(self.lnc_out_proj(agg_lnc))

        if self.stable_attention:
            active = torch.zeros(N_lnc, dtype=torch.bool, device=edge_index.device)
            active.index_fill_(0, lnc_idx_e, True)
            msg_lnc = msg_lnc * active[:, None]
        z_lnc = self.lnc_norm(lnc_emb + msg_lnc)

        Q_drug = self.drug_Q(drug_emb).view(N_drug, H, d)

        K_lnc = self.lnc_K(lnc_emb).view(N_lnc, H, d)

        V_lnc = self.lnc_V(lnc_emb).view(N_lnc, H, d)

        agg_drug = self._sparse_attn_aggregate(
            query=Q_drug,
            key=K_lnc,
            value=V_lnc,
            query_idx=drug_idx_e,
            key_idx=lnc_idx_e,
            n_query=N_drug,
        )

        agg_drug = agg_drug.reshape(N_drug, H * d)

        msg_drug = self.act(self.drug_out_proj(agg_drug))

        if self.stable_attention:
            active = torch.zeros(N_drug, dtype=torch.bool, device=edge_index.device)
            active.index_fill_(0, drug_idx_e, True)
            msg_drug = msg_drug * active[:, None]
        z_drug = self.drug_norm(drug_emb + msg_drug)

        return z_lnc, z_drug
