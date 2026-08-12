import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class BipartiteHeteroGAT(nn.Module):
    """
    二部异质图 GAT。

    关键设计：
    - 两类节点（lncRNA / drug）使用类型专属的 Q/K/V 投影，不共享参数
    - 支持双向跨类型聚合：lncRNA <- drug  AND  drug <- lncRNA
    - 注意力只在训练边上计算，邻居集合来自二部图边索引
    - 多头注意力，输出维度保持 feat_dim
    - 残差 + LayerNorm

    输入：
        lnc_emb:    (N_lnc, feat_dim)  GCN 后的 lncRNA 节点表示
        drug_emb:   (N_drug, feat_dim) GCN 后的 drug 节点表示
        edge_index: (2, E)             训练边索引，行 0 为 lncRNA idx，行 1 为 drug idx

    输出：
        z_lnc:  (N_lnc, feat_dim)  更新后的 lncRNA 节点表示
        z_drug: (N_drug, feat_dim) 更新后的 drug 节点表示
    """

    def __init__(
        self,
        feat_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        activation: str = 'relu',
    ):
        """
        Args:
            feat_dim:  输入 / 输出特征维度（必须能被 num_heads 整除）
            num_heads: 注意力头数
            dropout:   attention dropout
            activation: 激活函数
        """
        super().__init__()
        assert feat_dim % num_heads == 0, (
            f"feat_dim ({feat_dim}) 必须能被 num_heads ({num_heads}) 整除"
        )

        self.feat_dim  = feat_dim
        self.num_heads = num_heads
        self.head_dim  = feat_dim // num_heads
        self.dropout   = dropout

        # -------- lncRNA 侧：类型专属 Q / K / V --------
        # lncRNA 作为 query，drug 作为 key/value（lncRNA <- drug 方向）
        self.lnc_Q = nn.Linear(feat_dim, feat_dim, bias=False)  # query for lnc
        self.drug_K = nn.Linear(feat_dim, feat_dim, bias=False) # key   from drug
        self.drug_V = nn.Linear(feat_dim, feat_dim, bias=False) # value from drug

        # -------- drug 侧：类型专属 Q / K / V --------
        # drug 作为 query，lncRNA 作为 key/value（drug <- lncRNA 方向）
        self.drug_Q = nn.Linear(feat_dim, feat_dim, bias=False)  # query for drug
        self.lnc_K  = nn.Linear(feat_dim, feat_dim, bias=False)  # key   from lnc
        self.lnc_V  = nn.Linear(feat_dim, feat_dim, bias=False)  # value from lnc

        # -------- 输出投影（multi-head concat -> feat_dim）--------
        self.lnc_out_proj  = nn.Linear(feat_dim, feat_dim)
        self.drug_out_proj = nn.Linear(feat_dim, feat_dim)

        # -------- 残差归一化 --------
        self.lnc_norm  = nn.LayerNorm(feat_dim)
        self.drug_norm = nn.LayerNorm(feat_dim)

        # -------- Dropout --------
        self.attn_drop = nn.Dropout(dropout)

        # -------- 激活函数 --------
        if activation == 'relu':
            self.act = nn.ReLU()
        elif activation == 'elu':
            self.act = nn.ELU()
        elif activation == 'gelu':
            self.act = nn.GELU()
        else:
            raise ValueError(f"未知激活函数：{activation}")

    # ------------------------------------------------------------------
    # 内部工具：稀疏注意力聚合
    # ------------------------------------------------------------------
    def _sparse_attn_aggregate(
        self,
        query: torch.Tensor,    # (N_query, H, head_dim)
        key:   torch.Tensor,    # (N_key,   H, head_dim)
        value: torch.Tensor,    # (N_key,   H, head_dim)
        query_idx: torch.Tensor,  # (E,) 每条边的 query 节点 idx
        key_idx:   torch.Tensor,  # (E,) 每条边的 key   节点 idx
        n_query:   int,
    ) -> torch.Tensor:
        """
        稀疏多头注意力聚合。

        对每个 query 节点，只在其邻居（key_idx 对应的边）上计算注意力，
        聚合 value，返回 (N_query, H, head_dim)。

        实现策略：
          1. 按边计算 attention score = Q_i · K_j / sqrt(head_dim)
          2. 对同一 query_i 的所有边做 softmax
          3. 用 softmax 权重加权 value，scatter 到 query 节点
        """
        E = query_idx.shape[0]
        H = self.num_heads
        d = self.head_dim
        scale = d ** -0.5

        # 取出每条边对应的 Q / K / V
        q_e = query[query_idx]  # (E, H, d)
        k_e = key[key_idx]      # (E, H, d)
        v_e = value[key_idx]    # (E, H, d)

        # attention score：点积
        # (E, H, d) * (E, H, d) -> sum over d -> (E, H)
        attn_score = (q_e * k_e).sum(dim=-1) * scale  # (E, H)

        # 对同一 query 节点的边做 softmax（稀疏 softmax）
        # 先对每条边取 exp，再按 query_idx scatter_sum 得到分母
        attn_exp = torch.exp(
            attn_score - attn_score.max()  # 数值稳定
        )  # (E, H)
        # 分母：对每个 query 节点求和
        denom = torch.zeros(n_query, H, device=query.device, dtype=query.dtype)
        denom.scatter_add_(
            0,
            query_idx.unsqueeze(1).expand(E, H),  # (E, H)
            attn_exp
        )  # (N_query, H)
        denom = denom[query_idx] + 1e-9  # (E, H)，取回每条边的分母

        attn_w = attn_exp / denom  # (E, H)
        attn_w = self.attn_drop(attn_w)

        # 加权 value 并 scatter 聚合
        # attn_w: (E, H) -> (E, H, 1) ; v_e: (E, H, d)
        weighted_v = attn_w.unsqueeze(-1) * v_e  # (E, H, d)

        agg = torch.zeros(n_query, H, d, device=query.device, dtype=query.dtype)
        idx_expand = query_idx.unsqueeze(1).unsqueeze(2).expand(E, H, d)  # (E,H,d)
        agg.scatter_add_(0, idx_expand, weighted_v)  # (N_query, H, d)

        return agg  # (N_query, H, d)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        lnc_emb:    torch.Tensor,  # (N_lnc, feat_dim)
        drug_emb:   torch.Tensor,  # (N_drug, feat_dim)
        edge_index: torch.Tensor,  # (2, E)  row0=lnc_idx, row1=drug_idx
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播。

        Args:
            lnc_emb:    (N_lnc,  feat_dim)  GCN 后 lncRNA 节点表示
            drug_emb:   (N_drug, feat_dim)  GCN 后 drug   节点表示
            edge_index: (2, E)              训练边；row0=lncRNA idx，row1=drug idx

        Returns:
            z_lnc:  (N_lnc,  feat_dim)
            z_drug: (N_drug, feat_dim)
        """
        N_lnc  = lnc_emb.shape[0]
        N_drug = drug_emb.shape[0]
        H = self.num_heads
        d = self.head_dim

        lnc_idx_e  = edge_index[0]  # (E,)
        drug_idx_e = edge_index[1]  # (E,)

        # ======================================================
        # 方向 1：lncRNA <- drug
        #   query = lncRNA，key/value = drug（只在训练边上）
        # ======================================================
        # Q/K/V 投影 -> reshape 为多头
        Q_lnc  = self.lnc_Q(lnc_emb).view(N_lnc,  H, d)   # (N_lnc,  H, d)
        K_drug = self.drug_K(drug_emb).view(N_drug, H, d)  # (N_drug, H, d)
        V_drug = self.drug_V(drug_emb).view(N_drug, H, d)  # (N_drug, H, d)

        agg_lnc = self._sparse_attn_aggregate(
            query=Q_lnc,
            key=K_drug,
            value=V_drug,
            query_idx=lnc_idx_e,
            key_idx=drug_idx_e,
            n_query=N_lnc,
        )  # (N_lnc, H, d)

        # 多头 concat -> (N_lnc, feat_dim)
        agg_lnc = agg_lnc.reshape(N_lnc, H * d)
        msg_lnc = self.act(self.lnc_out_proj(agg_lnc))   # (N_lnc, feat_dim)

        # 残差 + LayerNorm
        z_lnc = self.lnc_norm(lnc_emb + msg_lnc)         # (N_lnc, feat_dim)

        # ======================================================
        # 方向 2：drug <- lncRNA
        #   query = drug，key/value = lncRNA（只在训练边上）
        # ======================================================
        Q_drug = self.drug_Q(drug_emb).view(N_drug, H, d)  # (N_drug, H, d)
        K_lnc  = self.lnc_K(lnc_emb).view(N_lnc,   H, d)  # (N_lnc,  H, d)
        V_lnc  = self.lnc_V(lnc_emb).view(N_lnc,   H, d)  # (N_lnc,  H, d)

        agg_drug = self._sparse_attn_aggregate(
            query=Q_drug,
            key=K_lnc,
            value=V_lnc,
            query_idx=drug_idx_e,
            key_idx=lnc_idx_e,
            n_query=N_drug,
        )  # (N_drug, H, d)

        agg_drug = agg_drug.reshape(N_drug, H * d)
        msg_drug = self.act(self.drug_out_proj(agg_drug))  # (N_drug, feat_dim)

        # 残差 + LayerNorm
        z_drug = self.drug_norm(drug_emb + msg_drug)       # (N_drug, feat_dim)

        return z_lnc, z_drug

