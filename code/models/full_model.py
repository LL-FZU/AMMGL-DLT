import torch
import torch.nn as nn
from typing import Tuple

from .magif import DualMAGIF
from .gcn import DualGCN
from .hetero_gat import BipartiteHeteroGAT
from .decoder import PairDecoder


class FullModel(nn.Module):
    """
    完整主模型：
      离线特征 -> MAGIF -> 同质图GCN -> 二部异质图GAT -> Decoder

    数据流（全在节点级，直到 Decoder 才切换到 pair 级）：
      Step 1. lncRNA 两路特征 (N_lnc, *) + drug 两路特征 (N_drug, *)
              -> DualMAGIF
              -> lnc_fused (N_lnc, 128), drug_fused (N_drug, 128)

      Step 2. lnc_fused + lnc_adj (N_lnc, N_lnc)
              drug_fused + drug_adj (N_drug, N_drug)
              -> DualGCN
              -> H_lnc (N_lnc, 128), H_drug (N_drug, 128)

      Step 3. H_lnc + H_drug + train_edge_index (2, E_train)
              -> BipartiteHeteroGAT
              -> Z_lnc (N_lnc, 128), Z_drug (N_drug, 128)

      Step 4. Z_lnc[lnc_idx], Z_drug[drug_idx]  # (batch_size, 128)
              -> PairDecoder
              -> logits (batch_size,)

    forward() 签名：
        lnc_kmer2vec_all, lnc_pseknc_all,       # 全量特征
        drug_maccs_all, drug_graph_all,
        lnc_adj, drug_adj,                       # 同质图邻接矩阵
        train_edge_index,                        # 训练边二部图 (2, E_train)
        lnc_idx, drug_idx                        # batch 边索引
    """

    def __init__(
        self,
        lnc_kmer2vec_dim: int = 256,
        lnc_pseknc_dim:   int = 154,
        drug_maccs_dim:   int = 166,
        drug_graph_dim:   int = 128,
        hidden_dim:       int = 128,
        feat_dim:         int = 128,
        gcn_num_layers:   int = 2,
        gat_num_heads:    int = 4,
        dropout:          float = 0.1,
        gat_dropout:      float = 0.1,
        activation:       str = 'relu',
        use_residual:     bool = False,
        decoder_num_layers: int = 2,
    ):
        """
        Args:
            lnc_kmer2vec_dim: lncRNA kmer2vec 输入维度
            lnc_pseknc_dim:   lncRNA PseKNC 输入维度
            drug_maccs_dim:   drug MACCS 输入维度
            drug_graph_dim:   drug graph embedding 输入维度
            hidden_dim:       MAGIF/GCN 隐层维度
            feat_dim:         统一节点表示维度（128）
            gcn_num_layers:   同质图 GCN 层数
            gat_num_heads:    异质图 GAT 注意力头数
            dropout:          MAGIF/GCN dropout
            gat_dropout:      GAT attention dropout
            activation:       激活函数
            use_residual:     GCN 是否使用残差
            decoder_num_layers: Decoder MLP 层数
        """
        super().__init__()

        self.feat_dim = feat_dim

        # ---------- MAGIF（全图节点级，使用 LayerNorm via use_batch_norm=True）----------
        self.dual_magif = DualMAGIF(
            lnc_in_dim1=lnc_kmer2vec_dim,
            lnc_in_dim2=lnc_pseknc_dim,
            drug_in_dim1=drug_maccs_dim,
            drug_in_dim2=drug_graph_dim,
            hidden_dim=hidden_dim,
            out_dim=feat_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=True,   # magif.py 中已改为 LayerNorm，全图安全
        )

        # ---------- 同质图 GCN（全图节点级）----------
        self.dual_gcn = DualGCN(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            out_dim=feat_dim,
            num_layers=gcn_num_layers,
            dropout=dropout,
            activation=activation,
            use_batch_norm=True,   # gcn.py 中已改为 LayerNorm，全图安全
            use_residual=use_residual,
        )

        # ---------- 二部异质图 GAT（全图节点级，训练边上）----------
        self.hetero_gat = BipartiteHeteroGAT(
            feat_dim=feat_dim,
            num_heads=gat_num_heads,
            dropout=gat_dropout,
            activation=activation,
        )

        # ---------- Pair Decoder（batch 边对级）----------
        self.decoder = PairDecoder(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation=activation,
            use_batch_norm=True,   # Decoder 接收正常 batch，BN 正常
            num_layers=decoder_num_layers,
        )

    def encode(
        self,
        lnc_kmer2vec_all: torch.Tensor,  # (N_lnc, 256)
        lnc_pseknc_all:   torch.Tensor,  # (N_lnc, 154)
        drug_maccs_all:   torch.Tensor,  # (N_drug, 166)
        drug_graph_all:   torch.Tensor,  # (N_drug, 128)
        lnc_adj:          torch.Tensor,  # (N_lnc, N_lnc)
        drug_adj:         torch.Tensor,  # (N_drug, N_drug)
        train_edge_index: torch.Tensor,  # (2, E_train)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        全图编码：MAGIF -> GCN -> HeteroGAT。

        Returns:
            z_lnc:  (N_lnc,  128)
            z_drug: (N_drug, 128)
        """
        # Step 1: MAGIF
        lnc_fused, drug_fused = self.dual_magif(
            lnc_kmer2vec_all, lnc_pseknc_all,
            drug_maccs_all,   drug_graph_all,
        )  # (N_lnc, 128), (N_drug, 128)

        # Step 2: 同质图 GCN
        H_lnc, H_drug = self.dual_gcn(
            lnc_fused, lnc_adj,
            drug_fused, drug_adj,
        )  # (N_lnc, 128), (N_drug, 128)

        # Step 3: 二部异质图 GAT（只在训练边上传播）
        z_lnc, z_drug = self.hetero_gat(
            lnc_emb=H_lnc,
            drug_emb=H_drug,
            edge_index=train_edge_index,
        )  # (N_lnc, 128), (N_drug, 128)

        return z_lnc, z_drug

    def forward(
        self,
        lnc_kmer2vec_all: torch.Tensor,  # (N_lnc, 256)
        lnc_pseknc_all:   torch.Tensor,  # (N_lnc, 154)
        drug_maccs_all:   torch.Tensor,  # (N_drug, 166)
        drug_graph_all:   torch.Tensor,  # (N_drug, 128)
        lnc_adj:          torch.Tensor,  # (N_lnc, N_lnc)
        drug_adj:         torch.Tensor,  # (N_drug, N_drug)
        train_edge_index: torch.Tensor,  # (2, E_train)  训练边二部图
        lnc_idx:          torch.Tensor,  # (batch_size,) 当前 batch 边的 lncRNA 节点索引
        drug_idx:         torch.Tensor,  # (batch_size,) 当前 batch 边的 drug 节点索引
    ) -> torch.Tensor:
        """
        前向传播。

        Returns:
            logits: (batch_size,)
        """
        # 全图编码
        z_lnc, z_drug = self.encode(
            lnc_kmer2vec_all, lnc_pseknc_all,
            drug_maccs_all,   drug_graph_all,
            lnc_adj, drug_adj,
            train_edge_index,
        )  # (N_lnc, 128), (N_drug, 128)

        # 取出 batch 对应节点（切换到 pair 级）
        lnc_batch  = z_lnc[lnc_idx]   # (batch_size, 128)
        drug_batch = z_drug[drug_idx]  # (batch_size, 128)

        # Decoder
        logits = self.decoder(lnc_batch, drug_batch)  # (batch_size,)
        return logits

