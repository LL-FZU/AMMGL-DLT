import os

import sys

import re

import argparse

import numpy as np

import pandas as pd

import torch


sys.path.insert(0, os.path.dirname(__file__))


from config import Config

from data.dataset import LncDrugDataset

from data.graph_builder import GraphBuilder
from data.propagation import context_inputs

from models.full_model import FullModel


def load_model(ckpt_path: str, device: torch.device) -> tuple:

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    if ckpt.get("model_type", "full") != "full" or not all(ckpt.get("feature_mask", {}).values()):
        raise ValueError("Candidate ranking requires a full-model checkpoint with all views")
    params = dict(ckpt["model_cfg"])
    state = ckpt["model_state"]
    legacy = "protocol" not in ckpt
    if legacy:
        # Both legacy depth settings ran layer2. For depth 1 it had no activation or norm.
        legacy_one = params["gcn_num_layers"] == 1
        params["gcn_num_layers"] = 2
        def rename(match):
            group = "layers" if match[1] == "layer" else "norms"
            return f".{group}.{int(match[2]) - 1}."
        state = {re.sub(r"\.(layer|bn)([12])\.", rename, k) if k.startswith("dual_gcn.")
                 else k: v for k, v in state.items()}
    model = FullModel(**params).to(device)
    if legacy and legacy_one:
        for branch in (model.dual_gcn.lnc_gcn, model.dual_gcn.drug_gcn):
            branch.layers[1].activation = None
            branch.norms[1] = torch.nn.Identity()
    # Historical checkpoints used only the product and absolute difference.
    # Zero columns make the new direct-view inputs inert for those weights.
    for name in ("lnc_magif", "drug_magif"):
        key = f"dual_magif.{name}.fusion_mlp.0.weight"
        weight = state[key]
        if weight.shape[1] == 2 * weight.shape[0]:
            state[key] = torch.cat([torch.zeros_like(weight), weight], dim=1)
    model.load_state_dict(state)
    model.eval()

    return model, ckpt["best_t"], ckpt


def select_fold(model_dir: str, fold_arg: str) -> str:

    ckpt_files = sorted(
        [
            f
            for f in os.listdir(model_dir)
            if f.startswith("model_fold") and f.endswith(".pt")
        ]
    )

    if not ckpt_files:

        raise FileNotFoundError(f"{model_dir} 中未找到模型权重文件")

    if fold_arg == "best":

        best_file, best_auc = None, -1.0

        for f in ckpt_files:

            ckpt = torch.load(os.path.join(model_dir, f), map_location="cpu", weights_only=True)

            auc = ckpt.get("val_auc", 0.0)

            if auc > best_auc:

                best_auc, best_file = auc, f

        print(f"[Fold] 选用验证集AUC最高折：{best_file}  (val_auc={best_auc:.4f})")

        return os.path.join(model_dir, best_file)

    else:

        fname = f"model_fold{int(fold_arg)}.pt"

        path = os.path.join(model_dir, fname)

        if not os.path.exists(path):

            raise FileNotFoundError(f"未找到：{path}")

        return path


@torch.no_grad()
def predict_all(
    model,
    lnc_k,
    lnc_p,
    drg_m,
    drg_g,
    lnc_adj,
    drug_adj,
    train_ei,
    device,
    batch_size=512,
) -> np.ndarray:

    N_lnc = lnc_k.shape[0]

    N_drug = drg_m.shape[0]

    lnc_idx_all = np.repeat(np.arange(N_lnc), N_drug)

    drug_idx_all = np.tile(np.arange(N_drug), N_lnc)

    scores = np.zeros(N_lnc * N_drug, dtype=np.float32)

    z_lnc, z_drug = model.encode(lnc_k, lnc_p, drg_m, drg_g, lnc_adj, drug_adj, train_ei)
    for start in range(0, len(lnc_idx_all), batch_size):

        end = min(start + batch_size, len(lnc_idx_all))

        li = torch.from_numpy(lnc_idx_all[start:end]).long().to(device)

        di = torch.from_numpy(drug_idx_all[start:end]).long().to(device)

        logits = model.decoder(z_lnc[li], z_drug[di])

        scores[start:end] = torch.sigmoid(logits).cpu().numpy()

    return scores.reshape(N_lnc, N_drug)


def main():

    parser = argparse.ArgumentParser(description="全量预测脚本（案例研究）")

    parser.add_argument(
        "--model_dir", required=True, help="train_gcn.py 的输出目录，含 model_fold*.pt"
    )

    parser.add_argument("--output_dir", default="./results/predictions")

    parser.add_argument("--device", default="cuda")

    parser.add_argument(
        "--fold", default="best", help="使用哪折模型：best / 0 / 1 / 2 / 3 / 4"
    )

    parser.add_argument("--top_k", type=int, default=20, help="每个 lncRNA 输出 Top-K 未知预测")

    parser.add_argument("--config", help="Optional data path overrides")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"[Device] {device}")

    cfg = Config.load(args.config) if args.config else Config()

    print("[Data] 加载特征...")

    dataset = LncDrugDataset(
        lnc_kmer2vec_dir=cfg.data.lnc_kmer2vec_dir,
        lnc_pseknc_dir=cfg.data.lnc_pseknc_dir,
        drug_maccs_dir=cfg.data.drug_maccs_dir,
        drug_graph_dir=cfg.data.drug_graph_dir,
        association_matrix_path=cfg.data.association_matrix_path,
        verbose=False,
    )

    lnc_kmer2vec, lnc_pseknc = dataset.get_lnc_features()

    drug_maccs, drug_graph = dataset.get_drug_features()

    assoc = dataset.get_association_matrix()

    lnc_ids, drug_ids = dataset.get_ids()

    print(
        f"[Data] lncRNA={len(lnc_ids)}, drug={len(drug_ids)}, "
        f"已知关联={int(assoc.sum())}"
    )

    ckpt_path = select_fold(args.model_dir, args.fold)

    model, best_t, ckpt_meta = load_model(ckpt_path, device)

    print(f"[Model] 已加载：{ckpt_path}")

    print(f"[Model] 最优阈值 t*={best_t:.2f}, " f'test_metrics={ckpt_meta["test_metrics"]}')

    builder = GraphBuilder(
        gip_gamma=ckpt_meta.get("graph_cfg", {}).get("gip_gamma", cfg.graph.gip_gamma),
        similarity_threshold=ckpt_meta.get("graph_cfg", {}).get("similarity_threshold", cfg.graph.similarity_threshold),
        neg_sample_ratio=cfg.graph.neg_sample_ratio,
        n_splits=cfg.kfold.n_splits,
        verbose=False,
    )

    mode = ckpt_meta.get("graph_cfg", {}).get("propagation", "legacy")
    if mode in ("masked", "supported"):
        matrix = torch.as_tensor(assoc, dtype=torch.float32, device=device)
        lnc_adj, drug_adj, train_ei = context_inputs(
            matrix, "full", builder.gip_builder.gamma, builder.similarity_threshold
        )
    else:
        lnc_homo_graph = builder.gip_builder.build_lnc_graph(assoc, builder.similarity_threshold)
        drug_homo_graph = builder.gip_builder.build_drug_graph(assoc, builder.similarity_threshold)
        lnc_adj = torch.from_numpy(lnc_homo_graph).float().to(device)
        drug_adj = torch.from_numpy(drug_homo_graph).float().to(device)
        train_ei = torch.as_tensor(np.stack(np.where(assoc > 0)), device=device, dtype=torch.long)

    lnc_k = torch.from_numpy(lnc_kmer2vec).float().to(device)

    lnc_p = torch.from_numpy(lnc_pseknc).float().to(device)

    drg_m = torch.from_numpy(drug_maccs).float().to(device)

    drg_g = torch.from_numpy(drug_graph).float().to(device)

    print(
        f"[Predict] 对 {len(lnc_ids)}×{len(drug_ids)}={len(lnc_ids)*len(drug_ids)} 对打分..."
    )

    score_matrix = predict_all(
        model, lnc_k, lnc_p, drg_m, drg_g, lnc_adj, drug_adj, train_ei, device,
    )

    score_df = pd.DataFrame(score_matrix, index=lnc_ids, columns=drug_ids)

    matrix_path = os.path.join(args.output_dir, "score_matrix.csv")

    score_df.to_csv(matrix_path)

    print(f"[Saved] 预测矩阵：{matrix_path}")

    rows = []

    for i, lnc in enumerate(lnc_ids):

        for j, drug in enumerate(drug_ids):

            rows.append(
                {
                    "lncRNA": lnc,
                    "drug": drug,
                    "score": float(score_matrix[i, j]),
                    "is_known": int(assoc[i, j]),
                }
            )

    all_df = pd.DataFrame(rows).sort_values("score", ascending=False)

    all_path = os.path.join(args.output_dir, "all_predictions.csv")

    all_df.to_csv(all_path, index=False)

    print(f"[Saved] 全量预测列表：{all_path}")

    topk_rows = []

    for i, lnc in enumerate(lnc_ids):

        unknown_mask = assoc[i] == 0

        unknown_drug_idx = np.where(unknown_mask)[0]

        unknown_scores = score_matrix[i, unknown_mask]

        top_idx = np.argsort(unknown_scores)[::-1][: args.top_k]

        for rank, idx in enumerate(top_idx, 1):

            topk_rows.append(
                {
                    "rank": rank,
                    "lncRNA": lnc,
                    "drug": drug_ids[unknown_drug_idx[idx]],
                    "score": float(unknown_scores[idx]),
                    "is_known": 0,
                }
            )

    topk_df = pd.DataFrame(topk_rows)

    topk_path = os.path.join(args.output_dir, f"top{args.top_k}_unknown.csv")

    topk_df.to_csv(topk_path, index=False)

    print(f"[Saved] Top-{args.top_k} 未知关联：{topk_path}")

    lnc_known_count = assoc.sum(axis=1)

    best_rows = []

    for i, lnc in enumerate(lnc_ids):

        unknown_mask = assoc[i] == 0

        if unknown_mask.sum() == 0:

            continue

        unknown_drug_idx = np.where(unknown_mask)[0]

        unknown_scores = score_matrix[i, unknown_mask]

        best_j = np.argmax(unknown_scores)

        best_rows.append(
            {
                "lncRNA": lnc,
                "drug": drug_ids[unknown_drug_idx[best_j]],
                "score": float(unknown_scores[best_j]),
                "known_count": int(lnc_known_count[i]),
                "is_known": 0,
            }
        )

    best_df = (
        pd.DataFrame(best_rows)
        .sort_values("score", ascending=False)
        .head(50)
        .reset_index(drop=True)
    )

    best_df.insert(0, "rank", best_df.index + 1)

    top50_path = os.path.join(args.output_dir, "global_top50_unknown.csv")

    best_df.to_csv(top50_path, index=False)

    print(f"[Saved] Top-50 未知关联（每个 lncRNA 至多一条）：{top50_path}")

    print("\n[Top-50 未知关联预览（每个 lncRNA 仅取最高分）]")

    print(best_df.head(10).to_string(index=False))


if __name__ == "__main__":

    main()
