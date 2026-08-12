"""
Step 1：先训练模型（会自动保存每折权重）
python train_gcn.py \
    --model_type full \
    --best_params ./results/tuning/best_params.json \
    --device cuda \
    --output_dir ./results/full_best

Step 2：运行预测脚本
python predict.py \
    --model_dir ./results/full_best \
    --best_params ./results/tuning/best_params.json \
    --output_dir ./results/predictions \
    --device cuda \
    --fold best \
    --top_k 20

"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))

from config import get_default_config
from data.dataset import LncDrugDataset
from data.graph_builder import GraphBuilder
from models.full_model import FullModel


def load_model(ckpt_path: str, device: torch.device) -> tuple:
    """加载模型权重，返回 (model, best_t, meta)"""
    ckpt = torch.load(ckpt_path, map_location=device)
    mc   = ckpt['model_cfg']

    model = FullModel(
        lnc_kmer2vec_dim=mc['lnc_kmer2vec_dim'],
        lnc_pseknc_dim=mc['lnc_pseknc_dim'],
        drug_maccs_dim=mc['drug_maccs_dim'],
        drug_graph_dim=mc['drug_graph_dim'],
        hidden_dim=mc['hidden_dim'],
        feat_dim=mc['feat_dim'],
        gcn_num_layers=mc['gcn_num_layers'],
        gat_num_heads=mc['gat_num_heads'],
        dropout=mc['dropout'],
        gat_dropout=mc['gat_dropout'],
        activation='relu',
        use_residual=False,
        decoder_num_layers=2,
    ).to(device)

    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model, ckpt['best_t'], ckpt


def select_fold(model_dir: str, fold_arg: str) -> str:
    """选择要使用的折：'best' 选验证集AUC最高折，否则指定编号"""
    ckpt_files = sorted([
        f for f in os.listdir(model_dir) if f.startswith('model_fold') and f.endswith('.pt')
    ])
    if not ckpt_files:
        raise FileNotFoundError(f"{model_dir} 中未找到模型权重文件")

    if fold_arg == 'best':
        best_file, best_auc = None, -1.0
        for f in ckpt_files:
            ckpt = torch.load(os.path.join(model_dir, f), map_location='cpu')
            auc  = ckpt.get('val_auc', 0.0)
            if auc > best_auc:
                best_auc, best_file = auc, f
        print(f'[Fold] 选用验证集AUC最高折：{best_file}  (val_auc={best_auc:.4f})')
        return os.path.join(model_dir, best_file)
    else:
        fname = f'model_fold{int(fold_arg)}.pt'
        path  = os.path.join(model_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"未找到：{path}")
        return path


@torch.no_grad()
def predict_all(model, lnc_k, lnc_p, drg_m, drg_g,
                lnc_adj, drug_adj, train_ei,
                device, batch_size=512) -> np.ndarray:
    """
    对全量 N_lnc × N_drug 对打分，返回 score 矩阵 (N_lnc, N_drug)。
    分批推理，避免显存溢出。
    """
    N_lnc  = lnc_k.shape[0]
    N_drug = drg_m.shape[0]

    # 生成所有 pair 的索引
    lnc_idx_all  = np.repeat(np.arange(N_lnc),  N_drug)   # (N_lnc*N_drug,)
    drug_idx_all = np.tile(np.arange(N_drug),    N_lnc)    # (N_lnc*N_drug,)

    scores = np.zeros(N_lnc * N_drug, dtype=np.float32)

    for start in range(0, len(lnc_idx_all), batch_size):
        end  = min(start + batch_size, len(lnc_idx_all))
        li   = torch.from_numpy(lnc_idx_all[start:end]).long().to(device)
        di   = torch.from_numpy(drug_idx_all[start:end]).long().to(device)
        logits = model(lnc_k, lnc_p, drg_m, drg_g,
                       lnc_adj, drug_adj, train_ei, li, di)
        scores[start:end] = torch.sigmoid(logits).cpu().numpy()

    return scores.reshape(N_lnc, N_drug)


def main():
    parser = argparse.ArgumentParser(description='全量预测脚本（案例研究）')
    parser.add_argument('--model_dir',  required=True,
                        help='train_gcn.py 的输出目录，含 model_fold*.pt')
    parser.add_argument('--output_dir', default='./results/predictions')
    parser.add_argument('--device',     default='cuda')
    parser.add_argument('--fold',       default='best',
                        help='使用哪折模型：best / 0 / 1 / 2 / 3 / 4')
    parser.add_argument('--top_k',      type=int, default=20,
                        help='每个 lncRNA 输出 Top-K 未知预测')
    parser.add_argument('--best_params', default=None,
                        help='tune.py 输出的最优参数 JSON（用于重建图）')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'[Device] {device}')

    # ── 加载配置 ──
    cfg = get_default_config()
    if args.best_params:
        with open(args.best_params, 'r', encoding='utf-8') as f:
            best = json.load(f)
        p = best['params']
        cfg.graph.gip_gamma = p.get('gip_gamma', cfg.graph.gip_gamma)
        cfg.graph.neg_sample_ratio = p.get('neg_sample_ratio', cfg.graph.neg_sample_ratio)

    # ── 加载数据 ──
    print('[Data] 加载特征...')
    dataset = LncDrugDataset(
        lnc_kmer2vec_dir=cfg.data.lnc_kmer2vec_dir,
        lnc_pseknc_dir=cfg.data.lnc_pseknc_dir,
        drug_maccs_dir=cfg.data.drug_maccs_dir,
        drug_graph_dir=cfg.data.drug_graph_dir,
        association_matrix_path=cfg.data.association_matrix_path,
        verbose=False,
    )
    lnc_kmer2vec, lnc_pseknc = dataset.get_lnc_features()
    drug_maccs,   drug_graph  = dataset.get_drug_features()
    assoc    = dataset.get_association_matrix()   # (N_lnc, N_drug)
    lnc_ids, drug_ids = dataset.get_ids()
    print(f'[Data] lncRNA={len(lnc_ids)}, drug={len(drug_ids)}, '
          f'已知关联={int(assoc.sum())}')

    # ── 选择模型折 ──
    ckpt_path = select_fold(args.model_dir, args.fold)
    model, best_t, ckpt_meta = load_model(ckpt_path, device)
    print(f'[Model] 已加载：{ckpt_path}')
    print(f'[Model] 最优阈值 t*={best_t:.2f}, '
          f'test_metrics={ckpt_meta["test_metrics"]}')

    # ── 构建案例研究最终图：使用全部已知关联 ──
    # 预测阶段不再做 fold 划分，而是使用完整已知关联矩阵：
    # 1) 用完整 assoc 构建 lncRNA / drug 的 GIP 同质图
    # 2) 用完整 assoc 中全部正边构建异质图 edge_index
    builder = GraphBuilder(
        gip_gamma=cfg.graph.gip_gamma,
        neg_sample_ratio=cfg.graph.neg_sample_ratio,
        n_splits=cfg.kfold.n_splits,
        verbose=False,
    )
    lnc_homo_graph = builder.gip_builder.build_lnc_graph(
        assoc,
        similarity_threshold=builder.similarity_threshold,
    )
    drug_homo_graph = builder.gip_builder.build_drug_graph(
        assoc,
        similarity_threshold=builder.similarity_threshold,
    )
    all_pos_edges = np.where(assoc > 0)

    lnc_adj = torch.from_numpy(lnc_homo_graph).float().to(device)
    drug_adj = torch.from_numpy(drug_homo_graph).float().to(device)
    train_ei = torch.from_numpy(
        np.stack(all_pos_edges, axis=0)
    ).long().to(device)

    # 全量特征移到 device
    lnc_k = torch.from_numpy(lnc_kmer2vec).float().to(device)
    lnc_p = torch.from_numpy(lnc_pseknc).float().to(device)
    drg_m = torch.from_numpy(drug_maccs).float().to(device)
    drg_g = torch.from_numpy(drug_graph).float().to(device)

    # ── 全量推理 ──
    print(f'[Predict] 对 {len(lnc_ids)}×{len(drug_ids)}={len(lnc_ids)*len(drug_ids)} 对打分...')
    score_matrix = predict_all(
        model, lnc_k, lnc_p, drg_m, drg_g,
        lnc_adj, drug_adj, train_ei, device,
    )  # (N_lnc, N_drug)

    # ── 输出1：完整预测矩阵 CSV ──
    score_df = pd.DataFrame(score_matrix, index=lnc_ids, columns=drug_ids)
    matrix_path = os.path.join(args.output_dir, 'score_matrix.csv')
    score_df.to_csv(matrix_path)
    print(f'[Saved] 预测矩阵：{matrix_path}')

    # ── 输出2：全量排序列表（含已知标记）──
    rows = []
    for i, lnc in enumerate(lnc_ids):
        for j, drug in enumerate(drug_ids):
            rows.append({
                'lncRNA':   lnc,
                'drug':     drug,
                'score':    float(score_matrix[i, j]),
                'is_known': int(assoc[i, j]),
            })
    all_df = pd.DataFrame(rows).sort_values('score', ascending=False)
    all_path = os.path.join(args.output_dir, 'all_predictions.csv')
    all_df.to_csv(all_path, index=False)
    print(f'[Saved] 全量预测列表：{all_path}')

    # ── 输出3：每个 lncRNA 的 Top-K 未知关联（核心案例研究文件）──
    topk_rows = []
    for i, lnc in enumerate(lnc_ids):
        # 只取未知关联（assoc=0）
        unknown_mask = assoc[i] == 0
        unknown_drug_idx = np.where(unknown_mask)[0]
        unknown_scores   = score_matrix[i, unknown_mask]
        # 排序取 Top-K
        top_idx = np.argsort(unknown_scores)[::-1][:args.top_k]
        for rank, idx in enumerate(top_idx, 1):
            topk_rows.append({
                'rank':    rank,
                'lncRNA':  lnc,
                'drug':    drug_ids[unknown_drug_idx[idx]],
                'score':   float(unknown_scores[idx]),
                'is_known': 0,
            })
    topk_df = pd.DataFrame(topk_rows)
    topk_path = os.path.join(args.output_dir, f'top{args.top_k}_unknown.csv')
    topk_df.to_csv(topk_path, index=False)
    print(f'[Saved] Top-{args.top_k} 未知关联：{topk_path}')

    # ── 输出4：去度偏差的 Top-50 未知关联（案例研究专用）──
    # 策略：每个 lncRNA 只保留其最高分未知关联，
    #       附加已知关联数，按分数降序排列，供人工筛选
    lnc_known_count = assoc.sum(axis=1)  # (N_lnc,) 每个 lncRNA 的已知关联数

    best_rows = []
    for i, lnc in enumerate(lnc_ids):
        unknown_mask = assoc[i] == 0
        if unknown_mask.sum() == 0:
            continue
        unknown_drug_idx = np.where(unknown_mask)[0]
        unknown_scores   = score_matrix[i, unknown_mask]
        best_j = np.argmax(unknown_scores)
        best_rows.append({
            'lncRNA':       lnc,
            'drug':         drug_ids[unknown_drug_idx[best_j]],
            'score':        float(unknown_scores[best_j]),
            'known_count':  int(lnc_known_count[i]),   # 已知关联数，便于判断是否高度节点
            'is_known':     0,
        })

    best_df = (pd.DataFrame(best_rows)
               .sort_values('score', ascending=False)
               .head(50)
               .reset_index(drop=True))
    best_df.insert(0, 'rank', best_df.index + 1)

    top50_path = os.path.join(args.output_dir, 'global_top50_unknown.csv')
    best_df.to_csv(top50_path, index=False)
    print(f'[Saved] 全局 Top-50 未知关联（去度偏差）：{top50_path}')
    print('\n[Top-50 未知关联预览（每个 lncRNA 仅取最高分）]')
    print(best_df.head(10).to_string(index=False))


if __name__ == '__main__':
    main()

