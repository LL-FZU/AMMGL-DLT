"""Generate graph-level drug embeddings from SMILES records."""

import argparse, os, random
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional

from drug_graph_data import load_graphs_from_csv
from drug_GCN import DrugGCN


def set_seed(seed=42):
    random.seed(seed);
    np.random.seed(seed);
    torch.manual_seed(seed);
    torch.cuda.manual_seed_all(seed)


def edge_index_from_adj(A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # 返回正样本边 (i,j) 下标（无向去重，仅上三角）
    idx = (A > 0).nonzero(as_tuple=False)
    # 过滤 i<j
    keep = idx[:, 0] < idx[:, 1]
    e = idx[keep]
    return e[:, 0], e[:, 1]


def sample_negative(N: int, E_pos: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    # 从非边中随机采样 k 条负样本
    S = set((int(i), int(j)) for i, j in zip(E_pos[0].tolist(), E_pos[1].tolist()))
    neg_i, neg_j = [], []
    tries = 0
    while len(neg_i) < k and tries < k * 20:
        i = random.randrange(N);
        j = random.randrange(N)
        if i == j:
            tries += 1;
            continue
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in S:
            tries += 1;
            continue
        neg_i.append(a);
        neg_j.append(b)
    if len(neg_i) == 0:
        return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
    return torch.tensor(neg_i, dtype=torch.long), torch.tensor(neg_j, dtype=torch.long)


def train_edge_pred(encoder: DrugGCN, graphs, epochs=10, lr=1e-3, neg_ratio=1.0, device='cpu'):
    """自监督边预测预训练。
    
    Args:
        encoder: DrugGCN 模型
        graphs: MolGraph 列表
        epochs: 预训练轮数
        lr: 学习率
        neg_ratio: 负样本与正样本的比例
        device: 计算设备
        
    注意：训练完成后，encoder 会被设置为 eval 模式。
    """
    encoder.train()
    opt = torch.optim.Adam(encoder.parameters(), lr=lr)
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        n_pairs = 0
        random.shuffle(graphs)
        for g in graphs:
            X, A, mask = g.x.to(device), g.A.to(device), g.mask.to(device)
            H = encoder.node_encode(X, A)
            # 正样本：图中边
            ei, ej = edge_index_from_adj((A > 0).float())
            if ei.numel() == 0:
                continue
            pos = torch.sigmoid((H[ei] * H[ej]).sum(1))  # 点积打分
            y_pos = torch.ones_like(pos)
            # 负样本
            ni, nj = sample_negative(H.size(0), (ei, ej), k=int(ei.numel() * neg_ratio))
            if ni.numel() > 0:
                neg = torch.sigmoid((H[ni] * H[nj]).sum(1))
                y_neg = torch.zeros_like(neg)
                score = torch.cat([pos, neg], dim=0)
                y = torch.cat([y_pos, y_neg], dim=0)
            else:
                score, y = pos, y_pos

            loss = F.binary_cross_entropy(score, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * y.numel()
            n_pairs += y.numel()
        avg = total_loss / max(1, n_pairs)
        print(f"[Pretrain] epoch {ep:02d}/{epochs}  loss={avg:.4f}  pairs={n_pairs}")
    # 预训练完成后，设置为 eval 模式以禁用 dropout
    encoder.eval()


def extract_embeddings(csv_in: str,
                       smiles_col: str,
                       name_col: str,
                       out_npy: str,
                       out_ids: str,
                       out_csv: Optional[str] = None,
                       hidden: Tuple[int, int] = (128, 128),
                       out_dim: int = 256,
                       readout: str = 'mean',
                       pretrain_epochs: int = 0,
                       neg_ratio: float = 1.0,
                       lr: float = 1e-3,
                       seed: int = 42,
                       device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                       save_model: Optional[str] = None,
                       load_model: Optional[str] = None):
    """批量提取药物图级嵌入。
    
    Args:
        csv_in: 输入 CSV 路径（包含 SMILES）
        smiles_col: SMILES 列名
        name_col: 药物名称列名
        out_npy: 输出嵌入 NPY 路径
        out_ids: 输出 ID 列表 TXT 路径
        out_csv: 可选，输出嵌入 CSV 路径
        hidden: GCN 隐层维度元组
        out_dim: 输出嵌入维度
        readout: 图级读出方式 ('mean', 'sum', 'max')
        pretrain_epochs: 预训练轮数（0 表示不预训练）
        neg_ratio: 负样本比例
        lr: 学习率
        seed: 随机种子
        device: 计算设备
        save_model: 保存模型权重的路径
        load_model: 加载预训练模型权重的路径
        
    重要：
    - 无论是否预训练，导出前都会设置 encoder 为 eval 模式
    - 确保 dropout 在推理时被禁用
    """
    set_seed(seed)
    graphs = load_graphs_from_csv(csv_in, smiles_col=smiles_col, name_col=name_col, add_self_loop=True, norm='sym')
    assert len(graphs) > 0, "没有可用分子图，请检查 CSV 列名与 SMILES 格式"

    in_dim = graphs[0].x.size(1)
    encoder = DrugGCN(in_dim=in_dim, hidden_dims=hidden, out_dim=out_dim, readout=readout, drop=0.1).to(device)
    
    # 如果指定了 load_model，则加载已有的预训练权重
    if load_model is not None:
        state = torch.load(load_model, map_location=device)
        encoder.load_state_dict(state)
        print(f"[INFO] 已加载预训练 DrugGCN 权重：{load_model}")

    # 如果指定了预训练轮数，则进行自监督预训练
    if pretrain_epochs and pretrain_epochs > 0:
        print(f"[INFO] 开始自监督预训练（边预测）：epochs={pretrain_epochs}, neg_ratio={neg_ratio}, lr={lr}")
        train_edge_pred(encoder, graphs, epochs=pretrain_epochs, lr=lr, neg_ratio=neg_ratio, device=device)
    
    # 确保 encoder 处于 eval 模式，禁用 dropout
    encoder.eval()

    # 导出图级嵌入
    names, Z = [], []
    with torch.no_grad():
        for g in graphs:
            z = encoder(g.x.to(device), g.A.to(device), g.mask.to(device))  # [out_dim]
            Z.append(z.cpu().numpy())
            names.append(g.name)
    X = np.vstack(Z).astype(np.float32)

    os.makedirs(os.path.dirname(out_npy) or '.', exist_ok=True)
    np.save(out_npy, X)
    with open(out_ids, 'w', encoding='utf-8') as f:
        for n in names:
            f.write(str(n).strip() + "\n")
    if out_csv:
        import pandas as pd
        pd.DataFrame(X, index=names).to_csv(out_csv)

    print("[Saved] embedding matrix:", out_npy, X.shape)
    print("[Saved] drug ID list:", out_ids, len(names))
    if out_csv:
        print("[Saved] embedding CSV:", out_csv)
    
    # 如指定 save_model，则保存当前 encoder 的权重
    if save_model is not None:
        os.makedirs(os.path.dirname(save_model) or '.', exist_ok=True)
        torch.save(encoder.state_dict(), save_model)
        print(f"[INFO] 已保存 DrugGCN 权重：{save_model}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True, help='包含 SMILES 的 CSV 路径')
    p.add_argument('--smiles_col', default='Isomeric_SMILES')
    p.add_argument('--name_col', default='Drug')
    p.add_argument('--out_npy', required=True)
    p.add_argument('--out_ids', required=True)
    p.add_argument('--out_csv', default='')
    p.add_argument('--hidden', type=int, nargs='+', default=[128, 64])
    p.add_argument('--out_dim', type=int, default=128)
    p.add_argument('--readout', choices=['mean', 'sum', 'max'], default='mean')
    p.add_argument('--pretrain_epochs', type=int, default=0, help='>0 时启用自监督边预测预训练')
    p.add_argument('--neg_ratio', type=float, default=1.0)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument("--save_model", type=str, default=None,
                   help="路径：保存预训练好的 DrugGCN 权重 (.pt)")
    p.add_argument("--load_model", type=str, default=None,
                   help="路径：加载已有的 DrugGCN 权重 (.pt)")

    args = p.parse_args()

    extract_embeddings(
        csv_in=args.csv,
        smiles_col=args.smiles_col,
        name_col=args.name_col,
        out_npy=args.out_npy,
        out_ids=args.out_ids,
        out_csv=(args.out_csv or None),
        hidden=tuple(args.hidden),
        out_dim=args.out_dim,
        readout=args.readout,
        pretrain_epochs=args.pretrain_epochs,
        neg_ratio=args.neg_ratio,
        lr=args.lr,
        device=args.device,
        save_model=args.save_model,
        load_model=args.load_model
    )

