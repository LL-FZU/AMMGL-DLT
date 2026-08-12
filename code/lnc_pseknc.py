
"""
lnc_pseknc.py

从 lncRNA 序列计算 PseKNC 特征（简化版）：
- k-mer 组成（k=3，4^k=64 维）
- λ 阶序列相关性特征（lambda=5，基于 3 个理化属性）
最终特征维度：64 + 30*3 = 154 维（再做 L1 归一化）

输入：一个 CSV，至少包含两列：
    - lnc_id : lncRNA 的 ENSEMBL_ID
    - sequence : 序列字符串（A/C/G/T/U）

输出：
    - npy：形状 (N_lnc, feat_dim)
    - txt：每行一个 lnc_id，顺序与 npy 一致

python lnc_pseknc.py \
  --csv ../datasets/source/picked_lncrna_776.csv \
  --id_col ENSG \
  --seq_col Sequence \
  --k 3 \
  --lam 30 \
  --w 0.1 \
  --out_npy ../datasets/features/lncRNA/pseknc/lnc_pseknc_154d_776_2.npy \
  --out_ids ../datasets/features/lncRNA/pseknc/lnc_pseknc_ids_776_2.txt

""" 

import argparse
import numpy as np
import pandas as pd
from collections import Counter


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv",
                    type=str,
                    required=True,
                    help="包含 lnc_id 与 sequence 的 CSV 文件")
    ap.add_argument("--id_col",
                    type=str,
                    default="lnc_id",
                    help="lncRNA ID 列名（默认 lnc_id）")
    ap.add_argument("--seq_col",
                    type=str,
                    default="sequence",
                    help="序列列名（默认 sequence）")
    ap.add_argument("--k",
                    type=int,
                    default=3,
                    help="k-mer 长度（默认 3）")
    ap.add_argument("--lam",
                    type=int,
                    default=5,
                    help="PseKNC λ 阶（默认 5）")
    ap.add_argument("--w",
                    type=float,
                    default=0.05,
                    help="权重系数 w（默认 0.05）")
    ap.add_argument("--out_npy",
                    type=str,
                    required=True,
                    help="输出特征 npy 路径")
    ap.add_argument("--out_ids",
                    type=str,
                    required=True,
                    help="输出 ID 列表 txt 路径")
    return ap.parse_args()


# ---- 一些基础映射：3 个理化属性 ----
# 1) 环结构：A/G=1(嘌呤)，C/T/U=0(嘧啶)
# 2) 氢键强度：C/G=1(3 H-bonds)，A/T/U=0(2 H-bonds)
# 3) 功能基团：A/C=1(氨基)，G/T/U=0(酮基)
# 注意：U和T在这些属性上是等价的（都是嘧啶）
PROP1 = {"A": 1.0, "C": 0.0, "G": 1.0, "T": 0.0, "U": 0.0}
PROP2 = {"A": 0.0, "C": 1.0, "G": 1.0, "T": 0.0, "U": 0.0}
PROP3 = {"A": 1.0, "C": 1.0, "G": 0.0, "T": 0.0, "U": 0.0}
NUCS = ["A", "C", "G", "T"]


def all_kmers(k: int):
    """生成所有 A/C/G/T 的 k-mer（按字典序）"""
    if k == 1:
        return NUCS
    bases = NUCS
    kmers = [b for b in bases]
    for _ in range(k - 1):
        kmers = [p + b for p in kmers for b in bases]
    return kmers


def kmer_composition(seq: str, k: int, kmers: list):
    """
    简单的 k-mer 频率向量（4^k 维，L1 归一化）。
    未知碱基(非 A/C/G/T/U) 会丢弃该窗口。
    注意：U会被转换为T以匹配k-mer字典（基于ACGT生成）
    """
    seq = seq.upper().replace("U", "T")
    n = len(seq)
    total_windows = n - k + 1
    if total_windows <= 0:
        return np.zeros(len(kmers), dtype=float)

    counts = Counter()
    valid_windows = 0
    for i in range(total_windows):
        kmer = seq[i:i + k]
        if any(ch not in "ACGT" for ch in kmer):
            continue
        counts[kmer] += 1
        valid_windows += 1

    if valid_windows == 0:
        return np.zeros(len(kmers), dtype=float)

    vec = np.zeros(len(kmers), dtype=float)
    for idx, km in enumerate(kmers):
        vec[idx] = counts.get(km, 0) / float(valid_windows)
    return vec


def sequence_correlation(seq: str, lam: int):
    """
    PseKNC 中的序列有序性部分：λ 阶相关性特征。
    这里用 3 个理化属性，每个 lag d 计算一个平均相关：
        theta_p(d) = mean_{i} [ P(i) * P(i+d) ]
    最终长度：lam * 3
    """
    seq = seq.upper()  # 保持原样，U和T都支持
    n = len(seq)
    if n <= 1:
        return np.zeros(lam * 3, dtype=float)

    # 预先把序列映射到 3 个属性向量
    x1, x2, x3 = [], [], []
    for ch in seq:
        if ch not in "ACGTU":
            # 遇到 N 等未知碱基，简单跳过
            continue
        x1.append(PROP1[ch])
        x2.append(PROP2[ch])
        x3.append(PROP3[ch])
    if len(x1) <= 1:
        return np.zeros(lam * 3, dtype=float)

    x1 = np.array(x1, dtype=float)
    x2 = np.array(x2, dtype=float)
    x3 = np.array(x3, dtype=float)
    L = len(x1)

    thetas = []
    for d in range(1, lam + 1):
        if L <= d:
            # 序列太短，没有足够位置
            thetas.extend([0.0, 0.0, 0.0])
            continue
        # 每个属性计算一次 lag d 的平均相关
        v1 = np.mean(x1[:-d] * x1[d:])
        v2 = np.mean(x2[:-d] * x2[d:])
        v3 = np.mean(x3[:-d] * x3[d:])
        thetas.extend([v1, v2, v3])
    return np.array(thetas, dtype=float)


def compute_pseknc(seq: str, k: int, lam: int, w: float, kmers: list):
    """
    组合：
    - k-mer composition: fk (4^k)
    - λ-correlation: theta (lam * 3)
    再参照 PseKNC 思路做一个简单的加权归一化。
    """
    fk = kmer_composition(seq, k, kmers)          # 4^k
    theta = sequence_correlation(seq, lam)        # lam * 3

    # 按经典公式：将 theta 部分乘 w，然后整体做 L1 归一化
    vec = np.concatenate([fk, w * theta], axis=0)
    s = np.sum(np.abs(vec)) + 1e-12
    vec = vec / s    # L1 归一化，使特征和为1
    return vec.astype(np.float32)


def main():
    args = parse_args()
    print(f"[INFO] Load CSV: {args.csv}")
    df = pd.read_csv(args.csv)
    assert args.id_col in df.columns, f"列 {args.id_col} 不存在"
    assert args.seq_col in df.columns, f"列 {args.seq_col} 不存在"

    kmers = all_kmers(args.k)
    feat_dim = len(kmers) + args.lam * 3
    print(f"[INFO] k={args.k}, lambda={args.lam}, "
          f"feat_dim={feat_dim} (4^k + lam*3)")

    ids = df[args.id_col].astype(str).tolist()
    seqs = df[args.seq_col].astype(str).tolist()

    X = []
    for i, (sid, seq) in enumerate(zip(ids, seqs)):
        v = compute_pseknc(seq, args.k, args.lam, args.w, kmers)
        X.append(v)
        if (i + 1) % 500 == 0:
            print(f"[INFO] Processed {i+1}/{len(ids)}")

    X = np.vstack(X).astype(np.float32)
    print("[INFO] Final shape:", X.shape)

    np.save(args.out_npy, X)
    with open(args.out_ids, "w", encoding="utf-8") as f:
        f.write("\n".join(ids) + "\n")

    print("[OK] Saved PseKNC:", args.out_npy)
    print("[OK] Saved IDs   :", args.out_ids)


if __name__ == "__main__":
    main()
