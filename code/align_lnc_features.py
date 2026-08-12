import argparse
import numpy as np
from typing import List, Dict, Tuple


def load_ids(path: str) -> List[str]:
    """从 TXT 文件加载 ID 列表。"""
    with open(path, 'r', encoding='utf-8') as f:
        ids = [line.strip() for line in f if line.strip()]
    return ids


def align_features(
    ref_ids: List[str],
    feat_npy: np.ndarray,
    feat_ids: List[str],
    fill_value: float = 0.0
) -> Tuple[np.ndarray, List[str]]:
    """将特征矩阵对齐到参考 ID 列表。
    
    Args:
        ref_ids: 参考 ID 列表
        feat_npy: 特征矩阵 (N, D)
        feat_ids: 特征对应的 ID 列表
        fill_value: 缺失样本的填充值（默认 0）
        
    Returns:
        (对齐后的特征矩阵, 缺失的 ID 列表)
    """
    # 构建 ID 到行索引的映射
    id2row = {id_: i for i, id_ in enumerate(feat_ids)}
    
    # 对齐特征
    D = feat_npy.shape[1]
    aligned = np.full((len(ref_ids), D), fill_value, dtype=np.float32)
    missing = []
    
    for i, ref_id in enumerate(ref_ids):
        if ref_id in id2row:
            aligned[i] = feat_npy[id2row[ref_id]]
        else:
            missing.append(ref_id)
    
    return aligned, missing


def main():
    p = argparse.ArgumentParser(description='对齐两路 lncRNA 特征到同一 ID 列表')
    p.add_argument('--ref_ids', required=True, help='参考 ID 列表 TXT 路径')
    p.add_argument('--feat1_npy', required=True, help='特征1 NPY 路径（如 kmer2vec）')
    p.add_argument('--feat1_ids', required=True, help='特征1 ID 列表 TXT 路径')
    p.add_argument('--feat2_npy', required=True, help='特征2 NPY 路径（如 pseknc）')
    p.add_argument('--feat2_ids', required=True, help='特征2 ID 列表 TXT 路径')
    p.add_argument('--out_feat1_npy', required=True, help='输出对齐后的特征1 NPY 路径')
    p.add_argument('--out_feat2_npy', required=True, help='输出对齐后的特征2 NPY 路径')
    p.add_argument('--fill_value', type=float, default=0.0, help='缺失样本的填充值（默认 0）')
    
    args = p.parse_args()
    
    # 加载数据
    print(f"[INFO] 加载参考 ID 列表：{args.ref_ids}")
    ref_ids = load_ids(args.ref_ids)
    print(f"[INFO] 参考 ID 数量：{len(ref_ids)}")
    
    print(f"[INFO] 加载特征1：{args.feat1_npy}")
    feat1 = np.load(args.feat1_npy)
    feat1_ids = load_ids(args.feat1_ids)
    print(f"[INFO] 特征1 形状：{feat1.shape}，ID 数量：{len(feat1_ids)}")
    
    print(f"[INFO] 加载特征2：{args.feat2_npy}")
    feat2 = np.load(args.feat2_npy)
    feat2_ids = load_ids(args.feat2_ids)
    print(f"[INFO] 特征2 形状：{feat2.shape}，ID 数量：{len(feat2_ids)}")
    
    # 对齐特征
    print(f"[INFO] 对齐特征1...")
    aligned_feat1, missing1 = align_features(ref_ids, feat1, feat1_ids, fill_value=args.fill_value)
    if missing1:
        print(f"Warning: 特征1 缺失 {len(missing1)} 个样本，示例：{missing1[:5]}")
    
    print(f"[INFO] 对齐特征2...")
    aligned_feat2, missing2 = align_features(ref_ids, feat2, feat2_ids, fill_value=args.fill_value)
    if missing2:
        print(f"Warning: 特征2 缺失 {len(missing2)} 个样本，示例：{missing2[:5]}")
    
    # 保存对齐后的特征
    print(f"[INFO] 保存对齐后的特征1：{args.out_feat1_npy}")
    np.save(args.out_feat1_npy, aligned_feat1)
    
    print(f"[INFO] 保存对齐后的特征2：{args.out_feat2_npy}")
    np.save(args.out_feat2_npy, aligned_feat2)
    
    print(f"对齐完成！")
    print(f"   特征1 形状：{aligned_feat1.shape}")
    print(f"   特征2 形状：{aligned_feat2.shape}")


if __name__ == '__main__':
    main()

