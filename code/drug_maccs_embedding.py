"""Generate MACCS fingerprint matrices from SMILES records."""
import argparse, os
from typing import List, Optional

import numpy as np
import pandas as pd

from drug_maccs import df_to_maccs  # 确保与 drug_maccs.py 同目录


def save_embeddings(names: List[str], X: np.ndarray, out_npy: str, out_ids: str, out_csv: Optional[str] = None):
    """保存 MACCS 嵌入特征。
    
    Args:
        names: 药物名称列表
        X: MACCS 特征矩阵 (N, D)
        out_npy: 输出 NPY 路径
        out_ids: 输出 ID 列表 TXT 路径
        out_csv: 可选，输出 CSV 路径
    """
    os.makedirs(os.path.dirname(out_npy) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(out_ids) or '.', exist_ok=True)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    
    np.save(out_npy, X)
    with open(out_ids, 'w', encoding='utf-8') as f:
        for n in names:
            f.write(str(n).strip() + "\n")
    if out_csv:
        pd.DataFrame(X, index=names).to_csv(out_csv)
    
    print("[Saved] MACCS matrix:", out_npy, X.shape)
    print("[Saved] drug ID list:", out_ids, len(names))
    if out_csv:
        print("[Saved] MACCS CSV:", out_csv)


def main_maccs():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True, help='包含 SMILES 的 CSV 路径')
    p.add_argument('--smiles_col', default='Isomeric_SMILES')
    p.add_argument('--name_col', default='Drug')
    p.add_argument('--out_npy', required=True)
    p.add_argument('--out_ids', required=True)
    p.add_argument('--out_csv', default='')
    p.add_argument('--keep_first_bit', action='store_true', help='保留第0位（得到167维）；默认丢弃，仅导出166维')
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    names, X = df_to_maccs(
        df,
        smiles_col=args.smiles_col,
        name_col=args.name_col,
        drop_first=(not args.keep_first_bit)
    )
    save_embeddings(names, X, args.out_npy, args.out_ids, args.out_csv or None)


if __name__ == '__main__':
    main_maccs()



