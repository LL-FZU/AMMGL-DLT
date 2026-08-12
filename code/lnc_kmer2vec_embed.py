"""Generate lncRNA Kmer2Vec embeddings from sequence records."""

import argparse
import os
import pandas as pd

from lnc_kmer2vec import (
    build_corpus,
    train_w2v,
    embed_sequences,
    save_embeddings,
    load_w2v,
)


def main_kmer2vec():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True, help='输入 CSV/TSV，包含 ID 与 序列 列')
    p.add_argument('--sep', default=',', help='分隔符，TSV 时设为 "\\t"')
    p.add_argument('--id_col', default='Gene_ID', help='ID 列名，如 ENSG / Gene_ID / ncRNA_Name')
    p.add_argument('--seq_col', default='Sequence', help='序列列名')
    p.add_argument('--k', type=int, default=5, help='k-mer 长度')
    p.add_argument('--dim', type=int, default=128, help='k-mer 向量维度')
    p.add_argument('--window', type=int, default=8, help='Word2Vec 上下文窗口')
    p.add_argument('--epochs', type=int, default=30, help='Word2Vec 训练轮数')
    p.add_argument('--min_count', type=int, default=1, help='k-mer 词频下限')
    p.add_argument('--workers', type=int, default=4, help='并行线程数')
    p.add_argument('--pool', choices=['mean', 'max', 'meanmax'], default='meanmax', help='序列级池化方式')

    p.add_argument('--out_npy', required=True, help='输出特征 NPY 路径')
    p.add_argument('--out_ids', required=True, help='输出 ID 顺序 TXT 路径')
    p.add_argument('--out_csv', default='', help='可选：输出特征 CSV 路径')

    # === 新增：模型保存 / 加载 ===
    p.add_argument('--save_model', type=str, default=None,
                   help='保存训练好的 kmer2vec 模型路径（.model / .bin 等）')
    p.add_argument('--load_model', type=str, default=None,
                   help='加载已有的 kmer2vec 模型路径，用于在新数据上做嵌入')
    # --- 分段相关参数（可选） ---
    p.add_argument(
        '--chunk_size',
        type=int,
        default=0,
        help='按 k-mer 数分段的窗口大小；<=0 表示不分段（默认行为）',
    )
    p.add_argument(
        '--chunk_stride',
        type=int,
        default=0,
        help='分段的步长（单位: k-mer）；<=0 时默认等于 chunk_size，即无重叠窗口',
    )
    p.add_argument(
        '--output_matrix',
        default=False,
        action='store_true',
        help='如果设置，输出 lncRNA 特征为 (N, TimeStep, Dim) 矩阵，用于 LSTM/CNN，需要设置 chunk_size > 0',
    )
    p.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子，用于可复现性（默认 42）',
    )

    args = p.parse_args()

    # 1) 读入数据
    df = pd.read_csv(args.csv, sep=args.sep)

    # 2) 构建 corpus
    ids, corpus = build_corpus(df, args.id_col, args.seq_col, k=args.k)
    print(f"输入样本总数: {len(df)}")
    print(f"有效 k-mer 样本数: {sum(1 for c in corpus if len(c) > 0)}")

    # 3) 训练或加载 kmer2vec 模型
    if args.load_model:
        # 只加载模型，用于对新数据做特征，不再重新训练
        model = load_w2v(args.load_model)
        # 校验维度是否匹配
        if model.wv.vector_size != args.dim:
            print(f"Warning: 警告：加载的模型维度 {model.wv.vector_size} 与指定维度 {args.dim} 不匹配")
            print(f"   将使用加载模型的维度 {model.wv.vector_size}")
    else:
        # 在当前数据上训练一个新的模型，可选保存
        print("训练新的 kmer2vec 模型 ...")
        model = train_w2v(
            corpus,
            dim=args.dim,
            window=args.window,
            epochs=args.epochs,
            min_count=args.min_count,
            workers=args.workers,
            save_path=args.save_model,
            seed=args.seed,
        )

    # 4) 对所有序列做池化，得到句向量
    X = embed_sequences(
        ids,
        corpus,
        model,
        pool=args.pool,
        chunk_size=args.chunk_size,
        chunk_stride=args.chunk_stride,
        return_matrix=args.output_matrix,
        seed=args.seed,
    )

    # 5) 保存特征
    save_embeddings(ids, X, args.out_npy, args.out_ids, args.out_csv)


if __name__ == '__main__':
    try:
        main_kmer2vec()
    except SystemExit:
        # 允许在 notebook / IDE 中调用时安静退出
        pass
    
