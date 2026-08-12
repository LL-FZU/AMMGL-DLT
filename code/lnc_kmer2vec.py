"""Train and apply Kmer2Vec representations for lncRNA sequences."""
import os
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

VALID = set("ACGTUacgtuNn")


def clean_seq(s: str) -> str:
    """清洗序列：
    - 去掉空格和换行
    - 统一大小写
    - T -> U（统一成 RNA 字母表）
    - 只保留 A/C/G/U/N
    """
    s = (s or '').replace(' ', '').replace('\n', '').replace('\r', '')
    s = s.replace('t', 'T').replace('u', 'U').replace('a', 'A').replace('c', 'C').replace('g', 'G')
    s = s.replace('T', 'U')  # 统一为 RNA 字母表
    return ''.join(ch for ch in s if ch in VALID)


def seq_to_kmers(seq: str, k: int = 3) -> List[str]:
    """把一条序列切成 k-mer 列表。
    
    处理规则：
    - 清洗序列（去空格、统一大小写、T→U）
    - 跳过含 N 或非标准碱基的 k-mer 窗口
    - 返回有效 k-mer 列表（可能为空）
    
    Args:
        seq: 原始序列字符串
        k: k-mer 长度
        
    Returns:
        有效 k-mer 列表（可能为空）
    """
    seq = clean_seq(seq)
    if len(seq) < k:
        return []
    
    kmers = []
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i + k]
        # 跳过含 N 的 k-mer
        if 'N' not in kmer:
            kmers.append(kmer)
    return kmers


def build_corpus(df: pd.DataFrame, id_col: str, seq_col: str, k: int) -> Tuple[List[str], List[List[str]]]:
    """根据 DataFrame 构建 k-mer corpus。
    
    处理规则：
    - 保留全体样本（不过滤）
    - 对无有效 k-mer 的样本，corpus 中对应位置为空列表 []
    - 调用方（embed_sequences）会对空列表输出零向量
    
    Args:
        df: 输入 DataFrame
        id_col: ID 列名
        seq_col: 序列列名
        k: k-mer 长度
        
    Returns:
        (ids, corpus)：ID 列表与 k-mer 列表
        - ids 长度 = df 行数
        - corpus 长度 = df 行数
        - corpus[i] 可能为空列表（表示该样本无有效 k-mer）
    """
    ids = df[id_col].astype(str).tolist()
    seqs = df[seq_col].astype(str).tolist()
    corpus = [seq_to_kmers(s, k=k) for s in seqs]
    
    # 不过滤，保留全体样本
    return ids, corpus


def train_w2v(
    corpus: List[List[str]],
    dim: int = 128,
    window: int = 8,
    epochs: int = 10,
    min_count: int = 1,
    workers: int = 4,
    save_path: Optional[str] = None,
    seed: int = 42,
):
    """在给定 corpus 上训练 Word2Vec（skip-gram）模型。
    
    Args:
        corpus: k-mer 列表的列表
        dim: 嵌入维度
        window: 上下文窗口大小
        epochs: 训练轮数
        min_count: 最小词频
        workers: 并行线程数
        save_path: 保存路径（可选）
        seed: 随机种子
        
    Returns:
        训练好的 Word2Vec 模型
    """
    try:
        from gensim.models import Word2Vec
    except Exception:
        raise ImportError("需要安装 gensim：pip install gensim")

    model = Word2Vec(
        sentences=corpus,
        sg=1,                 # skip-gram
        vector_size=dim,
        window=window,
        min_count=min_count,
        workers=workers,
        epochs=epochs,
        seed=seed,
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        model.save(save_path)
        print(f"kmer2vec 模型已保存到: {os.path.abspath(save_path)}")

    return model


def load_w2v(path: str) -> 'Word2Vec':
    """从磁盘加载已训练好的 Word2Vec 模型。
    
    Args:
        path: 模型文件路径
        
    Returns:
        加载的 Word2Vec 模型
    """
    try:
        from gensim.models import Word2Vec
    except Exception:
        raise ImportError("需要安装 gensim：pip install gensim")
    print(f"加载 kmer2vec 模型：{os.path.abspath(path)}")
    return Word2Vec.load(path)


def embed_sequences(
        ids: List[str],
        corpus: List[List[str]],
        model,
        pool: str = 'meanmax',
        chunk_size: int = 0,
        chunk_stride: Optional[int] = None,
        return_matrix: bool = False,
        seed: int = 42
) -> np.ndarray:
    """将 k-mer 序列转换为向量或矩阵。
    
    处理规则：
    - 保留全体样本（包括无有效 k-mer 的样本）
    - 对无有效 k-mer 的样本，输出零向量
    - 支持两种输出模式：固定长度向量 或 变长序列矩阵
    
    Args:
        ids: 样本 ID 列表
        corpus: k-mer 列表（每个样本对应一个列表，可能为空）
        model: Word2Vec 模型
        pool: 池化方式 ('mean', 'max', 'meanmax')
        chunk_size: 分段大小（0 表示不分段）
        chunk_stride: 分段步长（None 时默认等于 chunk_size）
        return_matrix: True 返回 (Batch, TimeSteps, Dim)；False 返回 (Batch, Dim)
        seed: 随机种子（用于可复现性）
        
    Returns:
        嵌入矩阵：
        - return_matrix=False: (N, D) 或 (N, 2D)
        - return_matrix=True: (N, T, D)，其中 T 是最大时间步数
    """
    np.random.seed(seed)
    dim = model.wv.vector_size

    # ---------------------------------------------------------
    # 模式 1: 返回序列矩阵 (Batch, TimeSteps, Dim)
    # 适用于下游接 LSTM / CNN / Transformer
    # ---------------------------------------------------------
    if return_matrix:
        batch_vecs = []
        max_len = 0

        _chunk = chunk_size if chunk_size > 0 else 1
        _stride = chunk_stride if (chunk_stride and chunk_stride > 0) else _chunk

        for toks in corpus:
            seq_vecs = []
            n = len(toks)

            if n == 0:
                # 无有效 k-mer，输出单个零向量
                seq_vecs.append(np.zeros(dim, dtype=np.float32))
            else:
                # 滑动窗口生成 TimeSteps
                for start in range(0, n, _stride):
                    end = min(start + _chunk, n)
                    seg_toks = toks[start:end]

                    if not seg_toks:
                        continue

                    # 提取当前窗口内所有 k-mer 的向量
                    vecs = [model.wv[t] for t in seg_toks if t in model.wv]

                    if vecs:
                        v_step = np.mean(vecs, axis=0)
                        seq_vecs.append(v_step)

                # 如果整条序列没有有效向量，输出零向量
                if not seq_vecs:
                    seq_vecs.append(np.zeros(dim, dtype=np.float32))

            seq_vecs_arr = np.array(seq_vecs, dtype=np.float32)
            batch_vecs.append(seq_vecs_arr)
            max_len = max(max_len, len(seq_vecs_arr))

        # Padding 到最大长度
        X_mat = np.zeros((len(batch_vecs), max_len, dim), dtype=np.float32)
        for i, vec in enumerate(batch_vecs):
            v_len = len(vec)
            X_mat[i, :v_len, :] = vec

        return X_mat

    # ---------------------------------------------------------
    # 模式 2: 返回固定长度向量 (Batch, Dim) 或 (Batch, 2*Dim)
    # 适用于 MLP / SVM / RF
    # ---------------------------------------------------------

    def pool_tokens(toks_segment: List[str]) -> Optional[np.ndarray]:
        """对 k-mer 列表做池化。"""
        if not toks_segment:
            return None
        vecs = [model.wv[t] for t in toks_segment if t in model.wv]
        if not vecs:
            return None
        V = np.vstack(vecs)
        if pool == 'mean':
            return V.mean(axis=0)
        elif pool == 'max':
            return V.max(axis=0)
        else:  # 'meanmax'
            return np.concatenate([V.mean(axis=0), V.max(axis=0)], axis=0)

    out_dim = dim if pool != 'meanmax' else 2 * dim
    X = []

    # 2.1 全局池化 (不分段)
    if not chunk_size or chunk_size <= 0:
        for toks in corpus:
            x = pool_tokens(toks)
            if x is None:
                x = np.zeros((out_dim,), dtype=np.float32)
            X.append(x)
        return np.vstack(X)

    # 2.2 分段后平均 (Segmented Pooling)
    _stride = chunk_stride if (chunk_stride and chunk_stride > 0) else chunk_size

    for toks in corpus:
        n = len(toks)
        if n == 0:
            X.append(np.zeros((out_dim,), dtype=np.float32))
            continue

        seg_vecs = []
        for start in range(0, n, _stride):
            end = start + chunk_size
            seg_toks = toks[start:end]
            if not seg_toks:
                continue

            x_seg = pool_tokens(seg_toks)
            if x_seg is not None:
                seg_vecs.append(x_seg)

        if not seg_vecs:
            x = np.zeros((out_dim,), dtype=np.float32)
        else:
            V_seg = np.vstack(seg_vecs)
            x = V_seg.mean(axis=0)

        X.append(x.astype(np.float32))

    return np.vstack(X)


def save_embeddings(ids: List[str], X: np.ndarray, out_npy: str, out_ids: str, out_csv: str = ''):
    """保存嵌入特征。
    
    Args:
        ids: 样本 ID 列表
        X: 嵌入矩阵 (N, D) 或 (N, T, D)
        out_npy: 输出 NPY 路径
        out_ids: 输出 ID 列表 TXT 路径
        out_csv: 可选，输出 CSV 路径（仅支持 2D 矩阵）
    """
    os.makedirs(os.path.dirname(out_npy) or '.', exist_ok=True)
    np.save(out_npy, X.astype(np.float32, copy=False))
    with open(out_ids, 'w', encoding='utf-8') as f:
        for i in ids:
            f.write(str(i).strip() + "\n")
    
    # 仅当 X 是 2D 时才输出 CSV
    if out_csv and X.ndim == 2:
        pd.DataFrame(X, index=ids).to_csv(out_csv)
        print('已保存嵌入 CSV:', os.path.abspath(out_csv))
    elif out_csv and X.ndim == 3:
        print('Warning: 警告：3D 矩阵不支持 CSV 输出，已跳过')
    
    print('已保存嵌入 NPY:', os.path.abspath(out_npy), X.shape)
    print('已保存 ID 列表:', os.path.abspath(out_ids), len(ids))


if __name__ == '__main__' and False:
    # 作为模块被其他脚本调用；如要单独运行，可参考 lnc_kmer2vec_embed.py
    pass
