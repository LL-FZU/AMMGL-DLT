import os

from typing import List, Tuple, Optional


import numpy as np

import pandas as pd


VALID = set("ACGTUacgtuNn")


def clean_seq(s: str) -> str:

    s = (s or "").replace(" ", "").replace("\n", "").replace("\r", "")

    s = (
        s.replace("t", "T")
        .replace("u", "U")
        .replace("a", "A")
        .replace("c", "C")
        .replace("g", "G")
    )

    s = s.replace("T", "U")

    return "".join(ch for ch in s if ch in VALID)


def seq_to_kmers(seq: str, k: int = 3) -> List[str]:

    seq = clean_seq(seq)

    if len(seq) < k:

        return []

    kmers = []

    for i in range(len(seq) - k + 1):

        kmer = seq[i : i + k]

        if "N" not in kmer:

            kmers.append(kmer)

    return kmers


def build_corpus(
    df: pd.DataFrame, id_col: str, seq_col: str, k: int
) -> Tuple[List[str], List[List[str]]]:

    ids = df[id_col].astype(str).tolist()

    seqs = df[seq_col].astype(str).tolist()

    corpus = [seq_to_kmers(s, k=k) for s in seqs]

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

    try:

        from gensim.models import Word2Vec

    except Exception:

        raise ImportError("需要安装 gensim：pip install gensim")

    model = Word2Vec(
        sentences=corpus,
        sg=1,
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


def load_w2v(path: str) -> "Word2Vec":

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
    pool: str = "meanmax",
    chunk_size: int = 0,
    chunk_stride: Optional[int] = None,
    return_matrix: bool = False,
    seed: int = 42,
) -> np.ndarray:

    np.random.seed(seed)

    dim = model.wv.vector_size

    if return_matrix:

        batch_vecs = []

        max_len = 0

        _chunk = chunk_size if chunk_size > 0 else 1

        _stride = chunk_stride if (chunk_stride and chunk_stride > 0) else _chunk

        for toks in corpus:

            seq_vecs = []

            n = len(toks)

            if n == 0:

                seq_vecs.append(np.zeros(dim, dtype=np.float32))

            else:

                for start in range(0, n, _stride):

                    end = min(start + _chunk, n)

                    seg_toks = toks[start:end]

                    if not seg_toks:

                        continue

                    vecs = [model.wv[t] for t in seg_toks if t in model.wv]

                    if vecs:

                        v_step = np.mean(vecs, axis=0)

                        seq_vecs.append(v_step)

                if not seq_vecs:

                    seq_vecs.append(np.zeros(dim, dtype=np.float32))

            seq_vecs_arr = np.array(seq_vecs, dtype=np.float32)

            batch_vecs.append(seq_vecs_arr)

            max_len = max(max_len, len(seq_vecs_arr))

        X_mat = np.zeros((len(batch_vecs), max_len, dim), dtype=np.float32)

        for i, vec in enumerate(batch_vecs):

            v_len = len(vec)

            X_mat[i, :v_len, :] = vec

        return X_mat

    def pool_tokens(toks_segment: List[str]) -> Optional[np.ndarray]:

        if not toks_segment:

            return None

        vecs = [model.wv[t] for t in toks_segment if t in model.wv]

        if not vecs:

            return None

        V = np.vstack(vecs)

        if pool == "mean":

            return V.mean(axis=0)

        elif pool == "max":

            return V.max(axis=0)

        else:

            return np.concatenate([V.mean(axis=0), V.max(axis=0)], axis=0)

    out_dim = dim if pool != "meanmax" else 2 * dim

    X = []

    if not chunk_size or chunk_size <= 0:

        for toks in corpus:

            x = pool_tokens(toks)

            if x is None:

                x = np.zeros((out_dim,), dtype=np.float32)

            X.append(x)

        return np.vstack(X)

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


def save_embeddings(
    ids: List[str], X: np.ndarray, out_npy: str, out_ids: str, out_csv: str = ""
):

    os.makedirs(os.path.dirname(out_npy) or ".", exist_ok=True)

    np.save(out_npy, X.astype(np.float32, copy=False))

    with open(out_ids, "w", encoding="utf-8") as f:

        for i in ids:

            f.write(str(i).strip() + "\n")

    if out_csv and X.ndim == 2:

        pd.DataFrame(X, index=ids).to_csv(out_csv)

        print("已保存嵌入 CSV:", os.path.abspath(out_csv))

    elif out_csv and X.ndim == 3:

        print("Warning: 警告：3D 矩阵不支持 CSV 输出，已跳过")

    print("已保存嵌入 NPY:", os.path.abspath(out_npy), X.shape)

    print("已保存 ID 列表:", os.path.abspath(out_ids), len(ids))


if __name__ == "__main__" and False:

    pass
