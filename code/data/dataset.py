import os

import numpy as np

import pandas as pd

from typing import Tuple, List, Dict, Optional

import warnings


class LncDrugDataset:
    def __init__(
        self,
        lnc_kmer2vec_dir: str,
        lnc_pseknc_dir: str,
        drug_maccs_dir: str,
        drug_graph_dir: str,
        association_matrix_path: str,
        verbose: bool = True,
    ):

        self.verbose = verbose

        self.lnc_ids = None

        self.drug_ids = None

        self.lnc_kmer2vec = None

        self.lnc_pseknc = None

        self.drug_maccs = None

        self.drug_graph = None

        self.association_matrix = None

        self._load_lnc_features(lnc_kmer2vec_dir, lnc_pseknc_dir)

        self._load_drug_features(drug_maccs_dir, drug_graph_dir)

        self._load_association_matrix(association_matrix_path)

        self._align_all()

        if self.verbose:

            self._print_summary()

    def _load_npy_with_ids(
        self, npy_path: str, ids_path: str
    ) -> Tuple[np.ndarray, List[str]]:

        if not os.path.exists(npy_path):

            raise FileNotFoundError(f"特征文件不存在：{npy_path}")

        if not os.path.exists(ids_path):

            raise FileNotFoundError(f"ID 文件不存在：{ids_path}")

        feat = np.load(npy_path).astype(np.float32)

        with open(ids_path, "r", encoding="utf-8") as f:

            ids = [line.strip() for line in f if line.strip()]

        if len(feat) != len(ids):

            raise ValueError(f"特征数 {len(feat)} 与 ID 数 {len(ids)} 不匹配：{npy_path}")

        return feat, ids

    def _find_feature_files(self, directory: str) -> Tuple[str, str]:

        npy_files = [f for f in os.listdir(directory) if f.endswith(".npy")]

        txt_files = [f for f in os.listdir(directory) if f.endswith(".txt")]

        if not npy_files or not txt_files:

            raise FileNotFoundError(f"目录 {directory} 中未找到 .npy 或 .txt 文件")

        npy_path = os.path.join(directory, npy_files[0])

        txt_path = os.path.join(directory, txt_files[0])

        return npy_path, txt_path

    def _load_lnc_features(self, kmer2vec_dir: str, pseknc_dir: str):

        if self.verbose:

            print("[INFO] 加载 lncRNA 特征...")

        npy_path, ids_path = self._find_feature_files(kmer2vec_dir)

        self.lnc_kmer2vec, lnc_ids_kmer = self._load_npy_with_ids(npy_path, ids_path)

        if self.verbose:

            print(f"  ✓ kmer2vec: {self.lnc_kmer2vec.shape}")

        npy_path, ids_path = self._find_feature_files(pseknc_dir)

        self.lnc_pseknc, lnc_ids_pseknc = self._load_npy_with_ids(npy_path, ids_path)

        if self.verbose:

            print(f"  ✓ PseKNC: {self.lnc_pseknc.shape}")

        if lnc_ids_kmer != lnc_ids_pseknc:

            warnings.warn(
                "Warning: lncRNA kmer2vec 和 PseKNC 的 ID 顺序不一致，将分别按 ID 对齐"
            )

        self.lnc_ids = lnc_ids_kmer
        self._pseknc_ids = lnc_ids_pseknc

    def _load_drug_features(self, maccs_dir: str, graph_dir: str):

        if self.verbose:

            print("[INFO] 加载 drug 特征...")

        npy_path, ids_path = self._find_feature_files(maccs_dir)

        self.drug_maccs, drug_ids_maccs = self._load_npy_with_ids(npy_path, ids_path)

        if self.verbose:

            print(f"  ✓ MACCS: {self.drug_maccs.shape}")

        npy_path, ids_path = self._find_feature_files(graph_dir)

        self.drug_graph, drug_ids_graph = self._load_npy_with_ids(npy_path, ids_path)

        if self.verbose:

            print(f"  ✓ Graph: {self.drug_graph.shape}")

        if drug_ids_maccs != drug_ids_graph:

            warnings.warn(
                "Warning: drug MACCS 和 graph embedding 的 ID 顺序不一致，将分别按 ID 对齐"
            )

        self.drug_ids = drug_ids_maccs
        self._graph_ids = drug_ids_graph

    def _load_association_matrix(self, csv_path: str):

        if self.verbose:

            print("[INFO] 加载关联矩阵...")

        if not os.path.exists(csv_path):

            raise FileNotFoundError(f"关联矩阵文件不存在：{csv_path}")

        df = pd.read_csv(csv_path, index_col=0)

        assoc_lnc_ids = df.index.astype(str).tolist()

        assoc_drug_ids = df.columns.astype(str).tolist()

        self.association_matrix = df.values.astype(np.float32)

        if self.verbose:

            print(f"  ✓ 关联矩阵形状：{self.association_matrix.shape}")

            print(f"    lncRNA 数量：{len(assoc_lnc_ids)}")

            print(f"    drug 数量：{len(assoc_drug_ids)}")

            print(f"    已知关联数：{np.sum(self.association_matrix)}")

        self._assoc_lnc_ids = assoc_lnc_ids

        self._assoc_drug_ids = assoc_drug_ids

    def _align_all(self):

        if self.verbose:

            print("[INFO] 对齐特征...")

        self._align_lnc_features()

        self._align_drug_features()

        if self.verbose:

            print(f"  ✓ 最终 lncRNA 数量：{len(self.lnc_ids)}")

            print(f"  ✓ 最终 drug 数量：{len(self.drug_ids)}")

    def _align_lnc_features(self):

        ref_ids = self._assoc_lnc_ids

        id2row_kmer = {id_: i for i, id_ in enumerate(self.lnc_ids)}

        id2row_pseknc = {id_: i for i, id_ in enumerate(self._pseknc_ids)}

        D_kmer = self.lnc_kmer2vec.shape[1]

        D_pseknc = self.lnc_pseknc.shape[1]

        aligned_kmer = np.zeros((len(ref_ids), D_kmer), dtype=np.float32)

        aligned_pseknc = np.zeros((len(ref_ids), D_pseknc), dtype=np.float32)

        missing_kmer = []

        missing_pseknc = []

        for i, ref_id in enumerate(ref_ids):

            if ref_id in id2row_kmer:

                aligned_kmer[i] = self.lnc_kmer2vec[id2row_kmer[ref_id]]

            else:

                missing_kmer.append(ref_id)

            if ref_id in id2row_pseknc:

                aligned_pseknc[i] = self.lnc_pseknc[id2row_pseknc[ref_id]]

            else:

                missing_pseknc.append(ref_id)

        if missing_kmer:

            warnings.warn(
                f"Warning: lncRNA kmer2vec 缺失 {len(missing_kmer)} 个样本，示例：{missing_kmer[:3]}"
            )

        if missing_pseknc:

            warnings.warn(
                f"Warning: lncRNA PseKNC 缺失 {len(missing_pseknc)} 个样本，示例：{missing_pseknc[:3]}"
            )

        self.lnc_kmer2vec = aligned_kmer

        self.lnc_pseknc = aligned_pseknc

        self.lnc_ids = ref_ids

    def _align_drug_features(self):

        ref_ids = self._assoc_drug_ids

        id2row_maccs = {id_: i for i, id_ in enumerate(self.drug_ids)}

        id2row_graph = {id_: i for i, id_ in enumerate(self._graph_ids)}

        D_maccs = self.drug_maccs.shape[1]

        D_graph = self.drug_graph.shape[1]

        aligned_maccs = np.zeros((len(ref_ids), D_maccs), dtype=np.float32)

        aligned_graph = np.zeros((len(ref_ids), D_graph), dtype=np.float32)

        missing_maccs = []

        missing_graph = []

        for i, ref_id in enumerate(ref_ids):

            if ref_id in id2row_maccs:

                aligned_maccs[i] = self.drug_maccs[id2row_maccs[ref_id]]

            else:

                missing_maccs.append(ref_id)

            if ref_id in id2row_graph:

                aligned_graph[i] = self.drug_graph[id2row_graph[ref_id]]

            else:

                missing_graph.append(ref_id)

        if missing_maccs:

            warnings.warn(
                f"Warning: drug MACCS 缺失 {len(missing_maccs)} 个样本，示例：{missing_maccs[:3]}"
            )

        if missing_graph:

            warnings.warn(
                f"Warning: drug graph 缺失 {len(missing_graph)} 个样本，示例：{missing_graph[:3]}"
            )

        self.drug_maccs = aligned_maccs

        self.drug_graph = aligned_graph

        self.drug_ids = ref_ids

    def _print_summary(self):

        print("\n" + "=" * 60)

        print("📊 数据集加载完成")

        print("=" * 60)

        print(f"lncRNA 数量：{len(self.lnc_ids)}")

        print(f"  - kmer2vec 维度：{self.lnc_kmer2vec.shape[1]}")

        print(f"  - PseKNC 维度：{self.lnc_pseknc.shape[1]}")

        print(f"\ndrug 数量：{len(self.drug_ids)}")

        print(f"  - MACCS 维度：{self.drug_maccs.shape[1]}")

        print(f"  - graph 维度：{self.drug_graph.shape[1]}")

        print(f"\n关联矩阵：{self.association_matrix.shape}")

        print(f"  - 已知关联数：{int(np.sum(self.association_matrix))}")

        print(
            f"  - 关联密度：{np.sum(self.association_matrix) / (len(self.lnc_ids) * len(self.drug_ids)):.4f}"
        )

        print("=" * 60 + "\n")

    def get_lnc_features(self) -> Tuple[np.ndarray, np.ndarray]:

        return self.lnc_kmer2vec, self.lnc_pseknc

    def get_drug_features(self) -> Tuple[np.ndarray, np.ndarray]:

        return self.drug_maccs, self.drug_graph

    def get_association_matrix(self) -> np.ndarray:

        return self.association_matrix

    def get_ids(self) -> Tuple[List[str], List[str]]:

        return self.lnc_ids, self.drug_ids

    def get_positive_edges(self) -> Tuple[np.ndarray, np.ndarray]:

        lnc_idx, drug_idx = np.where(self.association_matrix > 0)

        return lnc_idx, drug_idx

    def save_aligned_features(self, output_dir: str):

        os.makedirs(output_dir, exist_ok=True)

        np.save(os.path.join(output_dir, "lnc_kmer2vec_aligned.npy"), self.lnc_kmer2vec)

        np.save(os.path.join(output_dir, "lnc_pseknc_aligned.npy"), self.lnc_pseknc)

        np.save(os.path.join(output_dir, "drug_maccs_aligned.npy"), self.drug_maccs)

        np.save(os.path.join(output_dir, "drug_graph_aligned.npy"), self.drug_graph)

        np.save(
            os.path.join(output_dir, "association_matrix_aligned.npy"),
            self.association_matrix,
        )

        with open(
            os.path.join(output_dir, "lnc_ids_aligned.txt"), "w", encoding="utf-8"
        ) as f:

            f.write("\n".join(self.lnc_ids) + "\n")

        with open(
            os.path.join(output_dir, "drug_ids_aligned.txt"), "w", encoding="utf-8"
        ) as f:

            f.write("\n".join(self.drug_ids) + "\n")

        print(f"对齐后的特征已保存到：{output_dir}")
