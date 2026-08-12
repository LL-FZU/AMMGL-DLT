import os
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
import warnings


class LncDrugDataset:
    """
    lncRNA-drug 数据集加载器。
    
    职责：
    1. 从指定目录加载 4 种离线特征（NPY + ID 列表）
    2. 从 CSV 加载关联矩阵
    3. 对齐所有特征与关联矩阵的 ID 顺序
    4. 提供统一的数据访问接口
    
    属性：
        lnc_ids: lncRNA ID 列表 (N_lnc,)
        drug_ids: drug ID 列表 (N_drug,)
        lnc_kmer2vec: lncRNA Word2Vec 特征 (N_lnc, D_kmer)
        lnc_pseknc: lncRNA PseKNC 特征 (N_lnc, D_pseknc)
        drug_maccs: drug MACCS 特征 (N_drug, D_maccs)
        drug_graph: drug GCN 嵌入特征 (N_drug, D_graph)
        association_matrix: 01 关联矩阵 (N_lnc, N_drug)
    """
    
    def __init__(self,
                 lnc_kmer2vec_dir: str,
                 lnc_pseknc_dir: str,
                 drug_maccs_dir: str,
                 drug_graph_dir: str,
                 association_matrix_path: str,
                 verbose: bool = True):
        """
        Args:
            lnc_kmer2vec_dir: lncRNA kmer2vec 特征目录
            lnc_pseknc_dir: lncRNA PseKNC 特征目录
            drug_maccs_dir: drug MACCS 特征目录
            drug_graph_dir: drug graph embedding 特征目录
            association_matrix_path: 关联矩阵 CSV 路径
            verbose: 是否打印加载信息
        """
        self.verbose = verbose
        self.lnc_ids = None
        self.drug_ids = None
        self.lnc_kmer2vec = None
        self.lnc_pseknc = None
        self.drug_maccs = None
        self.drug_graph = None
        self.association_matrix = None
        
        # 加载所有特征
        self._load_lnc_features(lnc_kmer2vec_dir, lnc_pseknc_dir)
        self._load_drug_features(drug_maccs_dir, drug_graph_dir)
        self._load_association_matrix(association_matrix_path)
        
        # 对齐 ID 和特征
        self._align_all()
        
        if self.verbose:
            self._print_summary()
    
    def _load_npy_with_ids(self, npy_path: str, ids_path: str) -> Tuple[np.ndarray, List[str]]:
        """加载 NPY 特征和对应的 ID 列表"""
        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"特征文件不存在：{npy_path}")
        if not os.path.exists(ids_path):
            raise FileNotFoundError(f"ID 文件不存在：{ids_path}")
        
        feat = np.load(npy_path).astype(np.float32)
        with open(ids_path, 'r', encoding='utf-8') as f:
            ids = [line.strip() for line in f if line.strip()]
        
        if len(feat) != len(ids):
            raise ValueError(f"特征数 {len(feat)} 与 ID 数 {len(ids)} 不匹配：{npy_path}")
        
        return feat, ids
    
    def _find_feature_files(self, directory: str) -> Tuple[str, str]:
        """在目录中查找 .npy 和 .txt 文件"""
        npy_files = [f for f in os.listdir(directory) if f.endswith('.npy')]
        txt_files = [f for f in os.listdir(directory) if f.endswith('.txt')]
        
        if not npy_files or not txt_files:
            raise FileNotFoundError(f"目录 {directory} 中未找到 .npy 或 .txt 文件")
        
        # 取第一个（假设每个目录只有一对特征文件）
        npy_path = os.path.join(directory, npy_files[0])
        txt_path = os.path.join(directory, txt_files[0])
        
        return npy_path, txt_path
    
    def _load_lnc_features(self, kmer2vec_dir: str, pseknc_dir: str):
        """加载 lncRNA 两路特征"""
        if self.verbose:
            print("[INFO] 加载 lncRNA 特征...")
        
        # kmer2vec
        npy_path, ids_path = self._find_feature_files(kmer2vec_dir)
        self.lnc_kmer2vec, lnc_ids_kmer = self._load_npy_with_ids(npy_path, ids_path)
        if self.verbose:
            print(f"  ✓ kmer2vec: {self.lnc_kmer2vec.shape}")
        
        # pseknc
        npy_path, ids_path = self._find_feature_files(pseknc_dir)
        self.lnc_pseknc, lnc_ids_pseknc = self._load_npy_with_ids(npy_path, ids_path)
        if self.verbose:
            print(f"  ✓ PseKNC: {self.lnc_pseknc.shape}")
        
        # 检查 ID 一致性
        if lnc_ids_kmer != lnc_ids_pseknc:
            warnings.warn("Warning: lncRNA kmer2vec 和 PseKNC 的 ID 顺序不一致，将使用 kmer2vec 的 ID 作为参考")
        
        self.lnc_ids = lnc_ids_kmer
    
    def _load_drug_features(self, maccs_dir: str, graph_dir: str):
        """加载 drug 两路特征"""
        if self.verbose:
            print("[INFO] 加载 drug 特征...")
        
        # MACCS
        npy_path, ids_path = self._find_feature_files(maccs_dir)
        self.drug_maccs, drug_ids_maccs = self._load_npy_with_ids(npy_path, ids_path)
        if self.verbose:
            print(f"  ✓ MACCS: {self.drug_maccs.shape}")
        
        # graph embedding
        npy_path, ids_path = self._find_feature_files(graph_dir)
        self.drug_graph, drug_ids_graph = self._load_npy_with_ids(npy_path, ids_path)
        if self.verbose:
            print(f"  ✓ Graph: {self.drug_graph.shape}")
        
        # 检查 ID 一致性
        if drug_ids_maccs != drug_ids_graph:
            warnings.warn("Warning: drug MACCS 和 graph embedding 的 ID 顺序不一致，将使用 MACCS 的 ID 作为参考")
        
        self.drug_ids = drug_ids_maccs
    
    def _load_association_matrix(self, csv_path: str):
        """加载关联矩阵 CSV"""
        if self.verbose:
            print("[INFO] 加载关联矩阵...")
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"关联矩阵文件不存在：{csv_path}")
        
        df = pd.read_csv(csv_path, index_col=0)
        
        # 提取 lncRNA 和 drug ID
        assoc_lnc_ids = df.index.astype(str).tolist()
        assoc_drug_ids = df.columns.astype(str).tolist()
        
        # 转换为 01 矩阵
        self.association_matrix = df.values.astype(np.float32)
        
        if self.verbose:
            print(f"  ✓ 关联矩阵形状：{self.association_matrix.shape}")
            print(f"    lncRNA 数量：{len(assoc_lnc_ids)}")
            print(f"    drug 数量：{len(assoc_drug_ids)}")
            print(f"    已知关联数：{np.sum(self.association_matrix)}")
        
        # 临时保存用于对齐
        self._assoc_lnc_ids = assoc_lnc_ids
        self._assoc_drug_ids = assoc_drug_ids
    
    def _align_all(self):
        """对齐所有特征到关联矩阵的 ID 顺序"""
        if self.verbose:
            print("[INFO] 对齐特征...")
        
        # 对齐 lncRNA
        self._align_lnc_features()
        
        # 对齐 drug
        self._align_drug_features()
        
        if self.verbose:
            print(f"  ✓ 最终 lncRNA 数量：{len(self.lnc_ids)}")
            print(f"  ✓ 最终 drug 数量：{len(self.drug_ids)}")
    
    def _align_lnc_features(self):
        """将 lncRNA 特征对齐到关联矩阵的 ID 顺序"""
        ref_ids = self._assoc_lnc_ids
        
        # 构建 ID 到行索引的映射
        id2row_kmer = {id_: i for i, id_ in enumerate(self.lnc_ids)}
        id2row_pseknc = {id_: i for i, id_ in enumerate(self.lnc_ids)}
        
        # 对齐特征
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
            warnings.warn(f"Warning: lncRNA kmer2vec 缺失 {len(missing_kmer)} 个样本，示例：{missing_kmer[:3]}")
        if missing_pseknc:
            warnings.warn(f"Warning: lncRNA PseKNC 缺失 {len(missing_pseknc)} 个样本，示例：{missing_pseknc[:3]}")
        
        self.lnc_kmer2vec = aligned_kmer
        self.lnc_pseknc = aligned_pseknc
        self.lnc_ids = ref_ids
    
    def _align_drug_features(self):
        """将 drug 特征对齐到关联矩阵的 ID 顺序"""
        ref_ids = self._assoc_drug_ids
        
        # 构建 ID 到行索引的映射
        id2row_maccs = {id_: i for i, id_ in enumerate(self.drug_ids)}
        id2row_graph = {id_: i for i, id_ in enumerate(self.drug_ids)}
        
        # 对齐特征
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
            warnings.warn(f"Warning: drug MACCS 缺失 {len(missing_maccs)} 个样本，示例：{missing_maccs[:3]}")
        if missing_graph:
            warnings.warn(f"Warning: drug graph 缺失 {len(missing_graph)} 个样本，示例：{missing_graph[:3]}")
        
        self.drug_maccs = aligned_maccs
        self.drug_graph = aligned_graph
        self.drug_ids = ref_ids
    
    def _print_summary(self):
        """打印数据集摘要"""
        print("\n" + "="*60)
        print("📊 数据集加载完成")
        print("="*60)
        print(f"lncRNA 数量：{len(self.lnc_ids)}")
        print(f"  - kmer2vec 维度：{self.lnc_kmer2vec.shape[1]}")
        print(f"  - PseKNC 维度：{self.lnc_pseknc.shape[1]}")
        print(f"\ndrug 数量：{len(self.drug_ids)}")
        print(f"  - MACCS 维度：{self.drug_maccs.shape[1]}")
        print(f"  - graph 维度：{self.drug_graph.shape[1]}")
        print(f"\n关联矩阵：{self.association_matrix.shape}")
        print(f"  - 已知关联数：{int(np.sum(self.association_matrix))}")
        print(f"  - 关联密度：{np.sum(self.association_matrix) / (len(self.lnc_ids) * len(self.drug_ids)):.4f}")
        print("="*60 + "\n")
    
    def get_lnc_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取 lncRNA 两路特征
        
        Returns:
            (lnc_kmer2vec, lnc_pseknc)
        """
        return self.lnc_kmer2vec, self.lnc_pseknc
    
    def get_drug_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取 drug 两路特征
        
        Returns:
            (drug_maccs, drug_graph)
        """
        return self.drug_maccs, self.drug_graph
    
    def get_association_matrix(self) -> np.ndarray:
        """获取关联矩阵
        
        Returns:
            association_matrix (N_lnc, N_drug)
        """
        return self.association_matrix
    
    def get_ids(self) -> Tuple[List[str], List[str]]:
        """获取 ID 列表
        
        Returns:
            (lnc_ids, drug_ids)
        """
        return self.lnc_ids, self.drug_ids
    
    def get_positive_edges(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取所有已知关联的边 (lnc_idx, drug_idx)
        
        Returns:
            (lnc_indices, drug_indices)
        """
        lnc_idx, drug_idx = np.where(self.association_matrix > 0)
        return lnc_idx, drug_idx
    
    def save_aligned_features(self, output_dir: str):
        """保存对齐后的特征（用于调试）"""
        os.makedirs(output_dir, exist_ok=True)
        
        np.save(os.path.join(output_dir, 'lnc_kmer2vec_aligned.npy'), self.lnc_kmer2vec)
        np.save(os.path.join(output_dir, 'lnc_pseknc_aligned.npy'), self.lnc_pseknc)
        np.save(os.path.join(output_dir, 'drug_maccs_aligned.npy'), self.drug_maccs)
        np.save(os.path.join(output_dir, 'drug_graph_aligned.npy'), self.drug_graph)
        np.save(os.path.join(output_dir, 'association_matrix_aligned.npy'), self.association_matrix)
        
        with open(os.path.join(output_dir, 'lnc_ids_aligned.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(self.lnc_ids) + '\n')
        
        with open(os.path.join(output_dir, 'drug_ids_aligned.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(self.drug_ids) + '\n')
        
        print(f"对齐后的特征已保存到：{output_dir}")

