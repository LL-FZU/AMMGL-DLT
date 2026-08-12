import numpy as np
from typing import Tuple, List, Set, Dict, Optional
from scipy.spatial.distance import pdist, squareform
from scipy.special import expit  # sigmoid
import warnings


class GIPGraphBuilder:
    """
    基于 Gaussian Interaction Profile (GIP) 构建同质图。
    
    GIP 思路：
    - 对于 lncRNA i 和 j，相似性 = exp(-gamma * ||A_i - A_j||^2)
      其中 A_i 是 lncRNA i 与所有 drug 的关联向量
    - 对于 drug 类似
    
    关键约束：
    - 每一折训练时，GIP 必须只基于训练边重算
    - 不能使用全量关联矩阵，避免信息泄漏
    """
    
    def __init__(self, gamma: float = 1.0, verbose: bool = True):
        """
        Args:
            gamma: GIP 高斯核的 gamma 参数
            verbose: 是否打印信息
        """
        self.gamma = gamma
        self.verbose = verbose
    
    def compute_gip_similarity(self, 
                               interaction_matrix: np.ndarray,
                               axis: int = 0) -> np.ndarray:
        """
        计算 GIP 相似性矩阵。
        
        Args:
            interaction_matrix: 关联矩阵 (N, M)
                - axis=0: 计算行相似性（N x N），用于 lncRNA
                - axis=1: 计算列相似性（M x M），用于 drug
            axis: 0 表示行相似性，1 表示列相似性
            
        Returns:
            相似性矩阵 (N, N) 或 (M, M)
        """
        if axis == 0:
            # 计算行相似性（lncRNA）
            profiles = interaction_matrix  # (N, M)
        elif axis == 1:
            # 计算列相似性（drug）
            profiles = interaction_matrix.T  # (M, N)
        else:
            raise ValueError("axis 必须为 0 或 1")
        
        N = profiles.shape[0]
        
        # 1. 计算欧氏距离矩阵
        # ||A_i - A_j||^2 = ||A_i||^2 + ||A_j||^2 - 2*A_i·A_j
        sq_norms = np.sum(profiles ** 2, axis=1, keepdims=True)  # (N, 1)
        dist_sq = sq_norms + sq_norms.T - 2 * profiles @ profiles.T  # (N, N)
        dist_sq = np.maximum(dist_sq, 0)  # 数值稳定性
        
        # 2. 自适应归一化 gamma (参考 van Laarhoven et al., 2011)
        # gamma_norm = gamma / (mean(||A_i||^2))
        avg_sq_norm = np.mean(sq_norms)
        if avg_sq_norm > 0:
            gamma_norm = self.gamma / avg_sq_norm
        else:
            gamma_norm = self.gamma
            
        # 3. GIP 相似性
        similarity = np.exp(-gamma_norm * dist_sq)
        
        return similarity.astype(np.float32)
    
    def build_lnc_graph(self, 
                        association_matrix: np.ndarray,
                        similarity_threshold: Optional[float] = None) -> np.ndarray:
        """
        构建 lncRNA 同质图邻接矩阵。
        
        Args:
            association_matrix: 关联矩阵 (N_lnc, N_drug)
            similarity_threshold: 相似性阈值（可选，用于稀疏化）
            
        Returns:
            lncRNA 邻接矩阵 (N_lnc, N_lnc)
        """
        similarity = self.compute_gip_similarity(association_matrix, axis=0)
        
        # 移除自环
        np.fill_diagonal(similarity, 0)
        
        # 可选：阈值稀疏化
        if similarity_threshold is not None:
            similarity[similarity < similarity_threshold] = 0
        
        if self.verbose:
            n_edges = np.sum(similarity > 0)
            print(f"[GIP] lncRNA 图：{similarity.shape[0]} 节点，{n_edges} 条边")
        
        return similarity
    
    def build_drug_graph(self,
                         association_matrix: np.ndarray,
                         similarity_threshold: Optional[float] = None) -> np.ndarray:
        """
        构建 drug 同质图邻接矩阵。
        
        Args:
            association_matrix: 关联矩阵 (N_lnc, N_drug)
            similarity_threshold: 相似性阈值（可选，用于稀疏化）
            
        Returns:
            drug 邻接矩阵 (N_drug, N_drug)
        """
        similarity = self.compute_gip_similarity(association_matrix, axis=1)
        
        # 移除自环
        np.fill_diagonal(similarity, 0)
        
        # 可选：阈值稀疏化
        if similarity_threshold is not None:
            similarity[similarity < similarity_threshold] = 0
        
        if self.verbose:
            n_edges = np.sum(similarity > 0)
            print(f"[GIP] drug 图：{similarity.shape[0]} 节点，{n_edges} 条边")
        
        return similarity


class BipartiteGraphBuilder:
    """
    构建二部异质图（lncRNA-drug）。
    
    关键约束：
    - 只使用训练集中的已知边
    - 不能使用验证集和测试集边
    """
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
    
    def build_bipartite_graph(self,
                              train_edges: Tuple[np.ndarray, np.ndarray],
                              n_lnc: int,
                              n_drug: int) -> Dict[str, np.ndarray]:
        """
        构建二部图。
        
        Args:
            train_edges: (lnc_indices, drug_indices) 训练边
            n_lnc: lncRNA 节点数
            n_drug: drug 节点数
            
        Returns:
            {
                'lnc_to_drug': (N_lnc, N_drug) 邻接矩阵,
                'drug_to_lnc': (N_drug, N_lnc) 邻接矩阵,
                'edge_index': (2, E) 边索引,
            }
        """
        lnc_idx, drug_idx = train_edges
        
        # 构建邻接矩阵
        lnc_to_drug = np.zeros((n_lnc, n_drug), dtype=np.float32)
        lnc_to_drug[lnc_idx, drug_idx] = 1.0
        
        drug_to_lnc = lnc_to_drug.T
        
        # 边索引（用于 GAT）
        edge_index = np.stack([lnc_idx, drug_idx], axis=0)
        
        if self.verbose:
            print(f"[BipartiteGraph] {n_lnc} lncRNA - {n_drug} drug，{len(lnc_idx)} 条训练边")
        
        return {
            'lnc_to_drug': lnc_to_drug,
            'drug_to_lnc': drug_to_lnc,
            'edge_index': edge_index,
        }


class NegativeSampler:
    """
    负样本采样器。
    
    支持多种采样策略：
    1. 随机采样：从非边中随机采样
    2. 困难负样本采样：基于相似性采样（可选）
    """
    
    def __init__(self, 
                 neg_sample_ratio: float = 1.0,
                 strategy: str = 'random',
                 verbose: bool = True):
        """
        Args:
            neg_sample_ratio: 负样本与正样本的比例
            strategy: 采样策略 ('random', 'hard')
            verbose: 是否打印信息
        """
        self.neg_sample_ratio = neg_sample_ratio
        self.strategy = strategy
        self.verbose = verbose
    
    def sample_negative_edges(self,
                              positive_edges: Tuple[np.ndarray, np.ndarray],
                              n_lnc: int,
                              n_drug: int,
                              random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        采样负样本边。
        
        关键约束：
        - 采样的负边必须不在 positive_edges 中
        - 调用时应传入所有已知正边（训练 + 验证 + 测试），避免数据泄漏
        
        Args:
            positive_edges: (lnc_indices, drug_indices) 所有已知正样本边
                           （应包含训练、验证、测试的所有正边）
            n_lnc: lncRNA 节点数
            n_drug: drug 节点数
            random_state: 随机种子
            
        Returns:
            (neg_lnc_indices, neg_drug_indices)
        """
        np.random.seed(random_state)
        
        lnc_idx, drug_idx = positive_edges
        n_pos = len(lnc_idx)
        n_neg = int(n_pos * self.neg_sample_ratio)
        
        # 构建正样本集合
        pos_set = set(zip(lnc_idx, drug_idx))
        
        # 采样负样本
        neg_lnc_idx = []
        neg_drug_idx = []
        
        attempts = 0
        max_attempts = n_neg * 20
        
        while len(neg_lnc_idx) < n_neg and attempts < max_attempts:
            i = np.random.randint(0, n_lnc)
            j = np.random.randint(0, n_drug)
            
            if (i, j) not in pos_set:
                neg_lnc_idx.append(i)
                neg_drug_idx.append(j)
            
            attempts += 1
        
        if len(neg_lnc_idx) < n_neg:
            warnings.warn(f"Warning: 只采样到 {len(neg_lnc_idx)} 个负样本，目标 {n_neg} 个")
        
        if self.verbose:
            print(f"[NegativeSampler] 采样 {len(neg_lnc_idx)} 个负样本（正样本 {n_pos} 个）")
        
        return np.array(neg_lnc_idx, dtype=np.int64), np.array(neg_drug_idx, dtype=np.int64)


class KFoldSplitter:
    """
    k-fold 交叉验证划分器。
    
    职责：
    1. 将已知关联边划分为 k 折
    2. 每折返回训练/验证/测试边
    3. 支持可配置的划分比例
    """
    
    def __init__(self,
                 n_splits: int = 5,
                 shuffle: bool = True,
                 random_state: int = 42,
                 verbose: bool = True):
        """
        Args:
            n_splits: 折数
            shuffle: 是否打乱
            random_state: 随机种子
            verbose: 是否打印信息
        """
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self.verbose = verbose
    
    def split(self,
              positive_edges: Tuple[np.ndarray, np.ndarray],
              train_ratio: float = 0.6,
              val_ratio: float = 0.2) -> List[Dict]:
        """
        进行 k-fold 划分。
        
        Args:
            positive_edges: (lnc_indices, drug_indices) 所有正样本边
            train_ratio: 训练集比例
            val_ratio: 验证集比例（测试集 = 1 - train_ratio - val_ratio）
            
        Returns:
            [
                {
                    'fold': 0,
                    'train_edges': (lnc_idx, drug_idx),
                    'val_edges': (lnc_idx, drug_idx),
                    'test_edges': (lnc_idx, drug_idx),
                },
                ...
            ]
        """
        lnc_idx, drug_idx = positive_edges
        n_edges = len(lnc_idx)
        
        # 打乱边
        if self.shuffle:
            np.random.seed(self.random_state)
            perm = np.random.permutation(n_edges)
            lnc_idx = lnc_idx[perm]
            drug_idx = drug_idx[perm]
        
        # 计算划分点
        fold_size = n_edges // self.n_splits
        
        splits = []
        
        for fold in range(self.n_splits):
            # 测试集：当前折
            test_start = fold * fold_size
            test_end = test_start + fold_size if fold < self.n_splits - 1 else n_edges
            
            test_lnc = lnc_idx[test_start:test_end]
            test_drug = drug_idx[test_start:test_end]
            
            # 训练 + 验证集：其他折
            train_val_lnc = np.concatenate([lnc_idx[:test_start], lnc_idx[test_end:]])
            train_val_drug = np.concatenate([drug_idx[:test_start], drug_idx[test_end:]])
            
            n_train_val = len(train_val_lnc)
            n_train = int(n_train_val * train_ratio / (train_ratio + val_ratio))
            
            train_lnc = train_val_lnc[:n_train]
            train_drug = train_val_drug[:n_train]
            
            val_lnc = train_val_lnc[n_train:]
            val_drug = train_val_drug[n_train:]
            
            splits.append({
                'fold': fold,
                'train_edges': (train_lnc, train_drug),
                'val_edges': (val_lnc, val_drug),
                'test_edges': (test_lnc, test_drug),
            })
            
            if self.verbose:
                print(f"[Fold {fold}] train={len(train_lnc)}, val={len(val_lnc)}, test={len(test_lnc)}")
        
        return splits


class GraphBuilder:
    """
    统一的图构建器。
    
    整合：
    - GIP 同质图
    - 二部异质图
    - 负采样
    - k-fold 划分
    """
    
    def __init__(self,
                 gip_gamma: float = 1.0,
                 similarity_threshold: Optional[float] = None,
                 neg_sample_ratio: float = 1.0,
                 n_splits: int = 5,
                 verbose: bool = True):
        """
        Args:
            gip_gamma: GIP 高斯核参数
            similarity_threshold: 同质图相似性阈值
            neg_sample_ratio: 负样本比例
            n_splits: k-fold 折数
            verbose: 是否打印信息
        """
        self.gip_builder = GIPGraphBuilder(gamma=gip_gamma, verbose=verbose)
        self.bipartite_builder = BipartiteGraphBuilder(verbose=verbose)
        self.neg_sampler = NegativeSampler(neg_sample_ratio=neg_sample_ratio, verbose=verbose)
        self.kfold_splitter = KFoldSplitter(n_splits=n_splits, verbose=verbose)
        
        self.similarity_threshold = similarity_threshold
        self.verbose = verbose
    
    def build_fold_graphs(self,
                          association_matrix: np.ndarray,
                          fold_idx: int = 0,
                          train_ratio: float = 0.6,
                          val_ratio: float = 0.2,
                          random_state: int = 42) -> Dict:
        """
        为某一折构建所有图。
        
        关键约束：
        - GIP 同质图只基于训练边重算（避免信息泄漏）
        - 二部异质图只使用训练边（避免信息泄漏）
        - 负采样排除所有已知正边（训练 + 验证 + 测试），避免采到 val/test 正边
        
        Args:
            association_matrix: 完整关联矩阵 (N_lnc, N_drug)
            fold_idx: 折索引
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            random_state: 随机种子
            
        Returns:
            {
                'fold': 折索引,
                'train_edges': (lnc_idx, drug_idx),
                'val_edges': (lnc_idx, drug_idx),
                'test_edges': (lnc_idx, drug_idx),
                'train_association_matrix': 仅包含训练边的关联矩阵,
                'lnc_graph': lncRNA 同质图邻接矩阵,
                'drug_graph': drug 同质图邻接矩阵,
                'bipartite_graph': 二部图信息,
                'neg_edges': (lnc_idx, drug_idx) 负样本边（不包含任何已知正边）,
            }
        """
        n_lnc, n_drug = association_matrix.shape
        
        # 1. k-fold 划分
        pos_edges = np.where(association_matrix > 0)
        splits = self.kfold_splitter.split(pos_edges, train_ratio, val_ratio)
        split_info = splits[fold_idx]
        
        train_edges = split_info['train_edges']
        val_edges = split_info['val_edges']
        test_edges = split_info['test_edges']
        
        # 2. 构建仅包含训练边的关联矩阵（用于 GIP）
        train_association_matrix = np.zeros_like(association_matrix, dtype=np.float32)
        train_lnc_idx, train_drug_idx = train_edges
        train_association_matrix[train_lnc_idx, train_drug_idx] = 1.0
        
        # 3. 基于训练边构建 GIP 同质图
        lnc_graph = self.gip_builder.build_lnc_graph(
            train_association_matrix,
            similarity_threshold=self.similarity_threshold
        )
        drug_graph = self.gip_builder.build_drug_graph(
            train_association_matrix,
            similarity_threshold=self.similarity_threshold
        )
        
        # 4. 构建二部异质图（仅使用训练边）
        bipartite_graph = self.bipartite_builder.build_bipartite_graph(
            train_edges, n_lnc, n_drug
        )
        
        # 5. 负采样（排除所有已知正边：训练 + 验证 + 测试）
        # 关键：不能采到 val 或 test 的正边，否则会造成数据泄漏
        all_pos_lnc = np.concatenate([train_edges[0], val_edges[0], test_edges[0]])
        all_pos_drug = np.concatenate([train_edges[1], val_edges[1], test_edges[1]])
        all_pos_edges = (all_pos_lnc, all_pos_drug)
        
        neg_edges = self.neg_sampler.sample_negative_edges(
            all_pos_edges, n_lnc, n_drug, random_state=random_state
        )
        
        return {
            'fold': fold_idx,
            'train_edges': train_edges,
            'val_edges': val_edges,
            'test_edges': test_edges,
            'train_association_matrix': train_association_matrix,
            'lnc_graph': lnc_graph,
            'drug_graph': drug_graph,
            'bipartite_graph': bipartite_graph,
            'neg_edges': neg_edges,
        }

