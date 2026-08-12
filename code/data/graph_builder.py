import numpy as np

from typing import Tuple, List, Set, Dict, Optional

from scipy.spatial.distance import pdist, squareform

from scipy.special import expit

import warnings


class GIPGraphBuilder:
    def __init__(self, gamma: float = 1.0, verbose: bool = True):

        self.gamma = gamma

        self.verbose = verbose

    def compute_gip_similarity(
        self, interaction_matrix: np.ndarray, axis: int = 0
    ) -> np.ndarray:

        if axis == 0:

            profiles = interaction_matrix

        elif axis == 1:

            profiles = interaction_matrix.T

        else:

            raise ValueError("axis 必须为 0 或 1")

        N = profiles.shape[0]

        sq_norms = np.sum(profiles ** 2, axis=1, keepdims=True)

        dist_sq = sq_norms + sq_norms.T - 2 * profiles @ profiles.T

        dist_sq = np.maximum(dist_sq, 0)

        avg_sq_norm = np.mean(sq_norms)

        if avg_sq_norm > 0:

            gamma_norm = self.gamma / avg_sq_norm

        else:

            gamma_norm = self.gamma

        similarity = np.exp(-gamma_norm * dist_sq)

        return similarity.astype(np.float32)

    def build_lnc_graph(
        self,
        association_matrix: np.ndarray,
        similarity_threshold: Optional[float] = None,
    ) -> np.ndarray:

        similarity = self.compute_gip_similarity(association_matrix, axis=0)

        np.fill_diagonal(similarity, 0)

        if similarity_threshold is not None:

            similarity[similarity < similarity_threshold] = 0

        if self.verbose:

            n_edges = np.sum(similarity > 0)

            print(f"[GIP] lncRNA 图：{similarity.shape[0]} 节点，{n_edges} 条边")

        return similarity

    def build_drug_graph(
        self,
        association_matrix: np.ndarray,
        similarity_threshold: Optional[float] = None,
    ) -> np.ndarray:

        similarity = self.compute_gip_similarity(association_matrix, axis=1)

        np.fill_diagonal(similarity, 0)

        if similarity_threshold is not None:

            similarity[similarity < similarity_threshold] = 0

        if self.verbose:

            n_edges = np.sum(similarity > 0)

            print(f"[GIP] drug 图：{similarity.shape[0]} 节点，{n_edges} 条边")

        return similarity


class BipartiteGraphBuilder:
    def __init__(self, verbose: bool = True):

        self.verbose = verbose

    def build_bipartite_graph(
        self, train_edges: Tuple[np.ndarray, np.ndarray], n_lnc: int, n_drug: int
    ) -> Dict[str, np.ndarray]:

        lnc_idx, drug_idx = train_edges

        lnc_to_drug = np.zeros((n_lnc, n_drug), dtype=np.float32)

        lnc_to_drug[lnc_idx, drug_idx] = 1.0

        drug_to_lnc = lnc_to_drug.T

        edge_index = np.stack([lnc_idx, drug_idx], axis=0)

        if self.verbose:

            print(
                f"[BipartiteGraph] {n_lnc} lncRNA - {n_drug} drug，{len(lnc_idx)} 条训练边"
            )

        return {
            "lnc_to_drug": lnc_to_drug,
            "drug_to_lnc": drug_to_lnc,
            "edge_index": edge_index,
        }


class NegativeSampler:
    def __init__(
        self,
        neg_sample_ratio: float = 1.0,
        strategy: str = "random",
        verbose: bool = True,
    ):

        self.neg_sample_ratio = neg_sample_ratio

        self.strategy = strategy

        self.verbose = verbose

    def sample_negative_edges(
        self,
        positive_edges: Tuple[np.ndarray, np.ndarray],
        n_lnc: int,
        n_drug: int,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:

        np.random.seed(random_state)

        lnc_idx, drug_idx = positive_edges

        n_pos = len(lnc_idx)

        n_neg = int(n_pos * self.neg_sample_ratio)

        pos_set = set(zip(lnc_idx, drug_idx))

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

        return (
            np.array(neg_lnc_idx, dtype=np.int64),
            np.array(neg_drug_idx, dtype=np.int64),
        )


class KFoldSplitter:
    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: int = 42,
        verbose: bool = True,
    ):

        self.n_splits = n_splits

        self.shuffle = shuffle

        self.random_state = random_state

        self.verbose = verbose

    def split(
        self,
        positive_edges: Tuple[np.ndarray, np.ndarray],
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> List[Dict]:

        lnc_idx, drug_idx = positive_edges

        n_edges = len(lnc_idx)

        if self.shuffle:

            np.random.seed(self.random_state)

            perm = np.random.permutation(n_edges)

            lnc_idx = lnc_idx[perm]

            drug_idx = drug_idx[perm]

        fold_size = n_edges // self.n_splits

        splits = []

        for fold in range(self.n_splits):

            test_start = fold * fold_size

            test_end = test_start + fold_size if fold < self.n_splits - 1 else n_edges

            test_lnc = lnc_idx[test_start:test_end]

            test_drug = drug_idx[test_start:test_end]

            train_val_lnc = np.concatenate([lnc_idx[:test_start], lnc_idx[test_end:]])

            train_val_drug = np.concatenate(
                [drug_idx[:test_start], drug_idx[test_end:]]
            )

            n_train_val = len(train_val_lnc)

            n_train = int(n_train_val * train_ratio / (train_ratio + val_ratio))

            train_lnc = train_val_lnc[:n_train]

            train_drug = train_val_drug[:n_train]

            val_lnc = train_val_lnc[n_train:]

            val_drug = train_val_drug[n_train:]

            splits.append(
                {
                    "fold": fold,
                    "train_edges": (train_lnc, train_drug),
                    "val_edges": (val_lnc, val_drug),
                    "test_edges": (test_lnc, test_drug),
                }
            )

            if self.verbose:

                print(
                    f"[Fold {fold}] train={len(train_lnc)}, val={len(val_lnc)}, test={len(test_lnc)}"
                )

        return splits


class GraphBuilder:
    def __init__(
        self,
        gip_gamma: float = 1.0,
        similarity_threshold: Optional[float] = None,
        neg_sample_ratio: float = 1.0,
        n_splits: int = 5,
        verbose: bool = True,
    ):

        self.gip_builder = GIPGraphBuilder(gamma=gip_gamma, verbose=verbose)

        self.bipartite_builder = BipartiteGraphBuilder(verbose=verbose)

        self.neg_sampler = NegativeSampler(
            neg_sample_ratio=neg_sample_ratio, verbose=verbose
        )

        self.kfold_splitter = KFoldSplitter(n_splits=n_splits, verbose=verbose)

        self.similarity_threshold = similarity_threshold

        self.verbose = verbose

    def build_fold_graphs(
        self,
        association_matrix: np.ndarray,
        fold_idx: int = 0,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        random_state: int = 42,
    ) -> Dict:

        n_lnc, n_drug = association_matrix.shape

        pos_edges = np.where(association_matrix > 0)

        splits = self.kfold_splitter.split(pos_edges, train_ratio, val_ratio)

        split_info = splits[fold_idx]

        train_edges = split_info["train_edges"]

        val_edges = split_info["val_edges"]

        test_edges = split_info["test_edges"]

        train_association_matrix = np.zeros_like(association_matrix, dtype=np.float32)

        train_lnc_idx, train_drug_idx = train_edges

        # Rebuild graph inputs from training positives only.
        train_association_matrix[train_lnc_idx, train_drug_idx] = 1.0

        lnc_graph = self.gip_builder.build_lnc_graph(
            train_association_matrix, similarity_threshold=self.similarity_threshold
        )

        drug_graph = self.gip_builder.build_drug_graph(
            train_association_matrix, similarity_threshold=self.similarity_threshold
        )

        bipartite_graph = self.bipartite_builder.build_bipartite_graph(
            train_edges, n_lnc, n_drug
        )

        all_pos_lnc = np.concatenate([train_edges[0], val_edges[0], test_edges[0]])

        all_pos_drug = np.concatenate([train_edges[1], val_edges[1], test_edges[1]])

        all_pos_edges = (all_pos_lnc, all_pos_drug)

        neg_edges = self.neg_sampler.sample_negative_edges(
            all_pos_edges, n_lnc, n_drug, random_state=random_state
        )

        return {
            "fold": fold_idx,
            "train_edges": train_edges,
            "val_edges": val_edges,
            "test_edges": test_edges,
            "train_association_matrix": train_association_matrix,
            "lnc_graph": lnc_graph,
            "drug_graph": drug_graph,
            "bipartite_graph": bipartite_graph,
            "neg_edges": neg_edges,
        }
