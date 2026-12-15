import numpy as np

from typing import Tuple, List, Dict, Optional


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

        """Sample unique unknowns from the complement of ALL known positives."""
        flat = np.ravel_multi_index(positive_edges, (n_lnc, n_drug))
        mask = np.ones(n_lnc * n_drug, dtype=bool)
        mask[flat] = False
        candidates = np.flatnonzero(mask)
        size = int(len(flat) * self.neg_sample_ratio)
        if not 0 < size <= len(candidates):
            raise ValueError(f"Requested {size} negatives from {len(candidates)} unknown pairs")
        sampled = np.random.default_rng(random_state).choice(candidates, size, replace=False)
        return np.unravel_index(sampled, (n_lnc, n_drug))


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

        n = len(positive_edges[0])
        if not 2 <= self.n_splits <= n or train_ratio <= 0 or val_ratio < 0:
            raise ValueError("Invalid k-fold configuration")
        # Use one permutation for all outer folds. Shuffle each inner pool separately.
        order = np.arange(n)
        rng = np.random.default_rng(self.random_state)
        if self.shuffle:
            rng.shuffle(order)
        chunks = np.array_split(order, self.n_splits)
        result = []
        for fold, test in enumerate(chunks):
            pool = np.concatenate(chunks[:fold] + chunks[fold + 1:])
            if self.shuffle:
                rng.shuffle(pool)
            n_val = round(len(pool) * val_ratio / (train_ratio + val_ratio))
            if (val_ratio and not n_val) or n_val == len(pool):
                raise ValueError("Too few pairs for a nonempty inner split")
            indices = {"train": pool[n_val:], "val": pool[:n_val], "test": test}
            result.append({
                "fold": fold,
                "indices": indices,
                **{name + "_edges": tuple(x[idx] for x in positive_edges)
                   for name, idx in indices.items()},
            })
        return result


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

        self.n_splits = n_splits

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

        if self.neg_sampler.neg_sample_ratio != 1.0:
            raise ValueError("The fixed evaluation protocol requires a 1:1 ratio")
        if not np.isin(association_matrix, [0, 1]).all():
            raise ValueError("Expected a binary association matrix")
        split_seed, sample_seed = np.random.SeedSequence(random_state).spawn(2)
        splitter = KFoldSplitter(self.n_splits, random_state=split_seed, verbose=self.verbose)
        splits = splitter.split(pos_edges, train_ratio, val_ratio)
        if not 0 <= fold_idx < self.n_splits:
            raise ValueError("Fold index out of range")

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

        # A repeat has one fixed negative pool. Apply the same disjoint index
        # partition to each class, so every pair is tested once per repeat.
        negatives = self.neg_sampler.sample_negative_edges(
            pos_edges, n_lnc, n_drug, random_state=sample_seed
        )
        pairs = {}
        for name, idx in split_info["indices"].items():
            i, j = (np.concatenate((pos[idx], neg[idx]))
                    for pos, neg in zip(pos_edges, negatives))
            labels = np.repeat(np.array([1, 0], dtype=np.float32), len(idx))
            pairs[name] = (i, j, labels)
        return {
            "pairs": pairs,
            "train_edges": train_edges,
            "val_edges": val_edges,
            "test_edges": test_edges,
            "train_association_matrix": train_association_matrix,
            "lnc_graph": lnc_graph,
            "drug_graph": drug_graph,
            "bipartite_graph": bipartite_graph,
            "neg_edges": negatives,
        }
