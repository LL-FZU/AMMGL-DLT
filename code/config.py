from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import json
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def project_path(*parts: str) -> str:
    return os.path.join(PROJECT_ROOT, *parts)


@dataclass
class DataConfig:

    lnc_kmer2vec_dir: str = field(
        default_factory=lambda: project_path(
            "datasets", "features", "lncRNA", "Kmer2vec"
        )
    )
    lnc_pseknc_dir: str = field(
        default_factory=lambda: project_path("datasets", "features", "lncRNA", "pseknc")
    )

    drug_maccs_dir: str = field(
        default_factory=lambda: project_path("datasets", "features", "drug", "maccs")
    )
    drug_graph_dir: str = field(
        default_factory=lambda: project_path("datasets", "features", "drug", "graph")
    )

    association_matrix_path: str = field(
        default_factory=lambda: project_path(
            "datasets", "raw", "lncrna_drug_01matrix_ENSEMBL_ID_776_115.csv"
        )
    )


@dataclass
class KFoldConfig:

    n_splits: int = 5
    shuffle: bool = True
    random_state: int = 42


@dataclass
class GraphConfig:

    propagation: str = "masked"
    use_gip: bool = True
    gip_gamma: float = 1.0

    similarity_threshold: Optional[float] = None

    neg_sample_ratio: float = 1.0


@dataclass
class ModelConfig:

    hidden_dim: int = 128

    magif_out_dim: int = 128
    magif_dropout: float = 0.1

    gcn_hidden_dim: int = 128
    gcn_num_layers: int = 2
    gcn_dropout: float = 0.1

    gat_hidden_dim: int = 128
    gat_num_heads: int = 4
    gat_dropout: float = 0.1
    gat_num_layers: int = 2

    decoder_hidden_dim: int = 128
    decoder_dropout: float = 0.1

    activation: str = "relu"
    use_batch_norm: bool = True
    use_layer_norm: bool = True


@dataclass
class TrainingConfig:

    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 5e-4
    weight_decay: float = 1e-5

    optimizer: str = "adam"

    use_scheduler: bool = False
    scheduler_type: str = "cosine"
    scheduler_patience: int = 10

    use_early_stopping: bool = True
    early_stopping_patience: int = 20
    early_stopping_metric: str = "aupr"

    device: str = "cuda"

    seed: int = 42

    log_interval: int = 10
    eval_interval: int = 1


@dataclass
class ExperimentConfig:

    experiment_type: str = "magif_gat"

    use_gcn: bool = True

    use_hetero_gat: bool = True

    use_gip_graph: bool = True

    eval_metrics: list = field(default_factory=lambda: ["auc", "aupr", "f1", "acc"])


@dataclass
class Config:

    data: DataConfig = field(default_factory=DataConfig)
    kfold: KFoldConfig = field(default_factory=KFoldConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    output_dir: str = "./results"

    def __post_init__(self):

        os.makedirs(self.output_dir, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:

        return {
            "data": self.data.__dict__,
            "kfold": self.kfold.__dict__,
            "graph": self.graph.__dict__,
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "experiment": self.experiment.__dict__,
            "output_dir": self.output_dir,
        }

    def save(self, path: str):

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"Configuration saved: {path}")

    @classmethod
    def load(cls, path: str) -> "Config":

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        cfg = cls()

        if "graph" in d and "propagation" not in d["graph"]:
            cfg.graph.propagation = "legacy"  # archived configurations
        for key, val in d.items():
            if key == "output_dir":
                cfg.output_dir = val
            elif hasattr(cfg, key):
                sub_cfg = getattr(cfg, key)
                if isinstance(sub_cfg, dict):
                    sub_cfg.update(val)
                else:
                    for k, v in val.items():
                        if hasattr(sub_cfg, k):
                            setattr(sub_cfg, k, v)
        return cfg


def get_default_config() -> Config:

    return Config()
