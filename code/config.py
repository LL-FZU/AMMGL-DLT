from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import json
import os


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def project_path(*parts: str) -> str:
    return os.path.join(PROJECT_ROOT, *parts)


@dataclass
class DataConfig:
    """数据路径配置"""
    # lncRNA feature directories
    lnc_kmer2vec_dir: str = field(
        default_factory=lambda: project_path('datasets', 'features', 'lncRNA', 'Kmer2vec')
    )
    lnc_pseknc_dir: str = field(
        default_factory=lambda: project_path('datasets', 'features', 'lncRNA', 'pseknc')
    )
    
    # Drug feature directories
    drug_maccs_dir: str = field(
        default_factory=lambda: project_path('datasets', 'features', 'drug', 'maccs')
    )
    drug_graph_dir: str = field(
        default_factory=lambda: project_path('datasets', 'features', 'drug', 'graph')
    )
    
    # Drug-lncRNA association matrix
    association_matrix_path: str = field(
        default_factory=lambda: project_path(
            'datasets', 'raw', 'lncrna_drug_01matrix_ENSEMBL_ID_776_115.csv'
        )
    )


@dataclass
class KFoldConfig:
    """k-fold 交叉验证配置"""
    n_splits: int = 5
    shuffle: bool = True
    random_state: int = 42


@dataclass
class GraphConfig:
    """图构建配置"""
    # GIP 相似性计算
    use_gip: bool = True
    gip_gamma: float = 1.0  # GIP 高斯核的 gamma 参数
    
    # 同质图相似性阈值（可选，用于稀疏化）
    similarity_threshold: Optional[float] = None
    
    # 负采样
    neg_sample_ratio: float = 1.0  # 负样本与正样本的比例


@dataclass
class ModelConfig:
    """模型架构配置"""
    # 统一主干维度
    hidden_dim: int = 128
    
    # MAGIF 配置
    magif_out_dim: int = 128
    magif_dropout: float = 0.1
    
    # GCN 配置
    gcn_hidden_dim: int = 128
    gcn_num_layers: int = 2
    gcn_dropout: float = 0.05
    
    # HeteroGAT 配置
    gat_hidden_dim: int = 128
    gat_num_heads: int = 4
    gat_dropout: float = 0.1
    gat_num_layers: int = 2
    
    # Decoder 配置
    decoder_hidden_dim: int = 128
    decoder_dropout: float = 0.1
    
    # 通用
    activation: str = "relu"  # relu, elu, gelu
    use_batch_norm: bool = True
    use_layer_norm: bool = True


@dataclass
class TrainingConfig:
    """训练配置"""
    # 基础参数
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 5e-4
    weight_decay: float = 1e-5
    
    # 优化器
    optimizer: str = "adam"  # adam, adamw, sgd
    
    # 学习率调度
    use_scheduler: bool = True
    scheduler_type: str = "cosine"  # cosine, step, exponential
    scheduler_patience: int = 10
    
    # 早停
    use_early_stopping: bool = True
    early_stopping_patience: int = 20
    early_stopping_metric: str = "auc"  # auc, aupr, f1
    
    # 设备
    device: str = "cuda"  # cuda, cpu
    
    # 随机种子
    seed: int = 42
    
    # 日志
    log_interval: int = 10
    eval_interval: int = 1


@dataclass
class ExperimentConfig:
    """实验配置"""
    # 实验类型
    experiment_type: str = "magif_gat"  # magif_decoder, magif_gcn_decoder, magif_gcn_gat_decoder
    
    # 是否使用 GCN
    use_gcn: bool = True
    
    # 是否使用 HeteroGAT
    use_hetero_gat: bool = True
    
    # 是否使用 GIP 同质图
    use_gip_graph: bool = True
    
    # 评估指标
    eval_metrics: list = field(default_factory=lambda: ["auc", "aupr", "f1", "acc"])


@dataclass
class Config:
    """全局配置"""
    data: DataConfig = field(default_factory=DataConfig)
    kfold: KFoldConfig = field(default_factory=KFoldConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    # 输出目录（在 Config 级别）
    output_dir: str = "./results"
    
    def __post_init__(self):
        """初始化后创建输出目录"""
        os.makedirs(self.output_dir, exist_ok=True)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'data': self.data.__dict__,
            'kfold': self.kfold.__dict__,
            'graph': self.graph.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'experiment': self.experiment.__dict__,
            'output_dir': self.output_dir,
        }
    
    def save(self, path: str):
        """保存配置到 JSON"""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"Configuration saved: {path}")
    
    @classmethod
    def load(cls, path: str) -> 'Config':
        """从 JSON 加载配置"""
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        cfg = cls()
        # 简单的递归更新（生产环境可用更复杂的方式）
        for key, val in d.items():
            if key == 'output_dir':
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
    """获取默认配置"""
    return Config()
