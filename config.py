from dataclasses import dataclass
import torch

@dataclass
class DataConfig:
    dataset_name: str = "ylecun/mnist"  # 数据集名称
    num_classes: int = 10  # 数据集类别数
    n_per_class: int = 10  # 构造有标签数据集时每一类的采样数
    sampling_seed: int = 0  # 采样种子
    
@dataclass
class TrainConfig:
    batch_size: int = 64
    shuffle: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    epochs: int = 100
    
    baseline_lr: float = 1e-3
    gan_lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    
    ce_lambda: float = 1  # 有标签的交叉熵项的系数
    ckpt_dir: str = "checkpoint/"