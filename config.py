from dataclasses import dataclass

@dataclass
class DataConfig:
    dataset_name: str = "ylecun/mnist"  # 数据集名称
    num_classes: int = 10  # 数据集类别数
    n_per_class: int = 10  # 构造有标签数据集时每一类的采样数
    sampling_seed: int = 0  # 采样种子
    
    