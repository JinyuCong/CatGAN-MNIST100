from dataclasses import dataclass, field
import torch

@dataclass
class DataConfig:
    dataset_name: str = "ylecun/mnist"  # Nom du jeu de données
    num_classes: int = 10  # Nombre de classes du jeu de données
    n_per_class: int = 10  # Nombre d'échantillons par classe pour construire le jeu étiqueté
    sampling_seeds: list[int] = field(default_factory=lambda: [0, 1, 2])  # Graines d'échantillonnage
    
@dataclass
class TrainConfig:
    batch_size: int = 100
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    epochs: int = 1000  # 100 échantillons : seulement 2 pas par epoch, 2000 pas au total
    train_random_seeds: list[int] = field(default_factory=lambda: [3, 4, 5])
    
    baseline_lr: float = 1e-3
    gan_lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    
    ce_lambda: float = 1  # Coefficient du terme d'entropie croisée sur les données étiquetées
    ckpt_dir: str = "checkpoint/"