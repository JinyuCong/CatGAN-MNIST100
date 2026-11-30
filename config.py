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
    baseline_epochs: int = 1000  # epochs pour le baseline
    gan_epochs: int = 10  # epochs pour GAN
    train_random_seeds: list[int] = field(default_factory=lambda: [3, 4, 5])
    
    baseline_lr: float = 1e-3  # learn rate pour baseline
    gan_lr: float = 2e-4  # learn rate pour CatGAN
    beta1: float = 0.5
    beta2: float = 0.999
    
    ce_lambda: float = 1  # Coefficient du terme d'entropie croisée sur les données étiquetées
    z_dim: int = 128  # Dimensions du bruit utilisé pour générer des images
    ckpt_dir: str = "checkpoint/"