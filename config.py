from dataclasses import dataclass, field, fields, is_dataclass
import torch

@dataclass
class DataConfig:
    dataset_name: str = "ylecun/mnist"  # nom du jeu de données
    num_classes: int = 10  # nombre de classes du jeu de données
    n_per_class: int = 10  # nombre d'échantillons par classe pour construire le jeu étiqueté
    sampling_seeds: list[int] = field(default_factory=lambda: [0, 1, 2])  # graines d'échantillonnage
    
    
@dataclass
class TrainConfig:
    batch_size: int = 100
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    baseline_epochs: int = 1000  # epochs pour la baseline
    gan_epochs: int = 10  # epochs pour GAN
    train_random_seeds: list[int] = field(default_factory=lambda: [3, 4, 5])
    
    baseline_lr: float = 1e-3  # taux d'apprentissage de la baseline
    gan_lr: float = 2e-4  # taux d'apprentissage de CatGAN
    beta1: float = 0.5
    beta2: float = 0.999
    ce_lambda: float = 1.0  # coefficient du terme d'entropie croisée sur les données étiquetées
    
    log_dir: str = "logs/"
    results_dir: str = "results/"  # json des résultats (acc, historique des entropies)
    fig_dir: str = "figures/"  # figures et images générées
    sample_epochs: list[int] = field(default_factory=lambda: [1, 5])  # epochs où l'on enregistre des images générées (la dernière epoch est toujours enregistrée)
    
    
@dataclass
class ModelConfig:
    z_dim: int = 128  # dimensions du bruit utilisé pour générer des images
    noise_std: float = 0.1
    

@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    

def apply_args(cfg, args):
    """Copie les arguments de la ligne de commande dans cfg (récursivement dans les sous-configs).
    Les champs sans argument correspondant gardent leur valeur par défaut.
    """
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if is_dataclass(value):
            apply_args(value, args)
        elif hasattr(args, f.name):
            setattr(cfg, f.name, getattr(args, f.name))


cfg = Config()