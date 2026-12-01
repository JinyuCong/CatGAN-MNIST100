import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, DatasetDict
import numpy as np

from config import cfg


class Mnist100Dataset(Dataset):
    """Ensemble de données d'entraînement : lorsqu'aucune étiquette n'est fournie, 
    il s'agit d'un ensemble d'entraînement non étiqueté qui renvoie uniquement des images ; 
    lorsqu'une étiquette est fournie, il renvoie à la fois l'image et l'étiquette.
    """
    def __init__(self, images: torch.Tensor, labels: torch.Tensor|None = None):
        super().__init__()
        self.images = images
        self.labels = labels
        
    def __len__(self):
        return self.images.size(0)
    
    def __getitem__(self, index):
        if self.labels is None:
            return {"image": self.images[index]}
        else:
            return {"image": self.images[index], "label": self.labels[index]}
    
    
def sample_by_label(images: np.ndarray, labels: np.ndarray, sampling_seed: int,
                    num_classes: int = 10, n_per_class: int = 10) -> tuple[np.ndarray, ...]:
    """Échantillonne aléatoirement chaque classe : les données tirées sont étiquetées, le reste de la classe est non étiqueté

    Args:
        images (np.ndarray): Matrice d'images déjà convertie en numpy array
        labels (np.ndarray): Étiquettes de classe des images, converties en numpy array
        sampling_seed (int): Graine aléatoire pour l'échantillonnage des données
        num_classes (int, optional): Nombre de classes. Defaults to 10.
        n_per_class (int, optional): Nombre d'échantillons par classe. Defaults to 10.
        
    Returns:
        tuple[np.ndarray, ...]: images étiquetées, étiquettes des images étiquetées, images non étiquetées
    """
    _, w, h = images.shape
    
    img_with_l, img_no_l  = np.empty((0, w, h)), np.empty((0, w, h))
    sampled_l = []
    rng = np.random.default_rng(seed=sampling_seed)
    for k in range(num_classes):
        cls_mask = (labels == k)  # Masque de chaque classe
        cls_img = images[cls_mask, ...]  # Images de cette classe
        chosen_idx = rng.choice(cls_img.shape[0], size=n_per_class, replace=False)  # Indices des images sélectionnées dans cette classe
        chosen_mask = np.isin(np.arange(cls_img.shape[0]), chosen_idx)  # Convertit les indices sélectionnés en masque
        
        img_with_l = np.concatenate([img_with_l, cls_img[chosen_mask, ...]], axis=0)  # Ajoute les images sélectionnées à l'ensemble étiqueté
        img_no_l = np.concatenate([img_no_l, cls_img[~chosen_mask, ...]], axis=0)  # Ajoute les images non sélectionnées à l'ensemble non étiqueté
        sampled_l += [k] * n_per_class  # Ajoute les étiquettes
    sampled_l = np.array(sampled_l)
    
    return img_with_l, sampled_l, img_no_l


def build_dataset(sampling_seed: int) -> tuple[Mnist100Dataset, ...]:
    """Construit les jeux de données : 100 exemples d'entraînement étiquetés, l'entraînement non étiqueté et le test étiqueté ; pixels normalisés dans [0, 1]
    
    Args:
        sampling_seed (int): Graine aléatoire pour l'échantillonnage des données

    Returns:
        tuple[Mnist100Dataset, ...]: entraînement étiqueté (100 exemples), entraînement non étiqueté, test étiqueté
    """
    raw_ds = load_dataset(cfg.data.dataset_name)
    train_set, test_set = raw_ds["train"], raw_ds["test"]
    
    train_images = np.array([np.array(row["image"]) for row in train_set])  # (60000, 28, 28)
    train_labels = np.array([row["label"] for row in train_set])  # (60000,)
    
    test_images = np.array([np.array(row["image"]) for row in test_set])  # (10000, 28, 28)
    test_labels = np.array([row["label"] for row in test_set])  # (10000,)
    
    # tire 100 exemples étiquetés de l'entraînement, le reste est non étiqueté
    labeled_img, labels, unlabeled_img = sample_by_label(train_images, train_labels, sampling_seed=sampling_seed,
                                                     num_classes=cfg.data.num_classes, n_per_class=cfg.data.n_per_class)
    
    labeled_img = torch.tensor(labeled_img, dtype=torch.float32).unsqueeze(1) / 255.0
    labels = torch.tensor(labels, dtype=torch.int64)
    unlabeled_img = torch.tensor(unlabeled_img, dtype=torch.float32).unsqueeze(1) / 255.0
    test_images = torch.tensor(test_images, dtype=torch.float32).unsqueeze(1) / 255.0
    test_labels = torch.tensor(test_labels, dtype=torch.int64)
    
    assert labeled_img.size() == torch.Size([100, 1, 28, 28])
    assert labels.size() == torch.Size([100,])
    assert unlabeled_img.size() == torch.Size([59900, 1, 28, 28])
    assert test_images.size() == torch.Size([10000, 1, 28, 28])
    assert test_labels.size() == torch.Size([10000,])
    
    labeled_train_ds = Mnist100Dataset(labeled_img, labels)
    unlabeled_train_ds = Mnist100Dataset(unlabeled_img)
    test_ds = Mnist100Dataset(test_images, test_labels)
    
    return labeled_train_ds, unlabeled_train_ds, test_ds
    