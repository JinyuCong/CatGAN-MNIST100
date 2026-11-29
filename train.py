import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import random

from config import DataConfig, TrainConfig
from model import Discriminator, Generator
from prepare_dataset import build_dataset

data_cfg = DataConfig()
train_cfg = TrainConfig()

def seed_everything(seed: int, deterministic: bool = True):
    """Fixe la graine utilisée pendant l'entraînement : avec la même graine, les paramètres du modèle et les résultats sont quasiment identiques

    Args:
        seed (int, optional): Graine
        deterministic (bool, optional): Rendre cudnn déterministe ou non
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Fixe la graine de tous les GPU en multi-GPU

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def train_baseline():
    """Entraîne la baseline avec le seul Discriminator, sur trois graines d'entraînement et trois graines d'échantillonnage ; on obtient neuf accuracy de test dont on calcule la moyenne et l'écart-type
    """
    all_test_acc = []
    
    # Fixe la graine du modèle et la graine d'échantillonnage des données
    for samp_seed in data_cfg.sampling_seeds:
        labeled_train_ds, _, test_ds = build_dataset(samp_seed)
        print(f"Length of labeled train data: {len(labeled_train_ds)}, test data: {len(test_ds)}")
        for train_seed in train_cfg.train_random_seeds:
            seed_everything(train_seed)
            print(f"Train seed: {train_seed}, sampling seed: {samp_seed}")

            train_loader = DataLoader(labeled_train_ds, batch_size=train_cfg.batch_size, shuffle=True)
            test_loader = DataLoader(test_ds, batch_size=train_cfg.batch_size)
            
            # La baseline utilise le même modèle que le Discriminator
            cnn = Discriminator().to(train_cfg.device)
            optimizer = torch.optim.Adam(cnn.parameters(), lr=train_cfg.baseline_lr)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.8)
            
            for epoch in range(train_cfg.epochs):
                epoch_loss = 0.0
                train_correct = 0
                cnn.train()
                for batch in train_loader:
                    train_img, train_label = batch["image"].to(train_cfg.device), batch["label"].to(train_cfg.device)
                    
                    train_logits = cnn(train_img)
                    loss = F.cross_entropy(train_logits, train_label)
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    train_probs = F.softmax(train_logits, dim=-1)
                    train_pred = torch.argmax(train_probs, dim=-1)
                    train_correct += (train_pred == train_label).sum().item()
                
                scheduler.step()
                
                epoch_loss /= len(train_loader)
                epoch_acc = train_correct / len(labeled_train_ds)
                if (epoch + 1) % 100 == 0:  # Affiche la loss et l'acc d'entraînement toutes les 100 epochs
                    print(f"    epoch {epoch + 1} | loss: {epoch_loss:.3f}, train accuracy: {epoch_acc:.3f}")

            test_correct = 0
            cnn.eval()
            with torch.no_grad():
                for test_batch in test_loader:
                    test_img, test_label = test_batch["image"].to(train_cfg.device), test_batch["label"].to(train_cfg.device)
                    
                    test_logits = cnn(test_img)
                    test_probs = F.softmax(test_logits, dim=-1)
                    test_pred = torch.argmax(test_probs, dim=-1)
                    test_correct += (test_pred == test_label).sum().item()
                    
            test_acc = test_correct / len(test_ds)
            all_test_acc.append(test_acc)
            print(f"test accuracy: {test_acc:.3f}")
    
    # Affiche la moyenne et l'écart-type de l'acc de test sur toutes les graines
    print(f"Test accuracy mean: {np.mean(all_test_acc):.4f}, std: {np.std(all_test_acc):.4f}")


def train_cat_gan():
    labeled_train_ds, unlabeled_train_ds, test_ds = build_dataset(0)
    print(f"Length of labeled train data: {len(labeled_train_ds)}, "
          f"unlabeled train data: {len(unlabeled_train_ds)}, "
          f"test data: {len(test_ds)}")

    # dataloader avec étiquette, qui a un seul batch: {"image": (100, 1, 28, 28), "label": (100,)}
    lb_train_loader = DataLoader(labeled_train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    # dataloader non étiquette, qui a 599 batch: {"image": (100, 1, 28, 28)}
    unlb_train_loader = DataLoader(unlabeled_train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    # test dataloader, 100 batch: {"image": (100, 1, 28, 28), "label": (100,)}
    test_loader = DataLoader(test_ds, batch_size=train_cfg.batch_size)
    
    
    
if __name__ == "__main__":
    train_cat_gan()