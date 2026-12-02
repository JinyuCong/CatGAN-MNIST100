import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import os
from sklearn.metrics import confusion_matrix

from config import cfg
from model import Discriminator, Generator
from prepare_dataset import build_dataset
from utils import seed_everything, get_logger, save_json, save_generated_samples, ENTROPY_KEYS

baseline_logger = get_logger(name="baseline", log_dir=cfg.train.log_dir)
gan_logger = get_logger(name="catgan", log_dir=cfg.train.log_dir)


def train_baseline():
    """Entraîne la baseline avec le seul Discriminator, sur trois graines d'entraînement 
    et trois graines d'échantillonnage ; on obtient neuf accuracy de test dont on calcule 
    la moyenne et l'écart-type
    """
    all_test_acc = []
    
    # Fixe la graine du modèle et la graine d'échantillonnage des données
    for samp_seed in cfg.data.sampling_seeds:
        labeled_train_ds, _, test_ds = build_dataset(samp_seed)
        baseline_logger.info(f"Length of labeled train data: {len(labeled_train_ds)}, test data: {len(test_ds)}")
        for train_seed in cfg.train.train_random_seeds:
            seed_everything(train_seed)
            baseline_logger.info(f"Train seed: {train_seed}, sampling seed: {samp_seed}")

            train_loader = DataLoader(labeled_train_ds, batch_size=cfg.train.batch_size, shuffle=True)
            test_loader = DataLoader(test_ds, batch_size=cfg.train.batch_size)
            
            # La baseline utilise le même modèle que le Discriminator
            cnn = Discriminator(noise_std=cfg.model.noise_std).to(cfg.train.device)
            optimizer = torch.optim.Adam(cnn.parameters(), lr=cfg.train.baseline_lr)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.8)
            
            for epoch in range(cfg.train.baseline_epochs):
                epoch_loss = 0.0
                train_correct = 0
                cnn.train()
                for batch in train_loader:
                    train_img, train_label = batch["image"].to(cfg.train.device), batch["label"].to(cfg.train.device)
                    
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
                    baseline_logger.info(f"Epoch {epoch + 1} | loss: {epoch_loss:.3f}, train accuracy: {epoch_acc:.3f}")

            test_correct = 0
            cnn.eval()
            with torch.no_grad():
                for test_batch in test_loader:
                    test_img, test_label = test_batch["image"].to(cfg.train.device), test_batch["label"].to(cfg.train.device)
                    
                    test_logits = cnn(test_img)
                    test_probs = F.softmax(test_logits, dim=-1)
                    test_pred = torch.argmax(test_probs, dim=-1)
                    test_correct += (test_pred == test_label).sum().item()
                    
            test_acc = test_correct / len(test_ds)
            all_test_acc.append(test_acc)
            baseline_logger.info(f"Test accuracy: {test_acc:.3f}")
    
    # Affiche la moyenne et l'écart-type de l'acc de test sur toutes les graines
    baseline_logger.info(f"Test accuracy mean: {np.mean(all_test_acc):.4f}, std: {np.std(all_test_acc):.4f}")
    save_json(all_test_acc, os.path.join(cfg.train.results_dir, "baseline_acc.json"))


def cond_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropie conditionnelle (entropie de l'information après passage par le discriminateur)

    Args:
        logits (torch.Tensor): Les logits générés par le discriminateur, de forme (B, 10)

    Returns:
        torch.Tensor: Entropie conditionnelle = moyenne de l'entropie d'information des logits de chaque groupe du batch
    """
    log_p = F.log_softmax(logits, dim=-1)  # Utiliser log_softmax pour éviter le débordement vers le bas
    return -(log_p.exp() * log_p).sum(dim=-1).mean()


def marginal_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropie marginale (entropie de la moyenne des probabilités dans un lot)

    Args:
        logits (torch.Tensor): Les logits générés par le discriminateur, de forme (B, 10)

    Returns:
        torch.Tensor: Entropie marginale
    """
    p = F.softmax(logits, dim=-1).mean(dim=0)
    return -(p * torch.log(p + 1e-8)).sum()
    
    
    
def compute_loss_disc(disc: Discriminator, lb_img: torch.Tensor, unlb_img: torch.Tensor, 
                      lb_labels: torch.Tensor, fake_img: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Calculer la perte du discriminateur

    Args:
        disc (Discriminator): discriminateur
        lb_img (torch.Tensor): Images avec des étiquettes
        unlb_img (torch.Tensor): Images sans étiquettes
        lb_labels (torch.Tensor): Étiquettes associées aux images
        fake_img (torch.Tensor): Images fausses générées par le générateur

    Returns:
        tuple[torch.Tensor, ...]: 
            Perte du discriminateur, 
            entropie conditionnelle des images vraies, 
            entropie marginale des images vraies, 
            entropie conditionnelle des images fausses, 
            entropie croisée des images étiquetées
    """
    real_logits = disc(unlb_img)
    fake_logits = disc(fake_img)
    
    H_real = cond_entropy(real_logits)  # Entropie conditionnelle des données réelles
    H_marg_real = marginal_entropy(real_logits)  # Entropie marginale des données réelles
    H_fake = cond_entropy(fake_logits)  # Entropie conditionnelle des données fictives
    
    lb_logits = disc(lb_img)
    CE = F.cross_entropy(lb_logits, lb_labels)  # Calculer directement les termes d'entropie croisée à partir des données étiquetées
    
    L_disc = -(H_marg_real - H_real + H_fake) + cfg.train.ce_lambda * CE
    
    return L_disc, H_real, H_marg_real, H_fake, CE


def compute_loss_gen(disc: Discriminator, fake_img: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Calculer la perte du générateur

    Args:
        disc (Discriminator): Discriminateur
        fake_img (torch.Tensor): Images fausses générées par le générateur

    Returns:
        tuple[torch.Tensor, ...]: 
            Perte du générateur, 
            entropie conditionnelle des images synthétiques, 
            entropie des contours des images synthétiques
    """
    fake_logits = disc(fake_img)  # (100, 10)
    
    H_fake = cond_entropy(fake_logits)
    H_marg_fake = marginal_entropy(fake_logits)
    
    L_gen = -H_marg_fake + H_fake
    
    return L_gen, H_fake, H_marg_fake


def train_cat_gan() -> None:
    """Entraîner CatGAN
    """
    all_test_acc = []
    all_history = []  # Historique des entropies, une entrée par graine
    all_cm = []  # Matrices de confusion pour tous les graines
    
    # Fixe la graine du modèle et la graine d'échantillonnage des données
    for samp_seed in cfg.data.sampling_seeds:
        labeled_train_ds, unlabeled_train_ds, test_ds = build_dataset(samp_seed)
        gan_logger.info(f"Length of labeled train data: {len(labeled_train_ds)}, "
            f"unlabeled train data: {len(unlabeled_train_ds)}, "
            f"test data: {len(test_ds)}")
        for train_seed in cfg.train.train_random_seeds:
            seed_everything(train_seed)
            gan_logger.info(f"Train seed: {train_seed}, sampling seed: {samp_seed}")
            
            # dataloader avec étiquette, qui a un seul batch: {"image": (100, 1, 28, 28), "label": (100,)}
            lb_train_loader = DataLoader(labeled_train_ds, batch_size=cfg.train.batch_size, shuffle=True)
            # dataloader non étiquette, qui a 599 batch: {"image": (100, 1, 28, 28)}
            unlb_train_loader = DataLoader(unlabeled_train_ds, batch_size=cfg.train.batch_size, shuffle=True)
            # test dataloader, 100 batch: {"image": (100, 1, 28, 28), "label": (100,)}
            test_loader = DataLoader(test_ds, batch_size=cfg.train.batch_size)
            
            disc = Discriminator(cfg.model.noise_std).to(cfg.train.device)  # discriminator
            gen = Generator(z_dim=cfg.model.z_dim).to(cfg.train.device)  # generator
            
            lb_train_data = next(iter(lb_train_loader))  # Comme la valeur de `batch_size` est définie sur 100, le loader étiqueté ne contient qu'un seul batch
            lb_img, lb_labels = lb_train_data["image"].to(cfg.train.device), lb_train_data["label"].to(cfg.train.device)  # (100, 1, 28, 28) (100,)
            
            disc_optimizer = torch.optim.Adam(disc.parameters(), lr=cfg.train.gan_lr, betas=(cfg.train.beta1, cfg.train.beta2))
            gen_optimizer = torch.optim.Adam(gen.parameters(), lr=cfg.train.gan_lr, betas=(cfg.train.beta1, cfg.train.beta2))
            
            # Bruit fixe pour comparer les images générées d'une epoch à l'autre
            fixed_z = torch.rand((64, cfg.model.z_dim), device=cfg.train.device)
            history = {key: [] for key in ENTROPY_KEYS}  # Entropies moyennes de chaque epoch
            
            disc.train()
            gen.train()
            for epoch in range(cfg.train.gan_epochs):
                L_D, L_G, L_CE = 0.0, 0.0, 0.0
                H_marg_real, H_marg_fake, H_real, H_fake = 0.0, 0.0, 0.0, 0.0
                for batch in unlb_train_loader:
                    unlb_img = batch["image"].to(cfg.train.device)
                    
                    # ---- Mettre à jour D ----
                    z = torch.rand((cfg.train.batch_size, cfg.model.z_dim), device=cfg.train.device)  # bruit (100, 128)
                    with torch.no_grad():  # Geler le gradient vers G, ne mettre à jour que D
                        fake_img = gen(z)  # Images fausses générées par G (100, 1, 28, 28)
                    disc_optimizer.zero_grad()
                    loss_disc_b, H_real_b, H_marg_real_b, H_fake_b, CE_b = compute_loss_disc(disc, lb_img, unlb_img, lb_labels, fake_img)
                    loss_disc_b.backward()
                    disc_optimizer.step()

                    # ---- Mettre à jour G ----
                    disc.requires_grad_(False)  # Geler le gradient vers D et ne mettre à jour que G
                    z = torch.rand((cfg.train.batch_size, cfg.model.z_dim), device=cfg.train.device)  # bruit (100, 128)
                    fake_img = gen(z)
                    gen_optimizer.zero_grad()
                    loss_gen_b, H_fake_b, H_marg_fake_b = compute_loss_gen(disc, fake_img)
                    loss_gen_b.backward()
                    gen_optimizer.step()
                    disc.requires_grad_(True)  # Réactiver le gradient vers D
                    
                    # ---- Les critères ----
                    L_D += loss_disc_b.item()
                    L_G += loss_gen_b.item()
                    L_CE += CE_b.item()
                    
                    H_marg_real += H_marg_real_b.item()
                    H_marg_fake += H_marg_fake_b.item()
                    H_real += H_real_b.item()
                    H_fake += H_fake_b.item()
                
                L_D /= len(unlb_train_loader)
                L_G /= len(unlb_train_loader)
                L_CE /= len(unlb_train_loader)
                H_marg_real /= len(unlb_train_loader)
                H_marg_fake /= len(unlb_train_loader)
                H_real /= len(unlb_train_loader)
                H_fake /= len(unlb_train_loader)
                
                gan_logger.info(f"Epoch {epoch + 1} | L_D: {L_D:.3f}, L_G: {L_G:.3f}, L_CE: {L_CE:.3f}, "
                    f"H_marg_real: {H_marg_real:.3f}, H_marg_fake: {H_marg_fake:.3f}, "
                    f"H_real: {H_real:.3f}, H_fake: {H_fake:.3f}")
                
                for key, val in zip(ENTROPY_KEYS, [H_marg_real, H_marg_fake, H_real, H_fake]):
                    history[key].append(val)
                if (epoch + 1) in cfg.train.sample_epochs or (epoch + 1) == cfg.train.gan_epochs:  # Sauvegarder les images générées
                    save_generated_samples(gen, fixed_z, os.path.join(
                        cfg.train.fig_dir, "samples", f"s{samp_seed}_t{train_seed}", f"epoch_{epoch + 1:03d}.png"))
                
            # Évaluation sur le test
            disc.eval()
            test_correct = 0
            cm = np.zeros((cfg.data.num_classes, cfg.data.num_classes), dtype=int)
            with torch.no_grad():
                for test_batch in test_loader:
                    test_img, test_label = test_batch["image"].to(cfg.train.device), test_batch["label"].to(cfg.train.device)
                    
                    test_logits = disc(test_img)
                    test_probs = F.softmax(test_logits, dim=-1)
                    test_pred = torch.argmax(test_probs, dim=-1)
                    test_correct += (test_pred == test_label).sum().item()
                    
                    batch_cm = confusion_matrix(test_label.cpu(), test_pred.cpu(), labels=range(cfg.data.num_classes))
                    cm += batch_cm
                
            test_acc = test_correct / len(test_ds)
            all_test_acc.append(test_acc)
            all_history.append(history)
            all_cm.append(cm.tolist())
            gan_logger.info(f"Test accuracy: {test_acc:.3f}")

    # Affiche la moyenne et l'écart-type de l'acc de test sur toutes les graines
    gan_logger.info(f"Test accuracy mean: {np.mean(all_test_acc):.4f}, std: {np.std(all_test_acc):.4f}")
    save_json(all_test_acc, os.path.join(cfg.train.results_dir, "catgan_acc.json"))
    save_json(all_history, os.path.join(cfg.train.results_dir, "catgan_history.json"))
    save_json(all_cm, os.path.join(cfg.train.results_dir, "catgan_cm.json"))
    