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
    """Fixe la graine utilisée pendant l'entraînement : avec la même graine, 
    les paramètres du modèle et les résultats sont quasiment identiques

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
    """Entraîne la baseline avec le seul Discriminator, sur trois graines d'entraînement 
    et trois graines d'échantillonnage ; on obtient neuf accuracy de test dont on calcule 
    la moyenne et l'écart-type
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
            
            for epoch in range(train_cfg.baseline_epochs):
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


def cond_entropy(logits: torch.Tensor) -> torch.Tensor:
    """条件熵（经过判别器的信息熵）

    Args:
        logits (torch.Tensor): 判别器输出的logits，形状为(B, 10)

    Returns:
        torch.Tensor: 条件熵 = batch 中每组logits的信息熵的均值
    """
    log_p = F.log_softmax(logits, dim=-1)  # 用 log_softmax 防止数值向下溢出
    return -(log_p.exp() * log_p).sum(dim=-1).mean()


def marginal_entropy(logits: torch.Tensor) -> torch.Tensor:
    """边缘熵（batch 中概率的均值的熵）

    Args:
        logits (torch.Tensor): 判别器输出的logits，形状为(B, 10)

    Returns:
        torch.Tensor: 边缘熵
    """
    p = F.softmax(logits, dim=-1).mean(dim=0)
    return -(p * torch.log(p + 1e-8)).sum()
    
    
    
def compute_loss_disc(disc: Discriminator, lb_img: torch.Tensor, unlb_img: torch.Tensor, 
                      lb_labels: torch.Tensor, fake_img: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """_summary_

    Args:
        disc (Discriminator): _description_
        lb_img (torch.Tensor): _description_
        unlb_img (torch.Tensor): _description_
        lb_labels (torch.Tensor): _description_
        fake_img (torch.Tensor): _description_

    Returns:
        tuple[torch.Tensor, ...]: _description_
    """
    real_logits = disc(unlb_img)
    fake_logits = disc(fake_img)
    
    H_real = cond_entropy(real_logits)  # 真实数据的条件熵
    H_marg_real = marginal_entropy(real_logits)  # 真实数据的边缘熵
    H_fake = cond_entropy(fake_logits)  # 假数据的条件熵
    
    lb_logits = disc(lb_img)
    CE = F.cross_entropy(lb_logits, lb_labels)  # 直接用带标签数据计算交叉熵项
    
    L_disc = -(H_marg_real - H_real + H_fake) + train_cfg.ce_lambda * CE
    
    return L_disc, H_real, H_marg_real, H_fake, CE


def compute_loss_gen(disc: Discriminator, fake_img: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """_summary_

    Args:
        disc (Discriminator): _description_
        fake_img (torch.Tensor): _description_

    Returns:
        tuple[torch.Tensor, ...]: _description_
    """
    fake_logits = disc(fake_img)  # (100, 10)
    
    H_fake = cond_entropy(fake_logits)
    H_marg_fake = marginal_entropy(fake_logits)
    
    L_gen = -H_marg_fake + H_fake
    
    return L_gen, H_fake, H_marg_fake


def train_cat_gan():
    """_summary_
    """
    all_test_acc = []
    
    # Fixe la graine du modèle et la graine d'échantillonnage des données
    for samp_seed in data_cfg.sampling_seeds:
        labeled_train_ds, unlabeled_train_ds, test_ds = build_dataset(samp_seed)
        print(f"Length of labeled train data: {len(labeled_train_ds)}, "
            f"unlabeled train data: {len(unlabeled_train_ds)}, "
            f"test data: {len(test_ds)}")
        for train_seed in train_cfg.train_random_seeds:
            seed_everything(train_seed)
            print(f"Train seed: {train_seed}, sampling seed: {samp_seed}")
            
            # dataloader avec étiquette, qui a un seul batch: {"image": (100, 1, 28, 28), "label": (100,)}
            lb_train_loader = DataLoader(labeled_train_ds, batch_size=train_cfg.batch_size, shuffle=True)
            # dataloader non étiquette, qui a 599 batch: {"image": (100, 1, 28, 28)}
            unlb_train_loader = DataLoader(unlabeled_train_ds, batch_size=train_cfg.batch_size, shuffle=True)
            # test dataloader, 100 batch: {"image": (100, 1, 28, 28), "label": (100,)}
            test_loader = DataLoader(test_ds, batch_size=train_cfg.batch_size)
            
            disc = Discriminator().to(train_cfg.device)  # discriminator
            gen = Generator(z_dim=train_cfg.z_dim).to(train_cfg.device)  # generator
            
            lb_train_data = next(iter(lb_train_loader))  # 因为batch_size设为100，所以有标签的loader只有一个batch
            lb_img, lb_labels = lb_train_data["image"].to(train_cfg.device), lb_train_data["label"].to(train_cfg.device)  # (100, 1, 28, 28) (100,)
            
            disc_optimizer = torch.optim.Adam(disc.parameters(), lr=train_cfg.gan_lr, betas=(train_cfg.beta1, train_cfg.beta2))
            gen_optimizer = torch.optim.Adam(gen.parameters(), lr=train_cfg.gan_lr, betas=(train_cfg.beta1, train_cfg.beta2))
            
            disc.train()
            gen.train()
            for epoch in range(train_cfg.gan_epochs):
                L_D, L_G, L_CE = 0.0, 0.0, 0.0
                H_marg_real, H_marg_fake, H_real, H_fake = 0.0, 0.0, 0.0, 0.0
                for batch in unlb_train_loader:
                    unlb_img = batch["image"].to(train_cfg.device)
                    
                    # ---- 更新 D ----
                    z = torch.rand((train_cfg.batch_size, train_cfg.z_dim), device=train_cfg.device)  # 噪声 (100, 128)
                    with torch.no_grad():  # 冻结流向G的梯度，只更新D
                        fake_img = gen(z)  # generator 生成的假图片 (100, 1, 28, 28)
                    disc_optimizer.zero_grad()
                    loss_disc_b, H_real_b, H_marg_real_b, H_fake_b, CE_b = compute_loss_disc(disc, lb_img, unlb_img, lb_labels, fake_img)
                    loss_disc_b.backward()
                    disc_optimizer.step()

                    # ---- 更新 G ----
                    disc.requires_grad_(False)  # 冻结流向D的梯度，只更新G
                    z = torch.rand((train_cfg.batch_size, train_cfg.z_dim), device=train_cfg.device)  # 噪声 (100, 128)
                    fake_img = gen(z)
                    gen_optimizer.zero_grad()
                    loss_gen_b, H_fake_b, H_marg_fake_b = compute_loss_gen(disc, fake_img)
                    loss_gen_b.backward()
                    gen_optimizer.step()
                    disc.requires_grad_(True)  # 重新打开流向D的梯度
                    
                    # ---- 各种指标 ----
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
                
                print(f"epoch {epoch + 1} | L_D: {L_D:.3f}, L_G: {L_G:.3f}, L_CE: {L_CE:.3f}, "
                    f"H_marg_real: {H_marg_real:.3f}, H_marg_fake: {H_marg_fake:.3f}, "
                    f"H_real: {H_real:.3f}, H_fake: {H_fake:.3f}")
                

            # Évaluation sur le test une seule fois, après l'entraînement
            disc.eval()
            test_correct = 0
            with torch.no_grad():
                for test_batch in test_loader:
                    test_img, test_label = test_batch["image"].to(train_cfg.device), test_batch["label"].to(train_cfg.device)
                    
                    test_logits = disc(test_img)
                    test_probs = F.softmax(test_logits, dim=-1)
                    test_pred = torch.argmax(test_probs, dim=-1)
                    test_correct += (test_pred == test_label).sum().item()
                
            test_acc = test_correct / len(test_ds)
            all_test_acc.append(test_acc)
            print(f"test accuracy: {test_acc:.3f}")

    # Affiche la moyenne et l'écart-type de l'acc de test sur toutes les graines
    print(f"Test accuracy mean: {np.mean(all_test_acc):.4f}, std: {np.std(all_test_acc):.4f}")


if __name__ == "__main__":
    train_cat_gan()