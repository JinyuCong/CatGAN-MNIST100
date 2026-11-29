import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import random

from config import Trainconfig
from model import Discriminator
from prepare_dataset import build_dataset

cfg = Trainconfig()

def seed_everything(seed: int = 42, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 多卡时固定所有显卡

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # 若开启严格确定性，部分无确定性实现的算子可能报错
        torch.use_deterministic_algorithms(True, warn_only=True)


def train_baseline():
    labeled_train_ds, _, test_ds = build_dataset()
    print(f"Length of labeled train data: {len(labeled_train_ds)}, test data: {len(test_ds)}")
    
    train_loader = DataLoader(labeled_train_ds, batch_size=cfg.batch_size, shuffle=cfg.shuffle)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=cfg.shuffle)
    
    cnn = Discriminator().to(cfg.device)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
    
    for epoch in range(cfg.epochs):
        epoch_loss = 0.0
        cnn.train()
        for batch in train_loader:
            image, label = batch["image"].to(cfg.device), batch["label"].to(cfg.device)
            image /= 255.0
            
            logits = cnn(image)
            loss = F.cross_entropy(logits, label)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        scheduler.step()
        
        epoch_loss /= len(train_loader)
        print(f"epoch {epoch + 1} | loss: {epoch_loss:.3f}")

    total_correct = 0
    cnn.eval()
    with torch.no_grad():
        for test_batch in test_loader:
            test_img, test_label = test_batch["image"].to(cfg.device), test_batch["label"].to(cfg.device)
            test_img /= 255.0
            
            test_pred_probs = cnn(test_img)
            test_pred = torch.argmax(test_pred_probs, dim=-1)
            
            total_correct += (test_pred == test_label).sum()
            
    test_acc = total_correct / len(test_ds)
    print(f"test accuracy: {test_acc:.3f}")
    
    checkpoint = {
        "epoch": cfg.epochs,
        "model_state_dict": cnn.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    
    if not Path.exists(cfg.ckpt_dir):
        Path.mkdir(cfg.ckpt_dir)
    ckpt_dir = Path(cfg.ckpt_dir)
    torch.save(checkpoint, ckpt_dir / f"baseline_{test_acc:.3f}.pt")




if __name__ == "__main__":
    train_baseline()