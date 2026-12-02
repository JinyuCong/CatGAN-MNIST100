import torch
import torch.nn as nn

from config import cfg

class GaussianNoise(nn.Module):
    """Ajoute un bruit gaussien uniquement pendant l'entraînement."""
    def __init__(self, std: float = cfg.model.noise_std):
        super().__init__()
        self.std = std

    def forward(self, x):
        if self.training and self.std > 0:
            return x + self.std * torch.randn_like(x)
        return x


class ConvBlock(nn.Module):
    """Convolution suivie de BatchNorm, de bruit et de LeakyReLU."""
    def __init__(self, in_channel: int, out_channel: int, 
                 kernel_size: int, std: int):
        super().__init__()
        self.blk = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(out_channel),
            GaussianNoise(std),
            nn.LeakyReLU(0.1),
        )
        
    def forward(self, x: torch.Tensor):
        return self.blk(x)


class Discriminator(nn.Module):
    """Classe des images (B, 1, 28, 28) en produisant 10 logits par image."""
    def __init__(self, noise_std: float = cfg.model.noise_std):
        super().__init__()
        self.net = nn.Sequential(
            GaussianNoise(noise_std),  # bruit gaussien sur les pixels d'entrée
            ConvBlock(1, 32, 5, noise_std),
            nn.MaxPool2d(3, stride=2),
            ConvBlock(32, 64, 3, noise_std),
            ConvBlock(64, 64, 3, noise_std),
            nn.MaxPool2d(3, stride=2),
            ConvBlock(64, 128, 3, noise_std),
            ConvBlock(128, 10, 1, noise_std),
            nn.Flatten(),
            nn.Linear(360, 128), nn.BatchNorm1d(128), GaussianNoise(noise_std), nn.LeakyReLU(0.1),
            nn.Linear(128, 10),  # couche de sortie : ni BN ni bruit
        )

    def forward(self, x):
        return self.net(x)
    
    
class Generator(nn.Module):
    """Transforme un bruit (B, z_dim) en images (B, 1, 28, 28)."""
    def __init__(self, z_dim: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 7 * 7 * 96),
            nn.BatchNorm1d(7 * 7 * 96),
            nn.LeakyReLU(0.1),
        )
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(96, 64, 5, padding=2),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.1),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 64, 5, padding=2),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.1),
            nn.Conv2d(64, 1, 5, padding=2),
            nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 96, 7, 7)
        return self.net(h)
