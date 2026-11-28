import torch
import torch.nn as nn

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.LeakyReLU(),
            nn.MaxPool2d(3, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool2d(3, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(128, 10, kernel_size=1),
            nn.LeakyReLU(),
            nn.Flatten(),
            nn.Linear(360, 128),
            nn.Linear(128, 10),
        )
        
    def forward(self, x: torch.Tensor):
        x = self.net(x)
        return torch.softmax(x, dim=-1)
    
    
class Generator(nn.Module):
    def __init__(self, z_dim=128):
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