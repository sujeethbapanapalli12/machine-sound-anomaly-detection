"""Convolutional autoencoder (CAE) - identical to the class in the Milestone 2 notebook,
so the exported state_dict loads without any change."""
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ConvAE(nn.Module):
    def __init__(self, base=16, latent=32):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.enc = nn.Sequential(
            conv_block(1, c1), nn.MaxPool2d(2),      # 64 -> 32
            conv_block(c1, c2), nn.MaxPool2d(2),     # 32 -> 16
            conv_block(c2, c3), nn.MaxPool2d(2))     # 16 -> 8
        self.to_latent = nn.Linear(c3 * 8 * 8, latent)
        self.from_latent = nn.Linear(latent, c3 * 8 * 8)
        self.c3 = c3
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2), conv_block(c3, c2),   # 8 -> 16
            nn.Upsample(scale_factor=2), conv_block(c2, c1),   # 16 -> 32
            nn.Upsample(scale_factor=2), conv_block(c1, c1),   # 32 -> 64
            nn.Conv2d(c1, 1, 3, padding=1))

    def forward(self, x):
        z = self.to_latent(self.enc(x).flatten(1))
        h = F.relu(self.from_latent(z)).view(-1, self.c3, 8, 8)
        return self.dec(h)
