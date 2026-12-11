import torch
import torch.nn as nn

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU())

class UNetAutoencoder(nn.Module):
    """Same layers and names as the notebook, so the saved weights load."""
    def __init__(self):
        super().__init__()
        self.enc1, self.pool1 = block(3, 64), nn.MaxPool2d(2)
        self.enc2, self.pool2 = block(64, 128), nn.MaxPool2d(2)
        self.bottleneck = block(128, 256)
        self.up1, self.dec1 = nn.ConvTranspose2d(256, 128, 2, stride=2), block(256, 128)
        self.up2, self.dec2 = nn.ConvTranspose2d(128, 64, 2, stride=2), block(128, 64)
        self.final = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d1 = self.dec1(torch.cat([self.up1(b), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e1], dim=1))
        return torch.sigmoid(self.final(d2))
