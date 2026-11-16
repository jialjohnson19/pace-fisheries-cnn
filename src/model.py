"""
MenhadenCNN: a small CNN for Gulf menhaden presence/absence from
9 x 9 PACE OCI reflectance patches (hyperspectral or multispectral).
"""
import torch
import torch.nn as nn


class MenhadenCNN(nn.Module):
    def __init__(self, in_channels, spec_channels=16, dropout_conv=0.25, dropout_fc=0.5):
        super().__init__()
        # Block 0: per-pixel spectral compression (1x1 kernel mixes bands only)
        self.conv0 = nn.Conv2d(in_channels, spec_channels, kernel_size=1)
        self.bn0 = nn.BatchNorm2d(spec_channels)
        # Block 1: spatial features at 9x9, then pool to 4x4
        self.conv1 = nn.Conv2d(spec_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # Block 2: spatial features at 4x4
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        self.dropout_conv = nn.Dropout2d(dropout_conv)
        self.dropout_fc = nn.Dropout(dropout_fc)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        x = self.relu(self.bn0(self.conv0(x)))                  # (B, 16, 9, 9)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))       # (B, 32, 4, 4)
        x = self.dropout_conv(x)
        x = self.relu(self.bn2(self.conv2(x)))                  # (B, 64, 4, 4)
        x = x.mean(dim=(2, 3))                                  # global average pool
        x = self.dropout_fc(x)
        return self.fc(x).squeeze(1)                            # (B,) raw logits


def load_model(path, device="cpu"):
    """Load a saved checkpoint (from training notebook cell 4I).
    Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device)
    model = MenhadenCNN(ckpt["in_channels"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt