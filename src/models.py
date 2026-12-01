"""1D ResNet for Raman spectra.

The network is split into a `backbone` (convolutional feature extractor) and a
`head` (final linear layer). Transfer learning keeps the backbone trained on
bacteria and replaces only the head with a new 8-class one.
"""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Two 1D convolutions with a skip connection: out = relu(F(x) + x)."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, kernel: int = 5):
        super().__init__()
        pad = kernel // 2
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv1d(c_out, c_out, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(c_out),
        )
        # If the shape changes, project the input so it can be added back.
        self.skip = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm1d(c_out),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class ResNet1D(nn.Module):
    """Input (batch, n_points) -> class logits (batch, n_classes).

    Spectrum length 1000 is reduced 16x by four stride-2 blocks, then global
    average pooling turns each channel into one number.
    """

    def __init__(self, n_classes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()
        w = width
        self.backbone = nn.Sequential(
            nn.Conv1d(1, w, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(w),
            nn.ReLU(inplace=True),
            ResidualBlock(w, w),
            ResidualBlock(w, 2 * w, stride=2),
            ResidualBlock(2 * w, 2 * w, stride=2),
            ResidualBlock(2 * w, 4 * w, stride=2),
            ResidualBlock(4 * w, 4 * w, stride=2),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.feature_dim = 4 * w
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.feature_dim, n_classes))

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, points) -> (batch, 1 channel, points)
        return self.head(self.backbone(x))

    def replace_head(self, n_classes: int, dropout: float = 0.3):
        """Swap in a fresh, untrained output layer (used for transfer learning)."""
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.feature_dim, n_classes))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
