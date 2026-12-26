"""A small CNN, split into a backbone (feature extractor) and a head (classifier).

The split matters for fine-tuning: "head" mode freezes the backbone and
retrains only the last layer; "full" mode retrains everything.
"""

import torch
from torch import nn

FMNIST_MEAN, FMNIST_STD = 0.2860, 0.3530


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.register_buffer("mean", torch.tensor(FMNIST_MEAN))
        self.register_buffer("std", torch.tensor(FMNIST_STD))
        # 28x28 -> 14x14 -> 7x7 -> 3x3, then average over space -> 128 features
        self.backbone = nn.Sequential(
            _block(1, 32),
            _block(32, 64),
            _block(64, 128),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
        )
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.head(self.backbone(x))


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
