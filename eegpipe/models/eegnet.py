"""EEGNet-8,2 (Lawhern et al., 2018) — reference baseline for --model eegnet."""

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(self, n_channels: int, n_times: int, n_classes: int,
                 F1: int = 8, D: int = 2, F2: int = 16, kernel_length: int = 64,
                 dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            # temporal conv
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            # depthwise spatial conv
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
            # separable conv
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            n_feat = self.features(torch.zeros(1, 1, n_channels, n_times)).numel()
        self.classifier = nn.Linear(n_feat, n_classes)

    def forward(self, x):                      # x: (B, C, T)
        return self.classifier(self.features(x.unsqueeze(1)).flatten(1))
