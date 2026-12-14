"""ShallowConvNet (Schirrmeister et al., 2017) — baseline for --model shallowconvnet."""

import torch
import torch.nn as nn


class ShallowConvNet(nn.Module):
    def __init__(self, n_channels: int, n_times: int, n_classes: int,
                 n_filters: int = 40, kernel_length: int = 25,
                 pool_length: int = 75, pool_stride: int = 15, dropout: float = 0.5):
        super().__init__()
        self.conv_time = nn.Conv2d(1, n_filters, (1, kernel_length))
        self.conv_spat = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)
        self.pool = nn.AvgPool2d((1, pool_length), stride=(1, pool_stride))
        self.drop = nn.Dropout(dropout)
        with torch.no_grad():
            n_feat = self._features(torch.zeros(1, n_channels, n_times)).numel()
        self.classifier = nn.Linear(n_feat, n_classes)

    def _features(self, x):
        x = self.bn(self.conv_spat(self.conv_time(x.unsqueeze(1))))
        x = torch.log(torch.clamp(self.pool(x * x), min=1e-6))   # log band power
        return self.drop(x).flatten(1)

    def forward(self, x):                      # x: (B, C, T)
        return self.classifier(self._features(x))
