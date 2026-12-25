"""The CIFAR-10 networks from He et al. 2015, "Deep Residual Learning for Image Recognition", section 4.2.

6n+2 layers: a 3x3 conv, then three stages of 2n layers with 16, 32 and 64 filters (feature maps 32, 16, 8),
then global average pooling and a 10-way fully connected layer. n=3 → 20 layers, n=9 → 56 layers.

Shortcuts are "option A" as in the paper's CIFAR experiments: identity, and when the size changes,
subsample by 2 and pad the extra channels with zeros, so the residual networks have exactly the same
number of parameters as the plain ones.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, residual: bool):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.residual = residual
        self.pad = cout - cin
        self.stride = stride

    def shortcut(self, x):
        if self.stride != 1:
            x = x[:, :, ::self.stride, ::self.stride]
        if self.pad:
            x = F.pad(x, (0, 0, 0, 0, self.pad // 2, self.pad - self.pad // 2))
        return x

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        out = self.b2(self.c2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return F.relu(out)


class CifarNet(nn.Module):
    def __init__(self, depth: int = 20, residual: bool = True, n_cls: int = 10):
        super().__init__()
        assert (depth - 2) % 6 == 0, "depth must be 6n+2"
        n = (depth - 2) // 6
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        layers, cin = [], 16
        for cout, stride in [(16, 1), (32, 2), (64, 2)]:
            for i in range(n):
                layers.append(Block(cin, cout, stride if i == 0 else 1, residual))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(64, n_cls)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")   # He et al. 2015b init

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.fc(x.mean((2, 3)))


def build(name: str) -> CifarNet:
    """'resnet20', 'plain56', ..."""
    residual = name.startswith("resnet")
    return CifarNet(int(name.removeprefix("resnet").removeprefix("plain")), residual)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
