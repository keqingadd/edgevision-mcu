"""端侧小 CNN：与 core/model.c 的层一一对应。

conv1(1->16,s2) -> dw2(16,s2) -> pw2(16->32) -> dw3(32,s2) -> pw3(32->64)
-> 全局 max -> fc(64->2)；int8 量化后 3266 个参数、38KB。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False)
        self.d2 = nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16, bias=False)
        self.p2 = nn.Conv2d(16, 32, 1, bias=False)
        self.d3 = nn.Conv2d(32, 32, 3, stride=2, padding=1, groups=32, bias=False)
        self.p3 = nn.Conv2d(32, 64, 1, bias=False)
        self.fc = nn.Linear(64, 2, bias=True)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.c1(x))
        x = torch.relu(self.d2(x))
        x = torch.relu(self.p2(x))
        x = torch.relu(self.d3(x))
        x = torch.relu(self.p3(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        return self.fc(f.amax(dim=(2, 3)))
