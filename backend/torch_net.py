"""PyTorch PlantDiseaseNet architecture used during training and .npz export."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from backend.pathology_features import FEATURE_NAMES


class ConvBlock(nn.Module):
    """Compact convolutional feature block with BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PlantDiseaseNet(nn.Module):
    """Dual-branch PyTorch CNN + Leaf Pathology Feature Network for PlantVillage classes."""

    def __init__(self, num_classes: int = 5, num_features: int = len(FEATURE_NAMES)) -> None:
        super().__init__()
        self.cnn_backbone = nn.Sequential(
            ConvBlock(3, 24, pool=True),
            ConvBlock(24, 48, pool=True),
            ConvBlock(48, 96, pool=True),
            ConvBlock(96, 128, pool=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.pathology_mlp = nn.Sequential(
            nn.Linear(num_features, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, image_tensor: torch.Tensor, pathology_tensor: torch.Tensor) -> torch.Tensor:
        vis_emb = self.cnn_backbone(image_tensor)
        path_emb = self.pathology_mlp(pathology_tensor)
        fused = torch.cat([vis_emb, path_emb], dim=1)
        return self.classifier(fused)
