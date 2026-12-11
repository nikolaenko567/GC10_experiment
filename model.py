# -*- coding: utf-8 -*-
"""Класифікатор на ResNet-18 з доступом до карти ознак для оцінювання значущості областей."""
import torch
import torch.nn as nn
import torchvision


class SigNet(nn.Module):
    """ResNet-18 (ImageNet) з GAP + лінійним шаром. Останній блок без кроку 2, тому карта ознак має
    крок 16 (для входу 512x256 -> 16x32 комірок). Повертає логіти та карту ознак."""

    STRIDE = 16

    def __init__(self, n_classes, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=weights)
        m.layer4[0].conv1.stride = (1, 1)
        m.layer4[0].downsample[0].stride = (1, 1)
        self.backbone = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        self.fc = nn.Linear(512, n_classes)
        self.n_classes = n_classes

    @classmethod
    def grid_size(cls, H, W):
        return H // cls.STRIDE, W // cls.STRIDE

    def forward(self, x):
        feats = self.backbone(x)               # B x 512 x h x w
        logits = self.fc(feats.mean((2, 3)))   # B x C
        return logits, feats

    def cam(self, feats):
        """Карта активації класу (CAM): B x C x h x w. Для мережі GAP+FC збігається з Grad-CAM
        з точністю до масштабу, тому її можна використовувати як диференційовану оцінку значущості
        на навчанні без другого зворотного проходу."""
        return torch.einsum("bkhw,ck->bchw", feats, self.fc.weight)
