"""
models/alexnet.py — the 5-layer AlexNet of GPM (Saha et al., ICLR 2021),
restructured into this repo's BaseBackbone convention.

Faithful to sahagobinda/GPM main_cifar100.py:
  conv1 Conv2d(3,   64, k=4, bias=False) + BN(track_running_stats=False) + ReLU + Drop(0.2) + MaxPool(2)
  conv2 Conv2d(64, 128, k=3, bias=False) + BN + ReLU + Drop(0.2) + MaxPool(2)
  conv3 Conv2d(128,256, k=2, bias=False) + BN + ReLU + Drop(0.5) + MaxPool(2)
  fc1   Linear(256*smid*smid, 2048, bias=False) + BN1d + ReLU + Drop(0.5)
  fc2   Linear(2048, 2048, bias=False)          + BN1d + ReLU + Drop(0.5)
  (fc3 = task heads -> handled by this repo's head module)

Spatial sizes for 32x32 input: 32 -(k4)-> 29 -(pool)-> 14 -(k3)-> 12 -(pool)-> 6
                               -(k2)-> 5 -(pool)-> 2      =>  smid = 2, fc1 in = 1024

The trunk returns (n, 2048, 1, 1) so that MLPHead(hidden_dims=[]) becomes exactly
GPM's fc3: a single bias-free Linear(2048, n_classes).
"""

import torch
import torch.nn as nn
from .base import BaseBackbone


def _conv_out(size, kernel, stride=1, padding=0, dilation=1):
    return int((size + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1)


class AlexNet(BaseBackbone):
    name = 'alexnet'

    def __init__(self, in_shape=(3, 32, 32), track_running_stats=False):
        super().__init__(in_shape)
        c, h, w = in_shape

        self.conv1 = nn.Conv2d(c, 64, 4, bias=False)
        self.conv1.is_input_layer = True
        self.bn1 = nn.BatchNorm2d(64, track_running_stats=track_running_stats)
        s = _conv_out(h, 4) // 2

        self.conv2 = nn.Conv2d(64, 128, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(128, track_running_stats=track_running_stats)
        s = _conv_out(s, 3) // 2

        self.conv3 = nn.Conv2d(128, 256, 2, bias=False)
        self.bn3 = nn.BatchNorm2d(256, track_running_stats=track_running_stats)
        s = _conv_out(s, 2) // 2
        self.smid = s                                    # = 2 for 32x32

        self.fc1 = nn.Linear(256 * self.smid * self.smid, 2048, bias=False)
        self.bn4 = nn.BatchNorm1d(2048, track_running_stats=track_running_stats)
        self.fc2 = nn.Linear(2048, 2048, bias=False)
        self.bn5 = nn.BatchNorm1d(2048, track_running_stats=track_running_stats)

        self.maxpool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.drop1 = nn.Dropout(0.2)
        self.drop2 = nn.Dropout(0.5)

    def forward(self, x):
        n = x.size(0)
        x = self.maxpool(self.drop1(self.relu(self.bn1(self.conv1(x)))))
        x = self.maxpool(self.drop1(self.relu(self.bn2(self.conv2(x)))))
        x = self.maxpool(self.drop2(self.relu(self.bn3(self.conv3(x)))))
        x = x.reshape(n, -1)
        x = self.drop2(self.relu(self.bn4(self.fc1(x))))
        x = self.drop2(self.relu(self.bn5(self.fc2(x))))
        return x.view(n, 2048, 1, 1)                     # (n, c, h, w) for the head

    @property
    def output_dim(self):
        return 2048