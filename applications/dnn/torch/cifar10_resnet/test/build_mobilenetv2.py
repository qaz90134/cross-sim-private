import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import os
import copy
import sys
class InvertedResidual(nn.Module):
    """
    MobileNetV2 的核心：倒置殘差區塊
    """
    def __init__(self, in_planes, out_planes, stride, expansion_factor):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = in_planes * expansion_factor

        # 判斷是否使用殘差連接 (只有當 stride=1 且輸入輸出通道數相同時)
        self.use_res_connect = self.stride == 1 and in_planes == out_planes

        layers = []
        # 1. 擴展層 (Pointwise Convolution)
        if expansion_factor != 1:
            layers.extend([
                nn.Conv2d(in_planes, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        
        # 2. 深度卷積 (Depthwise Convolution) & 3. 投影層 (Pointwise Convolution)
        layers.extend([
            # 深度卷積
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # 投影層 (線性)
            nn.Conv2d(hidden_dim, out_planes, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_planes),
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class MobileNetV2_cifar10(nn.Module):
    def __init__(self, num_classes=10):
        super(MobileNetV2_cifar10, self).__init__()

        # MobileNetV2 的配置表 (t, c, n, s)
        # t: 擴展因子 (expansion_factor)
        # c: 輸出通道數 (out_planes)
        # n: 重複次數
        # s: 第一層的步長 (stride)
        self.cfg = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, 1], # 注意：對於 CIFAR-10，我們將第一個降採樣層的 stride 改為 1
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        # 第一層卷積
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        # 根據配置表建立倒置殘差區塊
        self.layers = self._make_layers(in_planes=32)
        
        # 最後的分類層
        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1280, num_classes)
        )

    def _make_layers(self, in_planes):
        layers = []
        for t, c, n, s in self.cfg:
            for i in range(n):
                stride = s if i == 0 else 1
                layers.append(InvertedResidual(in_planes, c, stride, expansion_factor=t))
                in_planes = c
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu6(self.bn1(self.conv1(x)))
        out = self.layers(out)
        out = F.relu6(self.bn2(self.conv2(out)))
        out = self.classifier(out)
        return out

def create_mobilenetv2_cifar10():
    """工廠函數，方便創建模型"""
    return MobileNetV2_cifar10()

if __name__ == '__main__':
    # 建立模型實例
    model = create_mobilenetv2_cifar10()
    print(model)

    # 建立一個假的輸入張量來測試模型
    # (batch_size=4, channels=3, height=32, width=32)
    dummy_input = torch.randn(4, 3, 32, 32)
    output = model(dummy_input)
    print("\nOutput shape:", output.shape) # 應該會輸出 torch.Size([4, 10])