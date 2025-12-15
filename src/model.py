import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights


# ============================================================
# SE 注意力模块（提升小样本区分能力）
# ============================================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        b, c, h, w = x.size()
        y = x.mean(dim=(2,3))        # Global Average Pooling
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        y = y.view(b, c, 1, 1)
        return x * y


# ============================================================
# 主模型：EfficientNet-B3 backbone + SE + 强正则化
# ============================================================
class HornetDetector(nn.Module):
    def __init__(self):
        super().__init__()

        # 强 backbone：高精度、小样本友好
        backbone = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)

        # 去掉最后分类层
        self.features = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # EfficientNet-B3 输出通道数 = 1536
        in_channels = 1536

        # 插入 SE 注意力
        self.se = SEBlock(in_channels, reduction=16)

        # Bottleneck：降低过拟合
        self.bottleneck = nn.Sequential(
            nn.Linear(in_channels, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.4),
        )

        # 最终二分类输出
        self.classifier = nn.Linear(256, 1)

    def forward(self, x):
        x = self.features(x)

        # SE 注意力
        x = self.se(x)

        # 全局池化
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)

        # Bottleneck + 分类
        x = self.bottleneck(x)
        x = self.classifier(x)
        return x


# ============================================================
# 外部调用接口
# ============================================================
def create_model():
    return HornetDetector()