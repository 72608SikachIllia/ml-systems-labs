"""Project baseline: compact CNN for 28x28 grey-scale clothing images (10 classes)."""
import torch.nn as nn


def block(cin, cout):
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class ProjectCNN(nn.Module):
    """32-32 | pool | 64-64 | pool | 128 | GAP | dropout | FC 10  (~0.14M params, ~0.6 MB fp32).
    Conv-BN-ReLU blocks fuse cleanly for INT8 static quantization (the planned optimization)."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            *block(1, 32), *block(32, 32), nn.MaxPool2d(2),     # 14x14
            *block(32, 64), *block(64, 64), nn.MaxPool2d(2),    # 7x7
            *block(64, 128),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                                  nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x))
