"""Lab 7 architectures (same code), rebuilt from their checkpoints."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherCNN(nn.Module):
    """Lab 7 baseline: conv 1->32->64->128, FC 6272->144->10 (997,434 params). Widths can be
    smaller for the structurally pruned version."""

    def __init__(self, c1=32, c2=64, c3=128, fc=144, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c3 * 7 * 7, fc)
        self.fc2 = nn.Linear(fc, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


class StudentCNN(nn.Module):
    """Lab 7 student: conv 1->16->32, FC 1568->64->10 (105,866 params)."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        return self.fc2(F.relu(self.fc1(x)))


def from_state_dict(sd):
    """Pick the architecture (and widths) from the checkpoint's tensor shapes."""
    if "conv3.weight" in sd:
        m = TeacherCNN(c1=sd["conv1.weight"].shape[0], c2=sd["conv2.weight"].shape[0],
                       c3=sd["conv3.weight"].shape[0], fc=sd["fc1.weight"].shape[0])
    else:
        m = StudentCNN()
    m.load_state_dict(sd)
    return m.eval()
