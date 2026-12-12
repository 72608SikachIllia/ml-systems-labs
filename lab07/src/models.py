"""Teacher (oversized baseline, ~1M params) and student (~100k params) CNNs + filter pruning."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherCNN(nn.Module):
    """Oversized baseline: conv 1->32->64->128, FC 6272->144->10 = 997,434 parameters.
    Most parameters sit in fc1, most compute sits in conv2/conv3."""

    def __init__(self, c1=32, c2=64, c3=128, fc=144, num_classes=10):
        super().__init__()
        self.widths = {"c1": c1, "c2": c2, "c3": c3, "fc": fc}
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c3 * 7 * 7, fc)
        self.fc2 = nn.Linear(fc, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.conv1(x))                 # 28x28
        x = self.pool(F.relu(self.conv2(x)))      # 14x14
        x = self.pool(F.relu(self.conv3(x)))      # 7x7
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


class StudentCNN(nn.Module):
    """Compact student: conv 1->16->32, FC 1568->64->10 = 105,866 parameters."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))      # 14x14
        x = self.pool(F.relu(self.conv2(x)))      # 7x7
        x = torch.flatten(x, 1)
        return self.fc2(F.relu(self.fc1(x)))


def load_teacher(path):
    m = TeacherCNN()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m


def _keep_by_l2(conv, frac):
    """Indices of filters to keep: drop the `frac` with the smallest L2 norm."""
    n = conv.out_channels
    n_keep = max(1, int(round(n * (1.0 - frac))))
    norms = conv.weight.detach().flatten(1).norm(p=2, dim=1)
    return torch.topk(norms, n_keep).indices.sort().values


@torch.no_grad()
def prune_filters(model, frac):
    """Structured pruning: physically remove `frac` of the filters of every conv layer
    (smallest L2 norm). Returns a new, smaller dense TeacherCNN; the next layer's input
    channels (and fc1's input columns) are removed accordingly."""
    k1 = _keep_by_l2(model.conv1, frac)
    k2 = _keep_by_l2(model.conv2, frac)
    k3 = _keep_by_l2(model.conv3, frac)
    new = TeacherCNN(c1=len(k1), c2=len(k2), c3=len(k3), fc=model.fc1.out_features)

    new.conv1.weight.copy_(model.conv1.weight[k1])
    new.conv1.bias.copy_(model.conv1.bias[k1])
    new.conv2.weight.copy_(model.conv2.weight[k2][:, k1])
    new.conv2.bias.copy_(model.conv2.bias[k2])
    new.conv3.weight.copy_(model.conv3.weight[k3][:, k2])
    new.conv3.bias.copy_(model.conv3.bias[k3])
    # fc1 input is flatten(c3, 7, 7): channel c occupies columns c*49 ... c*49+48
    cols = (k3[:, None] * 49 + torch.arange(49)[None, :]).flatten()
    new.fc1.weight.copy_(model.fc1.weight[:, cols])
    new.fc1.bias.copy_(model.fc1.bias)
    new.fc2.weight.copy_(model.fc2.weight)
    new.fc2.bias.copy_(model.fc2.bias)
    return new
