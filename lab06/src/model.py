"""Best model from Lab 3: CNN (20,490 params, 90.22% test accuracy after 5 epochs)."""
import torch.nn as nn


class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODELS = {"cnn": CNNModel}


def build_model(cfg):
    name = cfg["model"]["name"].lower()
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; available: {list(MODELS)}")
    return MODELS[name]()
