"""Project settings: on-device clothing-category classifier (Fashion-MNIST), CPU-only edge device."""
import json
import os
from pathlib import Path

SRC = Path(__file__).resolve().parent
PROJ = SRC.parent                          # ml-systems-labs/project
REPO = PROJ.parent
DATA_DIR = REPO / "data"                   # torchvision downloads Fashion-MNIST here (git-ignored)
PROCESSED = DATA_DIR / "project"           # manifest + processed tensors (git-ignored, re-creatable)
QUICK = os.environ.get("PROJECT_QUICK") == "1"
RESULTS = PROJ / ("results_quick" if QUICK else "results")
MODELS = PROJ / ("models_quick" if QUICK else "models")
for d in (PROCESSED, RESULTS, MODELS):
    d.mkdir(parents=True, exist_ok=True)

MANIFEST = PROCESSED / "manifest.csv"
TENSORS = PROCESSED / "fmnist_processed.pt"

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

CFG = {
    "seed": 42,
    "num_classes": 10,
    "val_size": 5000,              # same 55k/5k split as Labs 3, 6, 7 (randperm with seed 42)
    "expected": {"train_pool": 60000, "test": 10000, "shape": [28, 28]},
    "batch_size": 128,
    "epochs": 15,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "aug": {"crop_padding": 2, "hflip": True},
    # targets from lab06/proposal.md
    "targets": {"test_acc": 0.92, "shirt_recall": 0.70, "latency_ms_b1": 50.0, "size_mb": 5.0},
    "latency_runs": 100,
}
if QUICK:
    CFG.update(epochs=1, latency_runs=10)


def write_json(path, obj):
    path = Path(path)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(REPO).as_posix()}")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def set_seed(seed=CFG["seed"]):
    import random

    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
