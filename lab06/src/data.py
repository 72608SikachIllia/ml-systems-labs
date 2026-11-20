"""Fashion-MNIST loaders (same preprocessing and 55k/5k split as Lab 3)."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

MEAN, STD = (0.2860,), (0.3530,)


def _seed_worker(worker_id):
    # Each worker gets a seed derived from the loader generator -> reproducible workers.
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_datasets(cfg):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    root = cfg["data"]["root"]
    full_train = datasets.FashionMNIST(root=root, train=True, download=True, transform=tf)
    test_set = datasets.FashionMNIST(root=root, train=False, download=True, transform=tf)
    val_size = cfg["data"]["val_size"]
    train_set, val_set = random_split(
        full_train,
        [len(full_train) - val_size, val_size],
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    return train_set, val_set, test_set


def build_loaders(cfg):
    d = cfg["data"]
    train_set, val_set, test_set = build_datasets(cfg)
    nw = int(d["num_workers"])
    common = dict(
        num_workers=nw,
        pin_memory=bool(d.get("pin_memory", False)),
        worker_init_fn=_seed_worker if nw > 0 else None,
        persistent_workers=bool(d.get("persistent_workers", False)) and nw > 0,
    )
    g = torch.Generator()
    g.manual_seed(cfg["seed"])  # controls shuffle order; its state is saved in checkpoints
    train_loader = DataLoader(train_set, batch_size=d["batch_size"], shuffle=True,
                              generator=g, drop_last=False, **common)
    eval_bs = d.get("eval_batch_size", 512)
    val_loader = DataLoader(val_set, batch_size=eval_bs, shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=eval_bs, shuffle=False, **common)
    return train_loader, val_loader, test_loader
