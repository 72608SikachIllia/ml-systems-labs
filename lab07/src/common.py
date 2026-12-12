"""Shared code for Lab 7: paths, config, data, training, pruning masks, measurements."""
import copy
import gzip
import io
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from settings import *  # noqa: F401,F403  (paths, CFG, QUICK, helpers)
from settings import CFG, CKPT, QUICK, RESULTS, REPO, DATA_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=CFG["seed"]):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------- data
MEAN, STD = 0.2860, 0.3530
_DATA = {}


def _load(train):
    from torchvision import datasets
    ds = datasets.FashionMNIST(root=str(DATA_DIR), train=train, download=True)
    # identical to ToTensor() + Normalize((0.2860,), (0.3530,)), done once for the whole set
    x = ds.data.float().div_(255.0).sub_(MEAN).div_(STD).unsqueeze(1)
    return x, ds.targets.clone()


def get_data():
    """Tensors kept in memory -> no per-sample PIL/ToTensor cost (the Lab 6 bottleneck)."""
    if not _DATA:
        x, y = _load(True)
        xte, yte = _load(False)
        # same split as Lab 3/6: random_split([55000, 5000], generator=manual_seed(42))
        perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(CFG["seed"]))
        tr, va = perm[:55000], perm[55000:]
        if QUICK:
            tr, va, te = tr[:4000], va[:1000], torch.arange(2000)
            xte, yte = xte[te], yte[te]
        _DATA.update(train=(x[tr], y[tr]), val=(x[va], y[va]), test=(xte, yte))
    return _DATA


def loader(split, shuffle=None, batch_size=None):
    x, y = get_data()[split]
    shuffle = (split == "train") if shuffle is None else shuffle
    bs = batch_size or (CFG["batch_size"] if split == "train" else CFG["eval_batch_size"])
    g = torch.Generator().manual_seed(CFG["seed"])
    return DataLoader(TensorDataset(x, y), batch_size=bs, shuffle=shuffle, generator=g)


def n_train():
    return len(get_data()["train"][0])


# ---------------------------------------------------------------- losses
def kd_loss(student_logits, teacher_logits, labels, T=CFG["T"], alpha=CFG["alpha"],
            direction=CFG["kl_direction"]):
    """alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(.) on temperature-softened outputs."""
    ce = F.cross_entropy(student_logits, labels)
    log_ps = F.log_softmax(student_logits / T, dim=1)
    log_pt = F.log_softmax(teacher_logits / T, dim=1)
    if direction == "teacher||student":      # KL(p_teacher || p_student), standard KD
        kl = F.kl_div(log_ps, log_pt, log_target=True, reduction="batchmean")
    else:                                    # KL(p_student || p_teacher), literal manual notation
        kl = F.kl_div(log_pt, log_ps, log_target=True, reduction="batchmean")
    return alpha * ce + (1.0 - alpha) * T * T * kl


# ---------------------------------------------------------------- pruning masks
def prunable(model):
    """Weights of Conv2d / Linear layers (biases are not pruned)."""
    return {n: p for n, p in model.named_parameters() if n.endswith("weight") and p.dim() > 1}


def magnitude_masks(model, sparsity, scope):
    """Rank weights by |w| and zero the smallest `sparsity` fraction.
    scope='global'  : one ranking over all prunable weights of the network
    scope='layerwise': every layer gets the same sparsity."""
    params = prunable(model)
    masks = {n: torch.ones_like(p) for n, p in params.items()}
    if sparsity <= 0:
        return masks
    if scope == "global":
        flat = torch.cat([p.detach().abs().flatten() for p in params.values()])
        k = int(round(sparsity * flat.numel()))
        drop = torch.topk(flat, k, largest=False).indices
        flat_mask = torch.ones_like(flat)
        flat_mask[drop] = 0.0
        offset = 0
        for n, p in params.items():
            masks[n] = flat_mask[offset:offset + p.numel()].view_as(p)
            offset += p.numel()
    elif scope == "layerwise":
        for n, p in params.items():
            flat = p.detach().abs().flatten()
            k = int(round(sparsity * flat.numel()))
            m = torch.ones_like(flat)
            if k > 0:
                m[torch.topk(flat, k, largest=False).indices] = 0.0
            masks[n] = m.view_as(p)
    else:
        raise ValueError(scope)
    return masks


@torch.no_grad()
def apply_masks(model, masks):
    for n, p in model.named_parameters():
        if n in masks:
            p.mul_(masks[n])


def layer_sparsity(model):
    return {n: float((p == 0).float().mean()) for n, p in prunable(model).items()}


# ---------------------------------------------------------------- train / eval
def train_epoch(model, train_loader, optimizer, masks=None, teacher=None):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        if teacher is None:
            loss = F.cross_entropy(out, y)
        else:
            with torch.no_grad():
                t_out = teacher(x)
            loss = kd_loss(out, t_out, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if masks:  # mask fixed: pruned weights get no gradient ...
            for n, p in model.named_parameters():
                if n in masks and p.grad is not None:
                    p.grad.mul_(masks[n])
        optimizer.step()
        if masks:  # ... and are re-zeroed after the step (exactly zero, also with weight decay)
            apply_masks(model, masks)
        loss_sum += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, split="test"):
    model.to(DEVICE).eval()
    correct, total, loss_sum = 0, 0, 0.0
    for x, y in loader(split):
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss_sum += F.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return correct / total


def fit(model, epochs, lr, masks=None, teacher=None, label="model"):
    """Train with Adam; returns per-epoch history and wall time."""
    model.to(DEVICE)
    if masks:
        masks = {k: v.to(DEVICE) for k, v in masks.items()}
    if teacher is not None:
        teacher.to(DEVICE).eval()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tl = loader("train")
    history, t0 = [], time.perf_counter()
    for ep in range(1, epochs + 1):
        loss, acc = train_epoch(model, tl, opt, masks=masks, teacher=teacher)
        val = evaluate(model, "val")
        history.append({"epoch": ep, "train_loss": loss, "train_acc": acc, "val_acc": val})
        print(f"  [{label}] epoch {ep}/{epochs}  loss {loss:.4f}  train {acc:.4f}  val {val:.4f}")
    return history, time.perf_counter() - t0


# ---------------------------------------------------------------- measurements
def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_nonzero(model):
    return sum(int((p != 0).sum()) for p in model.parameters())


@torch.no_grad()
def measure_latency(model, batch_size, runs, warmup=10):
    """Median CPU latency in ms (same protocol as Lab 3). Always on CPU: the lab asks
    about dense CPU kernels."""
    on_cpu = all(p.device.type == "cpu" for p in model.parameters())
    m = (model if on_cpu else copy.deepcopy(model).to("cpu")).eval()
    x = torch.randn(batch_size, 1, 28, 28)
    for _ in range(warmup):
        m(x)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        m(x)
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def latency_pair(model):
    return (measure_latency(model, 1, CFG["latency_runs_b1"]),
            measure_latency(model, 128, CFG["latency_runs_b128"]))


@torch.no_grad()
def count_macs(model):
    """Multiply-accumulates for one 28x28 image: dense (all weights) and non-zero only."""
    m = copy.deepcopy(model).to("cpu").eval()
    totals = {"dense": 0, "nonzero": 0}

    def hook(mod, inp, out):
        w = mod.weight
        per_weight = out.shape[2] * out.shape[3] if isinstance(mod, nn.Conv2d) else 1
        totals["dense"] += w.numel() * per_weight
        totals["nonzero"] += int((w != 0).sum()) * per_weight

    hooks = [mod.register_forward_hook(hook) for mod in m.modules()
             if isinstance(mod, (nn.Conv2d, nn.Linear))]
    m(torch.zeros(1, 1, 28, 28))
    for h in hooks:
        h.remove()
    return totals["dense"], totals["nonzero"]


def _saved_size(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getbuffer().nbytes, buf.getvalue()


@torch.no_grad()
def storage_sizes(model):
    """On-disk bytes of the same weights in different formats.
    dense      : regular fp32 state_dict (zeros stored explicitly)
    csr_int64  : CSR for every weight matrix (PyTorch default int64 indices)
    csr_int32  : CSR with int32 indices
    dense_gzip : dense file compressed with gzip (zeros compress well)"""
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    dense, raw = _saved_size(sd)
    csr64, csr32 = {}, {}
    for k, v in sd.items():
        if v.dim() > 1:
            c = v.reshape(v.shape[0], -1).to_sparse_csr()
            csr64[k] = (c.crow_indices(), c.col_indices(), c.values(), tuple(v.shape))
            csr32[k] = (c.crow_indices().int(), c.col_indices().int(), c.values(), tuple(v.shape))
        else:
            csr64[k] = csr32[k] = v
    return {"dense": dense, "csr_int64": _saved_size(csr64)[0],
            "csr_int32": _saved_size(csr32)[0], "dense_gzip": len(gzip.compress(raw))}


def save_model(model, name):
    path = CKPT / f"{name}.pt"
    torch.save(model.state_dict(), path)
    return path


def env_info():
    return {"python": platform.python_version(), "torch": torch.__version__,
            "threads": torch.get_num_threads(), "cpu": platform.processor() or platform.machine(),
            "train_device": str(DEVICE)}
