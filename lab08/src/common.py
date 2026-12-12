"""Shared torch code for Lab 8: data, evaluation, latency/size, Lab 7 models, quantization."""
import copy
import io
import platform
import random
import statistics
import time

import numpy as np
import torch
import torch.nn as nn

from settings import *  # noqa: F401,F403
from settings import CFG, DATA_DIR, LAB07_CKPT, QUICK
from models import from_state_dict

torch.set_grad_enabled(False)  # Lab 8 never trains


def set_seed(seed=CFG["seed"]):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- data (same split as Labs 3/6/7)
MEAN, STD = 0.2860, 0.3530
_DATA = {}


def _load(train):
    from torchvision import datasets
    ds = datasets.FashionMNIST(root=str(DATA_DIR), train=train, download=True)
    x = ds.data.float().div_(255.0).sub_(MEAN).div_(STD).unsqueeze(1)
    return x, ds.targets.clone()


def get_data():
    if not _DATA:
        x, y = _load(True)
        xte, yte = _load(False)
        perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(CFG["seed"]))
        tr, va = perm[:55000], perm[55000:]
        if QUICK:
            xte, yte = xte[:2000], yte[:2000]
        _DATA.update(train=(x[tr], y[tr]), val=(x[va], y[va]), test=(xte, yte))
    return _DATA


def calibration_images(n=CFG["calib_size"], kind="train", seed=CFG["seed"]):
    """kind='train'   : n random training images (representative)
    kind='noise'      : Gaussian noise with the right shape (not representative)
    kind='one_class'  : n training images of a single class (biased)"""
    x, y = get_data()["train"]
    g = torch.Generator().manual_seed(seed)
    if kind == "train":
        return x[torch.randperm(len(x), generator=g)[:n]]
    if kind == "noise":
        return torch.randn(n, 1, 28, 28, generator=g)
    if kind == "one_class":
        idx = (y == 1).nonzero().flatten()  # class 1 = trouser
        return x[idx[torch.randperm(len(idx), generator=g)[:n]]]
    raise ValueError(kind)


def predict_logits(model, split="test"):
    x, _ = get_data()[split]
    bs = CFG["eval_batch_size"]
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])


def evaluate(model, split="test"):
    _, y = get_data()[split]
    return (predict_logits(model, split).argmax(1) == y).float().mean().item()


# ---------------------------------------------------------------- measurements
def _median_ms(fn, runs, warmup=10):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return statistics.median(t)


def latency_pair(model):
    """Median CPU latency (ms) at batch 1 and batch 128 (same protocol as Labs 3 and 7)."""
    x1, x128 = torch.randn(1, 1, 28, 28), torch.randn(128, 1, 28, 28)
    return (_median_ms(lambda: model(x1), CFG["latency_runs_b1"]),
            _median_ms(lambda: model(x128), CFG["latency_runs_b128"]))


def model_size(model):
    """Bytes of torch.save(state_dict) - what would be shipped (quantized weights are packed int8)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- models
def load_lab07(name):
    path = LAB07_CKPT / f"{name}.pt"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run Lab 7 first: python lab07/src/run_all.py")
    return from_state_dict(torch.load(path, map_location="cpu"))


def pick_backend():
    """fbgemm for x86 (Intel/AMD), qnnpack for ARM (Apple Silicon)."""
    engines = torch.backends.quantized.supported_engines
    arm = platform.machine().lower() in ("arm64", "aarch64")
    if arm and "qnnpack" in engines:
        return "qnnpack"
    if "fbgemm" in engines:
        return "fbgemm"
    return next(e for e in engines if e != "none")


def quantize_dynamic_model(model, backend):
    """Post-training dynamic quantization: int8 weights for nn.Linear, activations quantized
    on the fly per batch. Convolutions stay fp32 (PyTorch has no dynamic conv)."""
    from torch.ao.quantization import quantize_dynamic
    torch.backends.quantized.engine = backend
    return quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)


def quantize_static_model(model, calib_x, backend):
    """Post-training static quantization (FX graph mode): conv+relu / linear+relu are fused,
    observers record activation ranges on the calibration images, then weights AND
    activations become int8 (per-channel symmetric weights, per-tensor affine activations)."""
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = backend
    m = copy.deepcopy(model).cpu().eval()
    prepared = prepare_fx(m, get_default_qconfig_mapping(backend), example_inputs=(calib_x[:1],))
    for i in range(0, len(calib_x), 100):
        prepared(calib_x[i:i + 100])
    return convert_fx(prepared)


def measure(model, name, **extra):
    acc = evaluate(model)
    b1, b128 = latency_pair(model)
    row = {"variant": name, "test_acc": acc, "size_bytes": model_size(model),
           "lat_b1_ms": b1, "lat_b128_ms": b128, **extra}
    print(f"  {name:28s} acc {acc:.4f}  size {fmt_bytes(row['size_bytes']):>9s}  "
          f"B=1 {b1:.3f} ms  B=128 {b128:.2f} ms")
    return row


def env_info(backend=None):
    return {"python": platform.python_version(), "torch": torch.__version__,
            "threads": torch.get_num_threads(), "machine": platform.machine(),
            "processor": platform.processor(), "quant_backend": backend,
            "supported_engines": list(torch.backends.quantized.supported_engines)}
