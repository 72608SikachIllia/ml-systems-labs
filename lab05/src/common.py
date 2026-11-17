"""Shared settings and helpers for Lab 5."""
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np

SEED = 42
N_RUNS = 5          # every timing in this lab is the median of 5 runs
GRAD_TOL = 1e-6     # max allowed absolute gradient difference (task 4)

LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS = LAB_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch = try_import_torch()
    if torch is not None:
        torch.manual_seed(seed)


def try_import_torch():
    """Return the torch module, or None if it is not installed."""
    try:
        import torch
        return torch
    except ImportError:
        return None


def require_torch():
    torch = try_import_torch()
    if torch is None:
        raise SystemExit("PyTorch is required for this step: pip install torch")
    return torch


def save_json(obj, name):
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=2))
    return path


def load_json(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def median_time(fn, runs=N_RUNS):
    """Run fn() `runs` times, return (median seconds, list of all times)."""
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), times
