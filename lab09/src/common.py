"""Shared torch code for Lab 9: data, model, timing, controlled-condition checks, environment."""
import datetime as dt
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import psutil
import torch

from settings import *  # noqa: F401,F403
from settings import CFG, CKPT, DATA_DIR, QUICK
from models import CNNModel


def set_seed(seed=CFG["seed"]):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- data / model
MEAN, STD = 0.2860, 0.3530
_DATA = {}


def get_data():
    if not _DATA:
        from torchvision import datasets
        out = {}
        for name, train in (("train", True), ("test", False)):
            ds = datasets.FashionMNIST(root=str(DATA_DIR), train=train, download=True)
            out[name] = (ds.data.float().div_(255).sub_(MEAN).div_(STD).unsqueeze(1), ds.targets.clone())
        perm = torch.randperm(60000, generator=torch.Generator().manual_seed(CFG["seed"]))
        x, y = out["train"]
        _DATA.update(train=(x[perm[:55000]], y[perm[:55000]]), val=(x[perm[55000:]], y[perm[55000:]]),
                     test=out["test"])
        if QUICK:
            _DATA["train"] = (_DATA["train"][0][:5000], _DATA["train"][1][:5000])
    return _DATA


def sample_input(batch=1):
    """Real test images (first `batch` images of the test set) - the same input every time."""
    x, _ = get_data()["test"]
    reps = -(-batch // len(x))
    return x.repeat(reps, 1, 1, 1)[:batch].contiguous()


def load_model():
    path = CKPT / "cnn.pt"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run first: python lab09/src/train_energy.py")
    m = CNNModel()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


# ---------------------------------------------------------------- timing
def time_calls(fn, warmup=CFG["warmup"], reps=CFG["reps"]):
    """Returns (warm-up latencies, timed latencies) in ms. Warm-up calls are timed too, so the
    cold-start behaviour of the first calls can be shown, but they are excluded from statistics."""
    warm, timed = [], []
    for _ in range(warmup):
        t0 = time.perf_counter()
        fn()
        warm.append((time.perf_counter() - t0) * 1000)
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        timed.append((time.perf_counter() - t0) * 1000)
    return warm, timed


# ---------------------------------------------------------------- conditions / environment
def cpu_name():
    try:
        if sys.platform == "win32":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001 - best effort only
        pass
    return platform.processor() or platform.machine()


def conditions(label=""):
    """Controlled-condition snapshot taken right before a measurement (protocol section 4)."""
    bat = psutil.sensors_battery()
    load = psutil.cpu_percent(interval=2.0)
    plan = None
    if sys.platform == "win32":
        try:
            plan = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            plan = None
    info = {"label": label, "time": dt.datetime.now().isoformat(timespec="seconds"),
            "power_plugged": None if bat is None else bool(bat.power_plugged),
            "battery_percent": None if bat is None else bat.percent,
            "cpu_load_percent_before": load, "processes": len(psutil.pids()),
            "torch_threads": torch.get_num_threads(), "power_plan": plan}
    warnings = []
    if bat is not None and not bat.power_plugged:
        warnings.append("laptop is on battery - plug it in (CPU may be throttled)")
    if load > CFG["max_idle_cpu_percent"]:
        warnings.append(f"background CPU load {load:.0f}% > {CFG['max_idle_cpu_percent']}% - close other apps")
    info["warnings"] = warnings
    for w in warnings:
        print(f"[protocol warning] {w}")
    return info


def env_info():
    def ver(pkg):
        try:
            from importlib import metadata
            return metadata.version(pkg)
        except Exception:  # noqa: BLE001
            return None
    freq = psutil.cpu_freq()
    return {"cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "cpu_max_mhz": freq.max if freq else None, "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1),
            "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "torch_default_threads": torch.get_num_threads(), "onnxruntime": ver("onnxruntime"),
            "codecarbon": ver("codecarbon"), "numpy": np.__version__,
            "mkl": torch.backends.mkl.is_available(), "mkldnn": torch.backends.mkldnn.is_available(),
            "pid": os.getpid()}
