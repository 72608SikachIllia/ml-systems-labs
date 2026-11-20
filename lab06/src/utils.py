"""Config loading, seeding, device and memory helpers."""
import copy
import os
import random
import sys
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

SRC_DIR = Path(__file__).resolve().parent
LAB_DIR = SRC_DIR.parent                     # ml-systems-labs/lab06
DEFAULT_CONFIG = SRC_DIR / "config.yaml"


# ---------------------------------------------------------------- config
def load_config(path=DEFAULT_CONFIG, overrides=()):
    """Load YAML config and apply 'a.b.c=value' overrides (values parsed as YAML).
    Relative paths in the config are resolved against lab06/, so scripts work from any cwd."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got: {item!r}")
        set_by_path(cfg, key.strip(), yaml.safe_load(raw))
    return resolve_paths(cfg)


def _abs(p):
    if p is None:
        return None
    p = Path(p)
    return (p if p.is_absolute() else LAB_DIR / p).resolve().as_posix()


def resolve_paths(cfg):
    cfg["data"]["root"] = _abs(cfg["data"]["root"])
    cfg["checkpoint"]["dir"] = _abs(cfg["checkpoint"]["dir"])
    cfg["checkpoint"]["resume_from"] = _abs(cfg["checkpoint"].get("resume_from"))
    cfg["summary_path"] = _abs(cfg.get("summary_path"))
    uri = cfg["mlflow"]["tracking_uri"]
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_absolute():
        cfg["mlflow"]["tracking_uri"] = prefix + _abs(uri[len(prefix):])
    return cfg


def setup_mlflow(cfg):
    """Tracking DB and artifacts both live inside lab06/ (not in the current directory)."""
    import mlflow
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    name = cfg["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(LAB_DIR / "mlartifacts").resolve().as_uri())
    mlflow.set_experiment(name)


def set_by_path(cfg, dotted_key, value):
    """Set cfg['a']['b'] for 'a.b'. Unknown keys raise, so typos don't pass silently."""
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"Unknown config section: {dotted_key}")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"Unknown config key: {dotted_key}")
    node[keys[-1]] = value


def flatten_dict(d, prefix=""):
    """{'optimizer': {'lr': 1e-3}} -> {'optimizer.lr': 1e-3} for mlflow.log_params."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten_dict(v, key + "."))
        else:
            out[key] = v
    return out


def copy_config(cfg):
    return copy.deepcopy(cfg)


# ---------------------------------------------------------------- reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# ---------------------------------------------------------------- device / memory
def get_device(cfg):
    want = cfg.get("device", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def current_rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb():
    """Peak resident memory of this process (MB). Linux/macOS via resource, Windows via psutil."""
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == "darwin" else r / 1024
    except ImportError:  # Windows
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**20


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device):
    """GPU: peak allocated tensor memory. CPU: peak process RSS."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    return peak_rss_mb()
