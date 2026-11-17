"""Record Python and library versions so the timings can be reproduced."""
import platform
import sys

from common import save_json


def main():
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor() or platform.machine()}
    for mod in ("numpy", "sklearn", "torch", "matplotlib"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            info[mod] = "not installed"
    try:
        import torch
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    for k, v in info.items():
        print(f"{k:12s} {v}")
    save_json(info, "versions.json")


if __name__ == "__main__":
    main()
