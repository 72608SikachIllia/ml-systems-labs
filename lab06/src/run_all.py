"""Run the whole of Lab 6 in order, then regenerate lab06/report.md.

Usage (from the repo root):
    python lab06/src/run_all.py            # everything, ~150 training epochs in total
    python lab06/src/run_all.py --reuse    # skip training runs whose summaries already exist
"""
import os
import platform
import subprocess
import sys
from importlib import metadata

from common import RESULTS, SRC, reuse_flag, run_train

STEPS = ["profile_epoch.py", "run_workers.py", "run_batch_size.py", "run_lr_optim.py",
         "run_grad_accum.py", "run_resume.py", "make_report.py"]


def save_versions():
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}",
             f"cpu_count {os.cpu_count()}"]
    for pkg in ["torch", "torchvision", "mlflow", "numpy", "matplotlib", "PyYAML", "psutil"]:
        try:
            lines.append(f"{pkg} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{pkg} not installed")
    import torch
    lines.append(f"cuda_available {torch.cuda.is_available()}")
    (RESULTS / "versions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    save_versions()
    print("=== Task 1: baseline run from config.yaml ===")
    run_train("baseline", [], reuse=reuse_flag())
    extra = ["--reuse"] if reuse_flag() else []
    for script in STEPS:
        print(f"\n=== {script} ===")
        args = extra if script.startswith(("run_batch", "run_lr", "run_grad")) else []
        subprocess.run([sys.executable, str(SRC / script), *args], check=True)


if __name__ == "__main__":
    main()
