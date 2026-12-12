
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["train_baseline.py", "prune_unstructured.py", "prune_structured.py", "plot_sparsity.py",
         "latency_size.py", "distill.py", "efficiency_table.py", "make_report.py"]


def save_versions(results_dir):
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}",
             f"cpu_count {os.cpu_count()}"]
    for pkg in ["torch", "torchvision", "numpy", "matplotlib"]:
        try:
            lines.append(f"{pkg} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{pkg} not installed")
    import torch
    lines += [f"torch_threads {torch.get_num_threads()}", f"cuda_available {torch.cuda.is_available()}"]
    results_dir.mkdir(exist_ok=True)
    (results_dir / "versions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    env = dict(os.environ)
    if "--quick" in sys.argv:
        env["LAB07_QUICK"] = "1"
    steps = STEPS
    if "--from" in sys.argv:
        start = sys.argv[sys.argv.index("--from") + 1]
        steps = STEPS[STEPS.index(start):]
    results = SRC.parent / ("results_quick" if env.get("LAB07_QUICK") == "1" else "results")
    save_versions(results)
    for script in steps:
        print(f"\n=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(SRC / script)], env=env, check=True)


if __name__ == "__main__":
    main()
