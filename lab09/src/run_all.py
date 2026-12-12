import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["protocol.py", "train_energy.py", "latency.py", "throughput.py", "threads.py", "roofline.py",
         "energy_inference.py", "compare_runtimes.py", "make_report.py"]


def save_versions(results_dir):
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}", f"cpu_count {os.cpu_count()}"]
    for pkg in ["torch", "torchvision", "numpy", "scipy", "matplotlib", "onnx", "onnxruntime", "codecarbon", "psutil"]:
        try:
            lines.append(f"{pkg} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{pkg} not installed")
    import torch
    lines.append(f"torch_threads {torch.get_num_threads()}")
    results_dir.mkdir(exist_ok=True)
    (results_dir / "versions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    env = dict(os.environ)
    if "--quick" in sys.argv:
        env["LAB09_QUICK"] = "1"
    steps = STEPS[STEPS.index(sys.argv[sys.argv.index("--from") + 1]):] if "--from" in sys.argv else STEPS
    save_versions(SRC.parent / ("results_quick" if env.get("LAB09_QUICK") == "1" else "results"))
    for script in steps:
        print(f"\n=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(SRC / script)], env=env, check=True)


if __name__ == "__main__":
    main()
