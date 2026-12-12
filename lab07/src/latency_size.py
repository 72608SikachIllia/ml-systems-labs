"""Task 3 - latency and on-disk size: dense vs sparse formats.

For the globally pruned models (all sparsity levels) measures:
  * latency of the masked model run with ordinary dense kernels (zeros are still multiplied)
  * latency when the FC layers (where ~92% of weights live) use a CSR sparse matmul
  * on-disk size: dense fp32, CSR with int64 / int32 indices, gzip of the dense file
and compares them with the structurally pruned (physically smaller) models.

Usage (from the repo root): python lab07/src/latency_size.py
"""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from common import (CFG, CKPT, RESULTS, env_info, latency_pair, md_table, read_json, storage_sizes,
                    write_json, write_text, fmt_bytes)
from models import TeacherCNN


class CSRLinear(nn.Module):
    """y = x W^T + b with W stored in CSR format (sparse x dense matmul)."""

    def __init__(self, lin):
        super().__init__()
        self.w = lin.weight.detach().cpu().to_sparse_csr()
        self.b = lin.bias.detach().cpu()

    def forward(self, x):
        return (self.w @ x.t()).t() + self.b


def to_csr_fc(model):
    m = copy.deepcopy(model).cpu().eval()
    m.fc1, m.fc2 = CSRLinear(m.fc1), CSRLinear(m.fc2)
    return m


def load(name):
    m = TeacherCNN()
    m.load_state_dict(torch.load(CKPT / f"{name}.pt", map_location="cpu"))
    return m.eval()


@torch.no_grad()
def main():
    rows = []
    x = torch.randn(64, 1, 28, 28)
    for r in [u for u in read_json("unstructured.json") if u["scope"] == "global"]:
        model = load(r["checkpoint"])
        b1, b128 = latency_pair(model)
        try:
            csr = to_csr_fc(model)
            max_diff = float((csr(x) - model(x)).abs().max())
            c1, c128 = latency_pair(csr)
        except (RuntimeError, NotImplementedError) as e:  # sparse kernels missing in this build
            print("CSR inference not available:", e)
            c1 = c128 = max_diff = None
        sizes = storage_sizes(model)
        rows.append({"sparsity": r["sparsity"], "acc": r["acc_after_finetune"],
                     "dense_b1": b1, "dense_b128": b128, "csr_b1": c1, "csr_b128": c128,
                     "csr_max_abs_diff": max_diff, **{f"size_{k}": v for k, v in sizes.items()}})
        print(f"sparsity {r['sparsity']:.2f}: dense {b1:.3f}/{b128:.2f} ms, "
              f"CSR-FC {c1 if c1 is None else round(c1, 3)}/{c128 if c128 is None else round(c128, 2)} ms, "
              f"dense {fmt_bytes(sizes['dense'])}, CSR32 {fmt_bytes(sizes['csr_int32'])}")

    structured = read_json("structured.json")
    write_json("latency_size.json", {"unstructured_global": rows, "structured": structured,
                                     "env": env_info()})

    base = rows[0]
    for r in rows:
        r["speedup_dense"] = base["dense_b128"] / r["dense_b128"]
        r["speedup_csr"] = base["dense_b128"] / r["csr_b128"] if r["csr_b128"] else None
        for k in ("dense", "csr_int64", "csr_int32", "dense_gzip"):
            r[f"{k}_h"] = fmt_bytes(r[f"size_{k}"])
    cols = [("sparsity", "{:.2f}"), ("dense_b1", "{:.3f}"), ("dense_b128", "{:.2f}"),
            ("speedup_dense", "{:.2f}x"), ("csr_b1", "{:.3f}"), ("csr_b128", "{:.2f}"),
            ("speedup_csr", "{:.2f}x"), ("dense_h", None), ("csr_int64_h", None), ("csr_int32_h", None),
            ("dense_gzip_h", None)]
    headers = ["Global sparsity", "Dense kernels B=1 (ms)", "Dense B=128 (ms)", "Speed-up B=128",
               "CSR FC B=1 (ms)", "CSR FC B=128 (ms)", "Speed-up B=128", "Dense .pt",
               "CSR int64 idx", "CSR int32 idx", "Dense + gzip"]
    s_rows = [{"frac": s["filters_removed"], "params": s["params"], "b1": s["lat_b1_ms"],
               "b128": s["lat_b128_ms"], "speedup": structured[0]["lat_b128_ms"] / s["lat_b128_ms"],
               "size": fmt_bytes(s["size_bytes"]), "acc": s["acc_after_finetune"]} for s in structured]
    env = env_info()
    text = (f"CPU latency, median of {CFG['latency_runs_b1']} (B=1) / {CFG['latency_runs_b128']} "
            f"(B=128) runs after warm-up, {env['threads']} threads, torch {env['torch']}.\n\n"
            "**Unstructured (global) pruning:**\n\n" + md_table(rows, cols, headers)
            + "\n**Structured pruning (filters physically removed):**\n\n"
            + md_table(s_rows, [("frac", "{:.0%}"), ("params", "{:,}"), ("b1", "{:.3f}"),
                                ("b128", "{:.2f}"), ("speedup", "{:.2f}x"), ("size", None),
                                ("acc", "{:.4f}")],
                       ["Filters removed", "Params", "B=1 (ms)", "B=128 (ms)", "Speed-up B=128",
                        "Dense .pt", "Test acc"]))
    write_text("latency_size.md", text)

    # plots: latency vs sparsity, size vs sparsity
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    sp = [r["sparsity"] for r in rows]
    ax[0].plot(sp, [r["dense_b128"] for r in rows], "o-", label="unstructured, dense kernels")
    if all(r["csr_b128"] for r in rows):
        ax[0].plot(sp, [r["csr_b128"] for r in rows], "s--", label="unstructured, CSR FC layers")
    ax[0].plot([s["params_removed"] for s in structured], [s["lat_b128_ms"] for s in structured],
               "^-", label="structured (x = params removed)")
    ax[0].set_xlabel("fraction of weights removed"); ax[0].set_ylabel("latency B=128 (ms)")
    ax[0].set_title("CPU latency"); ax[0].set_ylim(bottom=0)
    for k, st in [("dense", "o-"), ("csr_int64", "s--"), ("csr_int32", "d--"), ("dense_gzip", "x:")]:
        ax[1].plot(sp, [r[f"size_{k}"] / 1024 ** 2 for r in rows], st, label=k)
    ax[1].plot([s["params_removed"] for s in structured], [s["size_bytes"] / 1024 ** 2 for s in structured],
               "^-", label="structured (dense)")
    ax[1].set_xlabel("fraction of weights removed"); ax[1].set_ylabel("MB on disk")
    ax[1].set_title("Storage format vs sparsity"); ax[1].set_ylim(bottom=0)
    for a in ax:
        a.grid(alpha=0.3); a.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_size.png", dpi=150)


if __name__ == "__main__":
    main()
