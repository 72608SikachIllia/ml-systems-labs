"""Task 2 plot - accuracy vs sparsity for unstructured (global / layer-wise) and structured pruning.

Usage (from the repo root): python lab07/src/plot_sparsity.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from settings import RESULTS, read_json


def main():
    un = read_json("unstructured.json")
    st = read_json("structured.json")
    base_acc = read_json("baseline.json")["test_acc"]

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for scope, c in [("global", "tab:blue"), ("layerwise", "tab:orange")]:
        rs = [r for r in un if r["scope"] == scope]
        sp = [r["sparsity"] for r in rs]
        ax[0].plot(sp, [100 * r["acc_after_finetune"] for r in rs], "o-", c=c,
                   label=f"{scope}, after 3-epoch fine-tune")
        ax[0].plot(sp, [100 * r["acc_after_prune"] for r in rs], "x--", c=c, alpha=0.6,
                   label=f"{scope}, right after pruning")
    ax[0].set_xlabel("weight sparsity (fraction of Conv/Linear weights set to 0)")
    ax[0].set_title("Unstructured magnitude pruning")

    fr = [r["filters_removed"] for r in st]
    ax[1].plot(fr, [100 * r["acc_after_finetune"] for r in st], "^-", c="tab:green",
               label="after 3-epoch fine-tune")
    ax[1].plot(fr, [100 * r["acc_after_prune"] for r in st], "x--", c="tab:green", alpha=0.6,
               label="right after pruning")
    for r in st:
        ax[1].annotate(f"{r['params_removed']:.0%} params\nremoved",
                       (r["filters_removed"], 100 * r["acc_after_finetune"]),
                       textcoords="offset points", xytext=(4, -26), fontsize=8)
    ax[1].set_xlabel("fraction of filters removed in every conv layer")
    ax[1].set_title("Structured (filter) pruning, L2 norm")

    for a in ax:
        a.axhline(100 * base_acc, ls=":", c="gray", label="baseline")
        a.set_ylabel("test accuracy (%)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "sparsity_curves.png", dpi=150)
    print("wrote lab07/results/sparsity_curves.png")


if __name__ == "__main__":
    main()
