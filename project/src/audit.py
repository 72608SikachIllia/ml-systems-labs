"""Step 4 - split and label-quality audit.

* class balance per split (counts, imbalance ratio) + plot
* exact pixel duplicates across splits after cleaning (must be 0)
* label-consistency audit: images whose pixels are identical but labels differ
* likely label issues: a quick 5-fold kNN (k=5, on raw pixels) over the train split flags images
  whose label disagrees with all 5 neighbours; the counts per class and a grid of examples
  are saved for manual review (nothing is relabelled automatically)

Usage (from the repo root): python project/src/audit.py
"""
import hashlib
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from settings import CFG, CLASSES, QUICK, RESULTS, TENSORS, write_json


def knn_suspects(x, y, k=5, folds=5, chunk=1000):
    """Indices whose label disagrees with all k nearest neighbours from the other folds."""
    n = len(y)
    feats = x.flatten(1).float() / 255
    order = torch.randperm(n, generator=torch.Generator().manual_seed(CFG["seed"]))
    fold_of = torch.empty(n, dtype=torch.long)
    fold_of[order] = torch.arange(n) % folds
    suspects = []
    for f in range(folds):
        q_idx = (fold_of == f).nonzero().flatten()
        r_idx = (fold_of != f).nonzero().flatten()
        ref = feats[r_idx]
        ref_sq = (ref ** 2).sum(1)
        for s in range(0, len(q_idx), chunk):
            qi = q_idx[s:s + chunk]
            q = feats[qi]
            d = (q ** 2).sum(1, keepdim=True) - 2 * q @ ref.T + ref_sq[None, :]
            nn_lab = y[r_idx[d.topk(k, largest=False).indices]]
            bad = (nn_lab != y[qi][:, None]).all(dim=1)
            suspects += qi[bad].tolist()
    return suspects


def main():
    d = torch.load(TENSORS, weights_only=False)
    counts = {s: Counter(d[f"y_{s}"].tolist()) for s in ("train", "val", "test")}
    imbalance = {s: max(c.values()) / min(c.values()) for s, c in counts.items()}

    hashes = {s: [hashlib.sha256(img.numpy().tobytes()).hexdigest() for img in d[f"x_{s}"]]
              for s in ("train", "val", "test")}
    tr = set(hashes["train"])
    cross = {"val_in_train": sum(h in tr for h in hashes["val"]),
             "test_in_train": sum(h in tr for h in hashes["test"])}

    labels_by_hash = defaultdict(set)
    for s in ("train", "val", "test"):
        for h, lab in zip(hashes[s], d[f"y_{s}"].tolist()):
            labels_by_hash[h].add(lab)
    conflicting = sum(1 for v in labels_by_hash.values() if len(v) > 1)

    x, y = d["x_train"], d["y_train"]
    if QUICK:
        x, y = x[:5000], y[:5000]
    sus = knn_suspects(x, y)
    sus_per_class = Counter(CLASSES[int(y[i])] for i in sus)

    res = {"class_counts": {s: {CLASSES[k]: v for k, v in sorted(c.items())} for s, c in counts.items()},
           "imbalance_ratio_max_over_min": imbalance,
           "identical_images_across_splits_after_cleaning": cross,
           "identical_pixels_with_conflicting_labels": conflicting,
           "knn_label_suspects": {"n": len(sus), "share_of_train": len(sus) / len(y),
                                  "per_class": dict(sus_per_class.most_common()),
                                  "method": "5-fold, k=5 nearest neighbours on raw pixels, all 5 disagree"},
           "passed": cross["val_in_train"] == 0 and cross["test_in_train"] == 0}
    write_json(RESULTS / "audit.json", res)
    print(f"cross-split duplicates {cross}, conflicting labels {conflicting}, "
          f"kNN label suspects {len(sus)} ({len(sus) / len(y):.2%})")

    fig, ax = plt.subplots(figsize=(11, 3.8))
    w = 0.28
    for k, s in enumerate(("train", "val", "test")):
        ax.bar([c + (k - 1) * w for c in range(10)], [counts[s].get(c, 0) for c in range(10)], width=w, label=s)
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=20, fontsize=8)
    ax.set_yscale("log"); ax.set_ylabel("images (log)"); ax.set_title("Fashion-MNIST class distribution per split")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "class_distribution.png", dpi=130)

    if sus:
        show = sus[:24]
        fig, axs = plt.subplots(3, 8, figsize=(12, 5))
        for a in axs.flat:
            a.axis("off")
        for a, i in zip(axs.flat, show):
            a.imshow(x[i, 0], cmap="gray")
            a.set_title(CLASSES[int(y[i])], fontsize=7)
        fig.suptitle("Training images whose label disagrees with all 5 nearest neighbours (for manual review)")
        fig.tight_layout()
        fig.savefig(RESULTS / "label_suspects.png", dpi=130)


if __name__ == "__main__":
    main()
