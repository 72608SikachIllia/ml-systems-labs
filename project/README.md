# Individual project: on-device clothing-category classifier (Fashion-MNIST)

Student: Illia Sikach, ID 72608. Proposal: `lab06/proposal.md`.

**Task:** classify a centred grey-scale product image into 10 clothing categories on a CPU-only edge device.
**Targets (final INT8 model):** test accuracy ≥ 92%, shirt recall ≥ 70%, latency ≤ 50 ms per image (batch 1,
1 CPU thread), model ≤ 5 MB.
**Planned optimization:** post-training static INT8 quantization (QAT if the drop is > 1 pp).

| Milestone | Lab | Status |
|---|---|---|
| Proposal | Lab 6 | `lab06/proposal.md` |
| Data pipeline + baseline + `metrics.json` | Lab 8 | this folder |
| Deployed prototype | Lab 10 | to do |
| Hardening + `model_card.md` | Lab 11 | to do |

## Lab 8 milestone

Run from the repo root:
```bash
python project/src/run_all.py            # downloads Fashion-MNIST into data/ if missing
python project/src/run_all.py --quick    # smoke test (1 epoch)
```

| Step | Script | Output |
|---|---|---|
| 1. Ingest | `ingest.py` | `data/project/manifest.csv` (split, index, label, class, SHA256 of pixels), `results/ingest.json` |
| 2. Validate | `validate.py` | `results/validation.json` (schema, counts 60k/10k, labels 0–9, all classes, shape 28×28, uint8, blank images, hashes) |
| 3. Preprocess | `preprocess.py` | `data/project/fmnist_processed.pt`, `results/preprocess.json` |
| 4. Audit | `audit.py` | `results/audit.json`, `results/class_distribution.png`, `results/label_suspects.png` |
| 5. Finalize | `finalize.py` | `data_card.md`, `results/data_card.json` (counts, train-only mean/std, SHA256 fingerprints) |
| 6. Baseline | `train_baseline.py` | `models/baseline.pt`, `metrics.json`, `results/history.json`, `results/confusion_matrix.png` |

Same structure as the Lab 4 pipeline. Key decisions:

- **Split first.** 55k train / 5k val via `randperm(seed 42)`, the same split as Labs 3, 6 and 7, so the numbers are comparable.
  The official test set is used once, at the end.
- **Leak guard.** Exact pixel duplicates inside train are removed. Val/test images identical to a train image are dropped.
  Normalisation statistics come from the train split only.
- **Label audit.** A 5-fold kNN check lists training images whose label disagrees with all 5 nearest neighbours,
  for manual review (they are not relabelled automatically).
- **Data are not committed** (`data/` is git-ignored). The SHA256 fingerprints in `data_card.md` identify the
  exact processed data that the baseline was trained on.

Baseline: `ProjectCNN`, 5 Conv-BN-ReLU blocks + global average pooling + FC (140k params, ~0.6 MB fp32).
Trained 15 epochs with Adam + cosine LR, random crop (2-px padding) and horizontal flip. The best-val checkpoint is
evaluated on the test set.
