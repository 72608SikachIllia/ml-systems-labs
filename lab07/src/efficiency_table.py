"""Task 5 - one table organised by the Ch. 9 efficiency pillars: data, model, compute, energy.

Energy is an analytic estimate per image (Horowitz 45 nm numbers): 4.6 pJ per fp32 MAC +
640 pJ per 32-bit word read from DRAM (every stored weight read once). "Dense exec" is what
a dense CPU kernel actually does (zeros are still read and multiplied); "ideal sparse" counts
only non-zero MACs and non-zero values + int32 indices, i.e. the best case for sparse hardware.

Usage (from the repo root): python lab07/src/efficiency_table.py
"""
from settings import CFG, energy_uj, fmt_bytes, md_table, read_json, write_json, write_text

PICK_UNSTRUCTURED = [0.9, 0.95]
PICK_STRUCTURED = [0.25, 0.5]


def main():
    base = read_json("baseline.json")
    lat = read_json("latency_size.json")
    st = read_json("structured.json")
    dist = read_json("distill.json")
    N = base["n_train"]
    base_samples = N * CFG["teacher_epochs"]

    rows = [{
        "model": "Baseline (teacher)", "data_samples": base_samples, "labels": "hard",
        "acc": base["test_acc"], "params": base["params"], "nonzero": base["params"],
        "size": base["sizes"]["dense"], "best_size": base["sizes"]["dense"],
        "macs": base["macs"], "macs_nz": base["macs"],
        "b1": base["lat_b1_ms"], "b128": base["lat_b128_ms"], "train_s": base["train_time_s"],
        "e_dense": energy_uj(base["macs"], base["params"]),
        "e_ideal": energy_uj(base["macs"], base["params"]),
    }]
    un = {r["sparsity"]: r for r in read_json("unstructured.json") if r["scope"] == "global"}
    un_lat = {r["sparsity"]: r for r in lat["unstructured_global"]}
    for s in PICK_UNSTRUCTURED:
        if s not in un:
            continue
        r, l = un[s], un_lat[s]
        rows.append({
            "model": f"Unstructured global {s:.0%}", "data_samples": base_samples + N * CFG["finetune_epochs"],
            "labels": "hard", "acc": r["acc_after_finetune"], "params": base["params"],
            "nonzero": r["nonzero_params"], "size": l["size_dense"],
            "best_size": min(l["size_csr_int32"], l["size_dense"]),
            "macs": r["macs"], "macs_nz": r["macs_nonzero"], "b1": l["dense_b1"], "b128": l["dense_b128"],
            "train_s": base["train_time_s"] + r["finetune_s"],
            "e_dense": energy_uj(r["macs"], base["params"]),
            "e_ideal": energy_uj(r["macs_nonzero"], 2 * r["nonzero_params"]),
        })
    for f in PICK_STRUCTURED:
        r = next((x for x in st if abs(x["filters_removed"] - f) < 1e-9), None)
        if r is None:
            continue
        rows.append({
            "model": f"Structured -{f:.0%} filters", "data_samples": base_samples + N * CFG["finetune_epochs"],
            "labels": "hard", "acc": r["acc_after_finetune"], "params": r["params"], "nonzero": r["params"],
            "size": r["size_bytes"], "best_size": r["size_bytes"], "macs": r["macs"], "macs_nz": r["macs"],
            "b1": r["lat_b1_ms"], "b128": r["lat_b128_ms"], "train_s": base["train_time_s"] + r["finetune_s"],
            "e_dense": energy_uj(r["macs"], r["params"]), "e_ideal": energy_uj(r["macs"], r["params"]),
        })
    for key, label, labels in [("student_plain", "Student, plain", "hard"),
                               ("student_kd", "Student, distilled", "hard + teacher soft")]:
        r = dist[key]
        extra = base_samples if key == "student_kd" else 0   # KD needs a trained teacher first
        rows.append({
            "model": label, "data_samples": N * CFG["student_epochs"] + extra, "labels": labels,
            "acc": r["test_acc"], "params": r["params"], "nonzero": r["params"],
            "size": r["size_bytes"], "best_size": r["size_bytes"], "macs": r["macs"], "macs_nz": r["macs"],
            "b1": r["lat_b1_ms"], "b128": r["lat_b128_ms"],
            "train_s": r["train_time_s"] + (base["train_time_s"] if key == "student_kd" else 0),
            "e_dense": energy_uj(r["macs"], r["params"]), "e_ideal": energy_uj(r["macs"], r["params"]),
        })
    write_json("efficiency.json", rows)

    for r in rows:
        r["acc_pct"] = 100 * r["acc"]
        r["samples_m"] = r["data_samples"] / 1e6
        r["size_h"], r["best_h"] = fmt_bytes(r["size"]), fmt_bytes(r["best_size"])
        r["mmacs"], r["mmacs_nz"] = r["macs"] / 1e6, r["macs_nz"] / 1e6
    cols = [("model", None), ("acc_pct", "{:.2f}%"),
            ("samples_m", "{:.2f}"), ("labels", None),                       # DATA
            ("params", "{:,}"), ("nonzero", "{:,}"), ("size_h", None), ("best_h", None),  # MODEL
            ("mmacs", "{:.1f}"), ("mmacs_nz", "{:.1f}"), ("b1", "{:.3f}"), ("b128", "{:.2f}"),  # COMPUTE
            ("e_dense", "{:.1f}"), ("e_ideal", "{:.1f}"), ("train_s", "{:.0f}")]             # ENERGY
    headers = ["Model", "Test acc",
               "DATA: training samples processed (M, incl. teacher)", "DATA: supervision",
               "MODEL: params", "MODEL: non-zero params", "MODEL: dense size", "MODEL: best format size",
               "COMPUTE: MMACs/img (dense)", "COMPUTE: MMACs/img (non-zero)", "COMPUTE: latency B=1 (ms)",
               "COMPUTE: latency B=128 (ms)", "ENERGY: µJ/img dense exec (est.)",
               "ENERGY: µJ/img ideal sparse (est.)", "ENERGY: total training time (s)"]
    write_text("efficiency_table.md", md_table(rows, cols, headers))


if __name__ == "__main__":
    main()
