"""Task 6 (part 1) - one training run of the Lab 3 CNN measured with CodeCarbon.

Also produces the frozen weights (checkpoints/cnn.pt) used by every other benchmark.
CodeCarbon runs in offline mode with a fixed country (settings.CFG["country_iso_code"]),
so no network access is needed and the grid-intensity assumption is explicit.

Usage (from the repo root): python lab09/src/train_energy.py
"""
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common import CFG, CKPT, RESULTS, conditions, get_data, set_seed, write_json
from models import CNNModel


def tracker(name):
    from codecarbon import OfflineEmissionsTracker
    return OfflineEmissionsTracker(project_name=name, country_iso_code=CFG["country_iso_code"],
                                   measure_power_secs=1, output_dir=str(RESULTS), output_file="emissions.csv",
                                   log_level="error", save_to_file=True)


def energy_record(trk, emissions_kg, seconds):
    d = getattr(trk, "final_emissions_data", None)
    g = (lambda k: getattr(d, k, None)) if d is not None else (lambda k: None)
    return {"emissions_kg_co2eq": emissions_kg, "energy_kwh": g("energy_consumed"), "cpu_energy_kwh": g("cpu_energy"),
            "ram_energy_kwh": g("ram_energy"), "gpu_energy_kwh": g("gpu_energy"), "cpu_power_w": g("cpu_power"),
            "ram_power_w": g("ram_power"), "duration_s": seconds, "country": g("country_name") or CFG["country_iso_code"],
            "cpu_model": g("cpu_model"), "tracking_mode": g("tracking_mode")}


def evaluate(model, split="test"):
    x, y = get_data()[split]
    model.eval()
    with torch.inference_mode():
        return (torch.cat([model(x[i:i + 1000]) for i in range(0, len(x), 1000)]).argmax(1) == y).float().mean().item()


def main():
    cond = conditions("training")
    set_seed()
    x, y = get_data()["train"]
    loader = DataLoader(TensorDataset(x, y), batch_size=CFG["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(CFG["seed"]))
    model = CNNModel()
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])

    trk = tracker("lab09_training")
    trk.start()
    t0 = time.perf_counter()
    for ep in range(CFG["train_epochs"]):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        print(f"epoch {ep + 1}/{CFG['train_epochs']} done ({time.perf_counter() - t0:.1f} s)", flush=True)
    seconds = time.perf_counter() - t0
    emissions = trk.stop()

    torch.save(model.state_dict(), CKPT / "cnn.pt")
    acc = evaluate(model)
    rec = energy_record(trk, emissions, seconds)
    rec.update(test_acc=acc, epochs=CFG["train_epochs"], samples_processed=len(y) * CFG["train_epochs"],
               conditions=cond)
    write_json("energy_training.json", rec)
    print(f"test acc {acc:.4f}; training {seconds:.1f} s, {rec['energy_kwh']} kWh, {emissions} kg CO2eq")


if __name__ == "__main__":
    main()
