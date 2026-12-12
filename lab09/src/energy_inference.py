"""Task 6 (part 2) - one inference run measured with CodeCarbon, compared with training.

"One inference run" = single-image (batch 1) classification of the full 10,000-image test set.
A single pass takes only a few seconds, shorter than CodeCarbon's sampling can resolve,
so passes are repeated for at least settings.CFG["inference_energy_seconds"] and the energy
is divided by the number of passes / images.

Usage (from the repo root): python lab09/src/energy_inference.py
"""
import time

import torch

from common import CFG, conditions, get_data, load_model, read_json, write_json, write_text
from train_energy import energy_record, tracker


def main():
    cond = conditions("inference energy")
    model = load_model()
    x, _ = get_data()["test"]
    trk = tracker("lab09_inference")
    trk.start()
    t0, passes = time.perf_counter(), 0
    with torch.inference_mode():
        while time.perf_counter() - t0 < CFG["inference_energy_seconds"]:
            for i in range(len(x)):
                model(x[i:i + 1])
            passes += 1
    seconds = time.perf_counter() - t0
    emissions = trk.stop()
    rec = energy_record(trk, emissions, seconds)
    images = passes * len(x)
    rec.update(passes=passes, images=images, conditions=cond,
               energy_kwh_per_run=(rec["energy_kwh"] or 0) / passes,
               emissions_kg_per_run=(emissions or 0) / passes,
               energy_j_per_image=(rec["energy_kwh"] or 0) * 3.6e6 / images,
               emissions_g_per_image=(emissions or 0) * 1000 / images)
    write_json("energy_inference.json", rec)

    tr = read_json("energy_training.json")
    tr_kwh, tr_kg = tr["energy_kwh"] or 0, tr["emissions_kg_co2eq"] or 0
    breakeven = tr_kwh / rec["energy_kwh_per_run"] if rec["energy_kwh_per_run"] else None
    rows = [
        {"run": f"Training ({tr['epochs']} epochs, {tr['samples_processed']:,} samples)", "s": tr["duration_s"],
         "kwh": tr_kwh, "wh": 1000 * tr_kwh, "g": 1000 * tr_kg, "cpu_w": tr["cpu_power_w"], "ram_w": tr["ram_power_w"]},
        {"run": f"Inference run (10,000 test images, batch 1); mean of {passes} passes", "s": seconds / passes,
         "kwh": rec["energy_kwh_per_run"], "wh": 1000 * rec["energy_kwh_per_run"], "g": 1000 * rec["emissions_kg_per_run"],
         "cpu_w": rec["cpu_power_w"], "ram_w": rec["ram_power_w"]},
        {"run": "Per single image", "s": seconds / images, "kwh": rec["energy_kwh_per_run"] / len(x),
         "wh": 1000 * rec["energy_kwh_per_run"] / len(x), "g": 1000 * rec["emissions_kg_per_run"] / len(x),
         "cpu_w": None, "ram_w": None},
    ]
    from settings import md_table
    write_text("energy.md", f"CodeCarbon {'offline'} mode, grid of country **{CFG['country_iso_code']}** "
               f"(CPU model detected: {rec['cpu_model']}).\n\n"
               + md_table(rows, [("run", None), ("s", "{:.4g}"), ("wh", "{:.4g}"), ("g", "{:.4g}"),
                                 ("cpu_w", "{:.1f}"), ("ram_w", "{:.1f}")],
                          ["Run", "Duration (s)", "Energy (Wh)", "CO₂eq (g)", "CPU power (W)", "RAM power (W)"])
               + (f"\nTraining once costs as much energy as about **{breakeven:,.0f} inference runs**, i.e. "
                  f"{breakeven * len(x):,.0f} single-image predictions.\n" if breakeven else ""))
    write_json("energy_summary.json", {"training": tr, "inference": rec, "breakeven_runs": breakeven})


if __name__ == "__main__":
    main()
