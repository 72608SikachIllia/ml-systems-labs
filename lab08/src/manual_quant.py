"""Task 1 - quantize one weight tensor by hand (symmetric, zero-point 0).

    scale = max(|W|) / qmax,  qmax = 2^(b-1) - 1  (127 for int8, 7 for 4-bit, 1 for 2-bit)
    q     = clamp(round(W / scale), -qmax, qmax)        (integer codes)
    W_hat = q * scale                                    (dequantized / reconstructed)

Per-tensor: one scale for the whole tensor. Per-channel: one scale per output channel.
Reports MSE, SQNR, max error, share of weights mapped to 0, and the test accuracy of the
Lab 7 baseline when only this tensor is replaced by its reconstruction.

Usage (from the repo root): python lab08/src/manual_quant.py
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import CFG, RESULTS, evaluate, load_lab07, md_table, write_json, write_text


def quantize(W, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:  # one max per output channel (dim 0), broadcast back to W's shape
        amax = W.abs().flatten(1).max(dim=1).values.view(-1, *([1] * (W.dim() - 1)))
    else:
        amax = W.abs().max()
    scale = (amax / qmax).clamp_min(1e-12)
    q = torch.clamp(torch.round(W / scale), -qmax, qmax).to(torch.int8)
    return q, scale


def dequantize(q, scale):
    return q.float() * scale


def main():
    model = load_lab07(CFG["models"]["baseline"])
    name = CFG["manual_tensor"]
    W = dict(model.named_parameters())[name].detach().clone()
    base_acc = evaluate(model)
    power = W.pow(2).mean().item()
    print(f"{name}: shape {tuple(W.shape)}, {W.numel():,} weights, max|W| {W.abs().max():.4f}, "
          f"baseline acc {base_acc:.4f}")

    rows = []
    for bits in CFG["manual_bits"]:
        for per_channel in (False, True):
            q, scale = quantize(W, bits, per_channel)
            W_hat = dequantize(q, scale)
            err = W_hat - W
            mse = err.pow(2).mean().item()
            theory = (scale.expand_as(W).pow(2) / 12).mean().item()  # uniform-noise model step^2/12
            m = load_lab07(CFG["models"]["baseline"])
            dict(m.named_parameters())[name].data.copy_(W_hat)
            acc_m = evaluate(m)
            rows.append({"bits": bits, "scheme": "per-channel" if per_channel else "per-tensor",
                         "qmax": 2 ** (bits - 1) - 1, "mse": mse, "mse_theory": theory,
                         "sqnr_db": 10 * math.log10(power / mse),
                         "max_abs_err": err.abs().max().item(),
                         "zero_frac": (q == 0).float().mean().item(),
                         "levels_used": int(torch.unique(q).numel()),
                         "acc": acc_m, "acc_drop_pp": 100 * (base_acc - acc_m)})
            r = rows[-1]
            print(f"  {bits}-bit {r['scheme']:11s}: MSE {mse:.3e} (theory {theory:.3e}), "
                  f"SQNR {r['sqnr_db']:.1f} dB, zeros {r['zero_frac']:.1%}, acc {r['acc']:.4f}")

    # worked example: first 6 weights of output channel 0, int8 per-tensor
    q8, s8 = quantize(W, 8, False)
    ex = [{"i": i, "w": W.flatten()[i].item(), "w_div_s": (W.flatten()[i] / s8).item(),
           "q": int(q8.flatten()[i]), "w_hat": dequantize(q8, s8).flatten()[i].item()} for i in range(6)]
    for e in ex:
        e["err"] = e["w_hat"] - e["w"]

    write_json("manual_quant.json", {"tensor": name, "shape": list(W.shape), "baseline_acc": base_acc,
                                     "max_abs_w": W.abs().max().item(), "int8_scale": s8.item(),
                                     "rows": rows, "example": ex})
    cols = [("bits", None), ("scheme", None), ("qmax", None), ("mse", "{:.3e}"), ("mse_theory", "{:.3e}"),
            ("sqnr_db", "{:.1f}"), ("max_abs_err", "{:.4f}"), ("zero_frac", "{:.1%}"),
            ("levels_used", None), ("acc", "{:.4f}"), ("acc_drop_pp", "{:+.2f}")]
    headers = ["Bits", "Scale", "q range ±", "MSE", "MSE theory (Δ²/12)", "SQNR (dB)", "Max |error|",
               "Weights → 0", "Distinct codes", "Model test acc", "Acc drop (pp)"]
    text = (f"Tensor `{name}` of the Lab 7 baseline, shape {tuple(W.shape)} ({W.numel():,} weights), "
            f"max|W| = {W.abs().max():.5f}. Baseline test accuracy {base_acc:.4f}. "
            "Model accuracy is measured with only this tensor replaced by its reconstruction.\n\n"
            + md_table(rows, cols, headers)
            + f"\nWorked example (int8, per-tensor, scale = {s8.item():.6f}):\n\n"
            + md_table(ex, [("i", None), ("w", "{:+.6f}"), ("w_div_s", "{:+.3f}"), ("q", None),
                            ("w_hat", "{:+.6f}"), ("err", "{:+.2e}")],
                       ["#", "W", "W / scale", "q = round(.)", "W_hat = q·scale", "error"]))
    write_text("manual_quant.md", text)

    # plots
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for scheme, st in [("per-tensor", "o-"), ("per-channel", "s--")]:
        rs = [r for r in rows if r["scheme"] == scheme]
        ax[0].plot([r["bits"] for r in rs], [r["mse"] for r in rs], st, label=scheme)
    ax[0].set_yscale("log"); ax[0].set_xticks(CFG["manual_bits"]); ax[0].invert_xaxis()
    ax[0].set_xlabel("bits"); ax[0].set_ylabel("MSE"); ax[0].set_title("Reconstruction error")

    q4, s4 = quantize(W, 4, False)
    ax[1].hist(W.flatten().numpy(), bins=200, color="gray", alpha=0.7)
    for lvl in range(-7, 8):
        ax[1].axvline(lvl * s4.item(), c="tab:red", lw=0.8, alpha=0.7)
    ax[1].set_title("Weight histogram + 4-bit per-tensor levels")
    ax[1].set_xlabel("weight value")

    amax = W.abs().flatten(1).max(dim=1).values
    ax[2].bar(range(len(amax)), amax.numpy(), color="tab:blue")
    ax[2].axhline(W.abs().max().item(), c="tab:red", ls="--", label="per-tensor max")
    ax[2].set_title("max|W| per output channel"); ax[2].set_xlabel("output channel")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(); ax[2].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "manual_quant.png", dpi=150)


if __name__ == "__main__":
    main()
