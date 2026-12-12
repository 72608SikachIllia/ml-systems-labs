"""Task 5 - variant table, accuracy-vs-latency / accuracy-vs-size plots, and the deployment
choice for Cloud, Edge, Mobile and TinyML (rules use the constraints in settings.CFG["targets"]).

Usage (from the repo root): python lab08/src/plot_variants.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from settings import CFG, RESULTS, fmt_bytes, md_table, read_json, write_json, write_text

MARK = {"baseline": "o", "pruned": "^", "distilled": "s"}
COLOR = {"fp32": "tab:blue", "int8 dyn": "tab:orange", "int8": "tab:green"}


def recommend(rows):
    t = CFG["targets"]
    best_acc = max(r["test_acc"] for r in rows)

    def pick(cands, key):
        return min(cands, key=key) if cands else None

    near_best = [r for r in rows if best_acc - r["test_acc"] <= 0.002]
    cloud = pick(near_best, lambda r: r["lat_b128_ms"])
    edge_c = [r for r in rows if r["size_bytes"] <= t["edge_max_bytes"]]
    edge_top = max((r["test_acc"] for r in edge_c), default=None)
    edge = pick([r for r in edge_c if edge_top - r["test_acc"] <= 0.002], lambda r: r["lat_b1_ms"]) if edge_c else None
    mob_c = [r for r in rows if best_acc - r["test_acc"] <= t["mobile_acc_window"] and r["precision"].startswith("int8")]
    mobile = pick(mob_c, lambda r: (r["lat_b1_ms"], r["size_bytes"]))
    tiny_c = [r for r in rows if r["precision"] == "int8" and r["size_bytes"] <= t["tinyml_max_bytes"]]
    tiny = max(tiny_c, key=lambda r: r["test_acc"]) if tiny_c else None

    def desc(r):
        return (f"**{r['variant']}** ({100 * r['test_acc']:.2f}%, {fmt_bytes(r['size_bytes'])}, "
                f"B=1 {r['lat_b1_ms']:.3f} ms, B=128 {r['lat_b128_ms']:.2f} ms)") if r else "**none fits**"

    out = {
        "Cloud": (cloud, f"{desc(cloud)}. In the cloud, memory and storage are cheap, and requests are batched, "
                         "so accuracy comes first and throughput (B=128 latency) second. Among the variants "
                         "within 0.2 pp of the best accuracy, this one has the highest throughput."),
        "Edge": (edge, f"{desc(edge)}. For an edge CPU (Raspberry Pi / gateway class), the size budget is "
                       f"≤ {fmt_bytes(t['edge_max_bytes'])}, the device answers single requests (B=1), and "
                       "int8 kernels (fbgemm/qnnpack) are available. This is the most accurate model under the "
                       "budget, then the fastest at B=1."),
        "Mobile": (mobile, f"{desc(mobile)}. On a phone, the app download size, battery and per-frame latency "
                           f"matter, and qnnpack/XNNPACK int8 kernels are fast on ARM. Among the int8 models within "
                           f"{100 * t['mobile_acc_window']:.1f} pp of the best accuracy, this one has the lowest "
                           "B=1 latency."),
        "TinyML": (tiny, f"{desc(tiny)}. A microcontroller has no OS, often no FPU, and "
                         f"about {fmt_bytes(t['tinyml_max_bytes'])} of flash for weights, so the model must be "
                         "fully int8 (static quantization, int8 activations too) and fit the budget. In practice "
                         "it would be converted to TFLite Micro / CMSIS-NN. Dynamic quant is ruled out because it "
                         "keeps float activations and float convs."),
    }
    return out


def main():
    data = read_json("variants.json")
    rows = data["rows"]
    rec = recommend(rows)
    write_json("deployment.json", {k: (v[0]["variant"] if v[0] else None) for k, v in rec.items()})

    base = rows[0]
    for r in rows:
        r["acc_pct"] = 100 * r["test_acc"]
        r["size"] = fmt_bytes(r["size_bytes"])
        r["x_smaller"] = base["size_bytes"] / r["size_bytes"]
        r["x_faster_b1"] = base["lat_b1_ms"] / r["lat_b1_ms"]
        r["x_faster_b128"] = base["lat_b128_ms"] / r["lat_b128_ms"]
        r["d_acc"] = 100 * (r["test_acc"] - base["test_acc"])
        r["tag"] = "" if r["required"] else " *(extra)*"
        r["name"] = r["variant"] + r["tag"]
    cols = [("name", None), ("precision", None), ("runtime", None), ("params", "{:,}"), ("acc_pct", "{:.2f}%"),
            ("d_acc", "{:+.2f}"), ("size", None), ("x_smaller", "{:.1f}x"), ("lat_b1_ms", "{:.3f}"),
            ("x_faster_b1", "{:.2f}x"), ("lat_b128_ms", "{:.2f}"), ("x_faster_b128", "{:.2f}x")]
    headers = ["Variant", "Precision", "Runtime", "Params", "Test acc", "Δ acc (pp)", "Size", "Smaller",
               "B=1 (ms)", "Faster B=1", "B=128 (ms)", "Faster B=128"]
    write_text("variants.md", f"Quantized backend: **{data['backend']}**. CPU latency, median of "
               f"{CFG['latency_runs_b1']} (B=1) / {CFG['latency_runs_b128']} (B=128) runs. Static quant uses "
               f"{CFG['calib_size']} random training images for calibration. Pruned = Lab 7 structured 50% filters, "
               "distilled = Lab 7 KD student.\n\n" + md_table(rows, cols, headers))
    write_text("deployment.md", "\n".join(f"- **{k}:** {v[1]}" for k, v in rec.items()) + "\n")

    fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
    for r in rows:
        kw = dict(marker=MARK.get(r["source"], "o"), c=COLOR.get(r["precision"], "gray"), s=70,
                  edgecolors="black" if r["runtime"] == "ONNX Runtime" else "none")
        for a, x in zip(ax, (r["lat_b1_ms"], r["lat_b128_ms"], r["size_bytes"] / 1024)):
            a.scatter(x, r["acc_pct"], **kw)
            a.annotate(r["variant"], (x, r["acc_pct"]), textcoords="offset points", xytext=(5, 3), fontsize=7)
    titles = [("latency B=1 (ms)", "Accuracy vs latency (B=1)"), ("latency B=128 (ms)", "Accuracy vs latency (B=128)"),
              ("size (KB, log)", "Accuracy vs size")]
    for a, (xl, tt) in zip(ax, titles):
        a.set_xlabel(xl); a.set_ylabel("test accuracy (%)"); a.set_title(tt); a.grid(alpha=0.3)
    ax[2].set_xscale("log")
    ax[2].axvline(CFG["targets"]["tinyml_max_bytes"] / 1024, ls=":", c="red")
    ax[2].axvline(CFG["targets"]["edge_max_bytes"] / 1024, ls=":", c="purple")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, ls="", c="gray", label=k) for k, m in MARK.items()] + \
              [Line2D([], [], marker="o", ls="", c=c, label=k) for k, c in COLOR.items()] + \
              [Line2D([], [], ls=":", c="red", label="TinyML budget"), Line2D([], [], ls=":", c="purple", label="Edge budget"),
               Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="ONNX Runtime")]
    fig.legend(handles=handles, fontsize=8, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RESULTS / "variants.png", dpi=150)
    print("wrote lab08/results/variants.png")


if __name__ == "__main__":
    main()
