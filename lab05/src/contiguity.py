"""Task 6 (part 2): tensor shape, dtype, contiguity, and how a non-contiguous
view changes the speed of an operation.

A view like x.t() or x[:, ::2] shares memory with x and only changes the
strides, so it costs nothing to create. But the elements are no longer next
to each other in memory, so ops that read them can be slower. We compare
each view against a contiguous tensor with the same shape and values.
"""
import csv

from common import N_RUNS, RESULTS, SEED, median_time, require_torch, save_json

SIZE = 2048
ITERS = 20


def describe(name, t):
    return {"tensor": name, "shape": list(t.shape), "dtype": str(t.dtype),
            "is_contiguous": t.is_contiguous(), "stride": list(t.stride()),
            "storage_offset": t.storage_offset(),
            "shares_memory_with_x": None}


def main():
    torch = require_torch()
    torch.manual_seed(SEED)
    x = torch.randn(SIZE, SIZE)

    pairs = {
        # name: (non-contiguous view, contiguous copy with same shape and values)
        "x.t() (transpose)": (x.t(), x.t().contiguous()),
        "x[:, ::2] (step slice)": (x[:, ::2], x[:, ::2].contiguous()),
    }

    tensors = [describe("x", x)]
    for name, (view, cont) in pairs.items():
        d = describe(name, view)
        d["shares_memory_with_x"] = view.data_ptr() == x.data_ptr()
        tensors.append(d)
        d2 = describe(name + " .contiguous()", cont)
        d2["shares_memory_with_x"] = cont.data_ptr() == x.data_ptr()
        tensors.append(d2)
    for t in tensors:
        print(f"{t['tensor']:32s} shape={t['shape']} dtype={t['dtype']} "
              f"contiguous={t['is_contiguous']} stride={t['stride']}")

    def ops(t):
        w = torch.randn(t.shape[1], 256)
        return {
            "add (t + 1)": lambda: t + 1,
            "sum(dim=1)": lambda: t.sum(dim=1),
            "exp": lambda: torch.exp(t),
            "matmul (t @ W)": lambda: t @ w,
        }

    rows = []
    with torch.inference_mode():
        for name, (view, cont) in pairs.items():
            ops_view, ops_cont = ops(view), ops(cont)
            for op in ops_view:
                f_v, f_c = ops_view[op], ops_cont[op]
                for f in (f_v, f_c):          # warm-up
                    f()
                med_v, _ = median_time(lambda: [f_v() for _ in range(ITERS)])
                med_c, _ = median_time(lambda: [f_c() for _ in range(ITERS)])
                rows.append({"view": name, "op": op,
                             "contiguous_ms": med_c / ITERS * 1e3,
                             "non_contiguous_ms": med_v / ITERS * 1e3,
                             "slowdown": med_v / med_c})
            # cost of making a copy: what .contiguous() itself costs
            med_copy, _ = median_time(lambda: [view.contiguous() for _ in range(ITERS)])
            rows.append({"view": name, "op": ".contiguous() copy",
                         "contiguous_ms": "", "non_contiguous_ms": med_copy / ITERS * 1e3,
                         "slowdown": ""})

    for r in rows:
        if r["slowdown"] != "":
            print(f"{r['view']:24s} {r['op']:18s} contig {r['contiguous_ms']:7.3f} ms  "
                  f"non-contig {r['non_contiguous_ms']:7.3f} ms  x{r['slowdown']:.2f}")
        else:
            print(f"{r['view']:24s} {r['op']:18s} {r['non_contiguous_ms']:7.3f} ms")

    with open(RESULTS / "contiguity_timing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(RESULTS / "tensor_info.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tensors[0]))
        w.writeheader()
        w.writerows(tensors)
    save_json({"size": SIZE, "iters_per_run": ITERS, "runs": N_RUNS,
               "torch_threads": torch.get_num_threads(),
               "tensors": tensors, "timing": rows}, "contiguity_summary.json")


if __name__ == "__main__":
    main()
