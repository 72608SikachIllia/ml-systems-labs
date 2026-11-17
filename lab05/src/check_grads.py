"""Task 4: verify the engine against PyTorch autograd and numerical gradients.

Main test (from the manual):  f = ((a*b + c)**2).relu().sum()
a, b, c are vectors of 5 numbers. Our engine is scalar, so the vectors are
lists of Value and .sum() is a plain Python sum over the elements.

Two extra tests:
  * reuse  - a node used several times (x*x + x*y + x) checks that gradients
             are accumulated and not overwritten;
  * all ops - an expression with every operation of the engine (relu with
             negative inputs, sigmoid, log, exp, division, subtraction).
"""
import csv

import numpy as np

from common import GRAD_TOL, RESULTS, SEED, save_json, try_import_torch
from engine import Value

N = 5
H = 1e-6  # step for central differences


def f_main(a, b, c):
    return sum(((ai * bi + ci) ** 2).relu() for ai, bi, ci in zip(a, b, c))


def f_reuse(a, b, c):
    return sum(ai * ai + ai * bi + ai for ai, bi in zip(a, b)) + sum(c) * 0


def f_all_ops(a, b, c):
    total = 0
    for ai, bi, ci in zip(a, b, c):
        total = total + ((ai * bi - ci).sigmoid()).log() \
            + (ai - ci).relu() * bi ** 3 / 2 \
            + (ci * 0.5).exp() / (1 + ai ** 2)
    return total


def f_all_ops_torch(a, b, c):
    import torch
    return (torch.log(torch.sigmoid(a * b - c))
            + torch.relu(a - c) * b ** 3 / 2
            + torch.exp(c * 0.5) / (1 + a ** 2)).sum()


TESTS = {
    "main ((a*b + c)**2).relu().sum()": (f_main, lambda a, b, c: ((a * b + c) ** 2).relu().sum()),
    "reuse (x*x + x*y + x)": (f_reuse, lambda a, b, c: (a * a + a * b + a).sum() + c.sum() * 0),
    "all ops": (f_all_ops, f_all_ops_torch),
}


def engine_grads(fn, a, b, c):
    va, vb, vc = ([Value(x) for x in v] for v in (a, b, c))
    out = fn(va, vb, vc)
    out.backward()
    return out.data, [np.array([v.grad for v in vs]) for vs in (va, vb, vc)]


def numerical_grads(fn, a, b, c):
    """Central differences in float64: (f(x+h) - f(x-h)) / 2h for every input."""
    def f(*vecs):
        # forward pass only: the Value graph is built but backward() is never called
        res = fn(*[[Value(float(x)) for x in v] for v in vecs])
        return res.data

    vecs = [np.array(v, dtype=np.float64) for v in (a, b, c)]
    grads = []
    for k in range(3):
        g = np.zeros(N)
        for i in range(N):
            plus = [v.copy() for v in vecs]
            minus = [v.copy() for v in vecs]
            plus[k][i] += H
            minus[k][i] -= H
            g[i] = (f(*plus) - f(*minus)) / (2 * H)
        grads.append(g)
    return grads


def torch_grads(torch_fn, a, b, c):
    torch = try_import_torch()
    if torch is None:
        return None, None
    ta, tb, tc = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (a, b, c))
    out = torch_fn(ta, tb, tc)
    out.backward()
    return out.item(), [t.grad.numpy() for t in (ta, tb, tc)]


def main():
    rng = np.random.default_rng(SEED)
    a, b, c = (rng.normal(size=N).tolist() for _ in range(3))

    rows, summary = [], {}
    all_ok = True
    for name, (fn, torch_fn) in TESTS.items():
        val, g_eng = engine_grads(fn, a, b, c)
        g_num = numerical_grads(fn, a, b, c)
        t_val, g_torch = torch_grads(torch_fn, a, b, c)

        test_max = {"vs_numerical": 0.0, "vs_torch": None}
        for var, ge, gn, gt in zip("abc", g_eng, g_num,
                                   g_torch if g_torch else [None] * 3):
            d_num = float(np.max(np.abs(ge - gn)))
            d_torch = float(np.max(np.abs(ge - gt))) if gt is not None else None
            test_max["vs_numerical"] = max(test_max["vs_numerical"], d_num)
            if d_torch is not None:
                test_max["vs_torch"] = max(test_max["vs_torch"] or 0.0, d_torch)
            rows.append({
                "test": name, "input": var,
                "engine_grad": np.array2string(ge, precision=6),
                "torch_grad": np.array2string(gt, precision=6) if gt is not None else "n/a",
                "max_abs_diff_vs_torch": d_torch if d_torch is not None else "n/a",
                "max_abs_diff_vs_numerical": d_num,
            })

        ok = test_max["vs_numerical"] < GRAD_TOL and (
            test_max["vs_torch"] is None or test_max["vs_torch"] < GRAD_TOL)
        all_ok &= ok
        summary[name] = {
            "engine_value": val,
            "torch_value": t_val,
            "max_abs_diff_vs_torch": test_max["vs_torch"],
            "max_abs_diff_vs_numerical": test_max["vs_numerical"],
            "pass": bool(ok),
        }
        print(f"{name:38s} vs torch: {test_max['vs_torch']}  "
              f"vs numerical: {test_max['vs_numerical']:.2e}  {'PASS' if ok else 'FAIL'}")

    with open(RESULTS / "grad_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_json({"tolerance": GRAD_TOL, "inputs": {"a": a, "b": b, "c": c},
               "torch_available": try_import_torch() is not None,
               "tests": summary, "all_pass": bool(all_ok)}, "grad_check.json")

    if try_import_torch() is None:
        print("WARNING: torch is not installed, only the numerical check was done.")
    if not all_ok:
        raise SystemExit("Gradient check FAILED")


if __name__ == "__main__":
    main()
