#!/usr/bin/env python3
"""
Precompute the worst-case (PEP) values used by the interactive figures in the
"Visuals & simulations" section of the homepage.

    pip install pepit cvxpy        # Clarabel ships with recent cvxpy
    python3 compute_pep_data.py    # writes pep-data.js next to this file (~5-10 min)

All problems use the class of L-smooth convex functions (L = 1 by homogeneity)
and the initial condition f(x0) - f* <= 1, so every value is a ratio
    ||grad f(.)||^2 / (L (f(x0) - f*)).

1. Relatively inexact gradient descent (Vernimmen & Glineur, Neurocomputing 2026):
       ||d_k - grad f(x_k)|| <= delta ||grad f(x_k)||,   x_{k+1} = x_k - (h/L) d_k,
   criterion  min_{1<=k<=N} ||grad f(x_k)||^2 / (L (f(x0) - f*))   (as in the paper).
2. Anytime acceleration (Vernimmen & Glineur, OPT 2026): last-iterate criterion
       G_N = ||grad f(x_N)||^2 / (L (f(x0) - f*))
   for OGM-G (Kim & Fessler, 2021) tuned for a horizon T and stopped at k <= T,
   for gradient descent with h = 1, and for the horizon-independent schedule of
   Rotaru et al. (2026), h_k = 1 + 2 / (1 + sqrt(9 - 4 h_{k-1})), h_{-1} = 0.
"""
import json, math, os, sys, time, warnings
from multiprocessing import Pool

warnings.filterwarnings("ignore")

DELTAS = [round(0.05 * i, 2) for i in range(17)]   # 0.00 ... 0.80
H_STEP = 0.05
N_GD = 10        # horizons 1..N_GD for relatively inexact GD
T_MAX = 30       # OGM-G horizons 1..T_MAX
N_ANY = 30       # horizons for the gradient-descent curves of figure 2
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pep-data.js")


def h_recommended(delta):
    """Step size recommended in the Neurocomputing paper (end of the intermediate regime)."""
    if delta == 0:
        return 1.5
    return (3 * delta + 2 - math.sqrt(4 - 3 * delta ** 2)) / (2 * delta * (delta + 1))


def h_grid(delta):
    hmax = 2 / (1 + delta)
    hs = [round(H_STEP * i, 2) for i in range(1, 60) if H_STEP * i < hmax - 1e-9]
    hr = round(h_recommended(delta), 4)
    if all(abs(hr - h) > 1e-6 for h in hs):
        hs.append(hr)
    return sorted(hs)


# --------------------------------------------------------------------------- PEPs
def _pep(kind, args):
    import cvxpy as cp
    from PEPit import PEP
    from PEPit.functions import SmoothConvexFunction
    from PEPit.primitive_steps import inexact_gradient_step

    problem = PEP()
    f = problem.declare_function(SmoothConvexFunction, L=1)
    xs = f.stationary_point()
    fs = f(xs)
    x0 = problem.set_initial_point()
    problem.set_initial_condition(f(x0) - fs <= 1)

    if kind == "inexact":                       # min_{1<=k<=n} ||g_k||^2
        h, delta, n = args
        x = x0
        for _ in range(n):
            x, _, _ = inexact_gradient_step(x, f, gamma=h, epsilon=delta, notion="relative")
            problem.set_performance_metric(f.gradient(x) ** 2)   # several metrics -> min
    elif kind == "ogmg":                        # ||g(x_k)||^2, OGM-G tuned for T, stopped at k
        T, k = args
        th = [1.0]
        for i in range(T):
            th.append((1 + math.sqrt((4 if i < T - 1 else 8) * th[i] ** 2 + 1)) / 2)
        th.reverse()
        x = y_new = x0
        for i in range(k):
            y_old = y_new
            y_new = x - f.gradient(x)
            x = (y_new + (th[i] - 1) * (2 * th[i + 1] - 1) / th[i] / (2 * th[i] - 1) * (y_new - y_old)
                 + (2 * th[i + 1] - 1) / (2 * th[i] - 1) * (y_new - x))
        problem.set_performance_metric(f.gradient(x) ** 2)
    elif kind == "gd":                          # ||g(x_n)||^2 for a step-size list
        x = x0
        for h in args:
            x = x - h * f.gradient(x)
        problem.set_performance_metric(f.gradient(x) ** 2)
    return problem.solve(wrapper="cvxpy", solver=cp.CLARABEL, verbose=0)


def job(task):
    key, kind, args = task
    try:
        return key, float(_pep(kind, args))
    except Exception as exc:                    # keep going; flag the point
        print("failed", key, exc, file=sys.stderr)
        return key, None


def rotaru_steps(n):
    hs, prev = [], 0.0
    for _ in range(n):
        prev = 1 + 2 / (1 + math.sqrt(9 - 4 * prev))
        hs.append(prev)
    return hs


def main():
    t0 = time.time()
    tasks = []
    grids = {d: h_grid(d) for d in DELTAS}
    extra_h0 = sorted({h for d in DELTAS for h in grids[d]} - set(grids[0.0]))
    for d in DELTAS:
        for h in grids[d]:
            for n in range(1, N_GD + 1):
                tasks.append((("inexact", d, h, n), "inexact", (h, d, n)))
    for h in extra_h0:                         # exact GD at the recommended steps, for comparison
        for n in range(1, N_GD + 1):
            tasks.append((("inexact", 0.0, h, n), "inexact", (h, 0.0, n)))
    for T in range(1, T_MAX + 1):
        for k in range(1, T + 1):
            tasks.append((("ogmg", T, k), "ogmg", (T, k)))
    for n in range(1, N_ANY + 1):
        tasks.append((("gd1", n), "gd", [1.0] * n))
        tasks.append((("rotaru", n), "gd", rotaru_steps(n)))

    print(f"{len(tasks)} PEPs to solve", flush=True)
    res = {}
    with Pool(max(1, os.cpu_count() or 1)) as pool:
        for i, (key, val) in enumerate(pool.imap_unordered(job, tasks, chunksize=8)):
            res[key] = val
            if (i + 1) % 250 == 0:
                print(f"  {i + 1}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)

    write_js(build_data(res))
    print(f"done in {time.time() - t0:.0f}s; failures: {sum(v is None for v in res.values())}")


def build_data(res):
    """Compact layout read by visuals.js (values rounded to 4 significant digits)."""
    r4 = lambda v: None if v is None else float(f"{v:.4g}")
    grids = {d: h_grid(d) for d in DELTAS}
    return {
        "meta": {
            "generated": time.strftime("%Y-%m-%d"),
            "solver": "PEPit + CVXPY (Clarabel)",
            "normalization": "L = 1, f(x0) - f* <= 1",
        },
        "inexactGD": {
            "N": N_GD,
            "criterion": "min_{1<=k<=N} ||grad f(x_k)||^2 / (L (f(x0) - f*))",
            "deltas": DELTAS,
            "hRec": [round(h_recommended(d), 4) for d in DELTAS],
            "hMax": [round(2 / (1 + d), 4) for d in DELTAS],
            "h": [grids[d] for d in DELTAS],
            # tau[i][j][n-1]: worst case after n steps for delta = deltas[i], h = h[i][j]
            "tau": [[[r4(res[("inexact", d, h, n)]) for n in range(1, N_GD + 1)] for h in grids[d]] for d in DELTAS],
            # same, with exact gradients (delta = 0) at the same step sizes
            "tau0": [[[r4(res[("inexact", 0.0, h, n)]) for n in range(1, N_GD + 1)] for h in grids[d]] for d in DELTAS],
        },
        "anytime": {
            "Tmax": T_MAX,
            # ogmg[T-1][k-1]: OGM-G tuned for horizon T, stopped at iterate k
            "ogmg": [[r4(res[("ogmg", T, k)]) for k in range(1, T + 1)] for T in range(1, T_MAX + 1)],
            "gd1": [r4(res[("gd1", n)]) for n in range(1, N_ANY + 1)],
            "rotaru": [r4(res[("rotaru", n)]) for n in range(1, N_ANY + 1)],
        },
    }


def write_js(data):
    with open(OUT, "w") as fh:
        fh.write("// Generated by compute_pep_data.py: worst-case values computed with PEPit.\n")
        fh.write("window.PEP_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
