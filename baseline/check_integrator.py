"""The compiled integrator (fast_flow.py) against scipy's own DOP853, state by state.

fast_flow is scipy's DOP853 written as a compiled loop: same tableau, same error estimate, same step-size controller,
same tolerances. ONE detail differs: the size of the very first step. scipy chooses it with the RMS norm, fast_flow with
the Euclidean norm, so fast_flow starts with a step up to 14% smaller (factor 12^(-1/16)); from the second step on the
same controller runs. The two therefore do not take identical steps. Both satisfy the same tolerances.

For every starting state of the given sets and for T = 1.0 and T = 3.5 the state z(T) is computed four times:
    fast     fast_flow.flow(z0, T, 1e-10, 1e-12)                               the compiled integrator, as used in the solver
    scipy    solve_ivp(..., method="DOP853", rtol=1e-10, atol=1e-12)           scipy as it is
    scipy*   the same call with first_step = the first step of fast_flow       scipy's own code, same first step
    ref      solve_ivp(..., method="DOP853", rtol=1e-13, atol=1e-15)           reference, 1000 times tighter
Expected, if fast_flow is correct:
    fast and scipy*  take the same number of steps and differ by rounding only (amplified along unstable trajectories);
    fast and scipy   differ by much less than either differs from ref, and neither is systematically nearer to ref.
Usage (inside the baseline folder):  python3 check_integrator.py [set ...]      default: A_GU A_GN A_BHH B_random_clean
                                     about 5 minutes; details in tests/check_integrator.csv
                                     (tests/check_integrator.txt of the package is the output of this script)
"""
import os, sys, csv, json
import numpy as np
from scipy.integrate import solve_ivp
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.environ.get("BASELINE_DIR") or HERE; sys.path.insert(0, BASE)
import fast_flow, baseline_protocol as bp

def first_step_of_fast_flow(y, T, rtol, atol):
    """the first step exactly as fast_flow.flow_fast selects it (lines "select_initial_step" there), in plain numpy"""
    f = np.empty(12); fast_flow.rhs(y, f); scale = atol + np.abs(y) * rtol
    d0 = np.linalg.norm(y / scale); d1 = np.linalg.norm(f / scale)
    h0 = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
    h0 = min(h0, T); f1 = np.empty(12); fast_flow.rhs(y + h0 * f, f1)
    d2 = np.linalg.norm((f1 - f) / scale) / h0
    h1 = max(1e-6, h0 * 1e-3) if (d1 <= 1e-15 and d2 <= 1e-15) else (0.01 / max(d1, d2)) ** (1.0 / 8)
    return min(100 * h0, h1, T)

if __name__ == "__main__":
    sets = sys.argv[1:] or ["A_GU", "A_GN", "A_BHH", "B_random_clean"]; kw = dict(method="DOP853", rtol=1e-10, atol=1e-12)
    os.makedirs(os.path.join(BASE, "tests"), exist_ok=True); out = csv.writer(open(os.path.join(BASE, "tests", "check_integrator.csv"), "w", newline=""))
    out.writerow(["set", "label", "T", "steps_fast", "steps_scipy", "steps_scipy_same_first_step", "fast_vs_scipy", "fast_vs_scipy_same_first_step", "fast_vs_ref", "scipy_vs_ref"])
    print(f"{'':16s} {'':>4s} {'':>6s} | {'fast against scipy as it is':^38s} | {'fast against scipy, same first step':^38s} | {'error against ref (median)':^26s}")
    print(f"{'set':16s} {'T':>4s} {'states':>6s} | {'same steps':>10s} {'median':>9s} {'90%':>8s} {'max':>8s} | {'same steps':>10s} {'median':>9s} {'90%':>8s} {'max':>8s} | {'fast':>12s} {'scipy':>13s}")
    pooled = {1.0: [], 3.5: []}          # the network states together: (fast - scipy, fast - scipy*, fast - ref, scipy - ref, same steps, same steps*)
    for s in sets:
        rows = list(csv.DictReader(open(os.path.join(BASE, "states", s + ".csv"))))
        for T in (1.0, 3.5):
            d, d1, same, same1, ef, es = [], [], 0, 0, [], []
            for r in rows:
                z0 = np.array(json.loads(r["z0"])); zf, status, nf = fast_flow.flow(z0, T, 1e-10, 1e-12)
                a = solve_ivp(bp.rhs, [0, T], z0, **kw); a1 = solve_ivp(bp.rhs, [0, T], z0, first_step=first_step_of_fast_flow(z0, T, 1e-10, 1e-12), **kw)
                b = solve_ivp(bp.rhs, [0, T], z0, method="DOP853", rtol=1e-13, atol=1e-15)
                if status != 0 or a.status != 0 or a1.status != 0 or b.status != 0: continue          # an integration stopped at a collision: nothing to compare
                zr = b.y[:, -1]; nz = np.linalg.norm(zr)
                d.append(np.linalg.norm(zf - a.y[:, -1]) / nz); d1.append(np.linalg.norm(zf - a1.y[:, -1]) / nz); same += nf == len(a.t) - 1; same1 += nf == len(a1.t) - 1
                ef.append(np.linalg.norm(zf - zr) / nz); es.append(np.linalg.norm(a.y[:, -1] - zr) / nz)
                out.writerow([s, r["label"], T, nf, len(a.t) - 1, len(a1.t) - 1, d[-1], d1[-1], ef[-1], es[-1]])
                if s.startswith("A_"): pooled[T].append((d[-1], d1[-1], ef[-1], es[-1], nf == len(a.t) - 1, nf == len(a1.t) - 1))
            p = lambda x: f"{np.median(x):9.1e} {np.percentile(x, 90):8.1e} {max(x):8.1e}"
            print(f"{s:16s} {T:4.1f} {len(d):6d} | {same:10d} {p(d)} | {same1:10d} {p(d1)} | {np.median(ef):12.1e} {np.median(es):13.1e}", flush=True)
    if pooled[1.0]:
        print(f"\nThe {len(pooled[1.0])} network states together (medians of the relative difference):")
        for T in (1.0, 3.5):
            q = np.array(pooled[T], float)
            print(f"  T = {T}: fast against scipy as it is {np.median(q[:, 0]):.1e} (same number of steps in {int(q[:, 4].sum())} of {len(q)}); with the same first step {np.median(q[:, 1]):.1e} "
                  f"(same number of steps in {int(q[:, 5].sum())}); error against the reference: fast {np.median(q[:, 2]):.1e}, scipy {np.median(q[:, 3]):.1e}; "
                  f"fast is nearer to the reference than scipy in {int((q[:, 2] < q[:, 3]).sum())} of {len(q)}")
