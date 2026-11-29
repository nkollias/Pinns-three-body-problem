"""Do orbits that share the invariants (T*, |L*|) coincide?  Symmetry-reduced comparison.

Each orbit is rescaled to E = -1 and represented by the closed curve of its three mutual distances, sorted at every
instant (invariant under rotation, reflection, time reversal, relabelling, phase and scale).  Two orbits are compared
by the Hausdorff distance of these curves.  All non-homographic orbits kept by the protocol from network states
(three ensembles, two sweeps, figure-eight-data run) are grouped by (T*, |L*|) rounded to 4 decimals.
Output: results/shape_check.txt and results/shape_check.json
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_protocol as bp, fast_flow
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); NS = 6000
def shape_curve(z, T, n=NS):
    z = np.asarray(z, float).copy(); a = abs(bp.energy_L(z)[0]); z[:6] *= a; z[6:] /= np.sqrt(a); dt = T * a ** 1.5 / n; out = np.empty((n, 3)); y = z
    for k in range(n):
        r = y[:6].reshape(3, 2); out[k] = np.sort([np.linalg.norm(r[i] - r[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
        y, _, _ = fast_flow.flow(y, dt, 1e-12, 1e-14)
    return out
def hausdorff(A, B): return max(cKDTree(B).query(A)[0].max(), cKDTree(A).query(B)[0].max())
if __name__ == "__main__":
    A = pd.concat([pd.read_csv(os.path.join(RES, f"orbits_{s}.csv")).assign(set=s) for s in ("A_GU", "A_GN", "A_BHH", "sweep_GN", "sweep_BHH", "A_fig8data")], ignore_index=True)
    A = A[(A.closed == 1) & ~A.family.isin(["Lagrange", "Euler"])].copy()
    A["key"] = A.T_star.round(4).map("{:.4f}".format) + "|" + A.L_star.abs().round(4).map("{:.4f}".format)
    keys = sorted(A.key.unique()); reps = {}; within = {}; lines = []
    for k in keys:
        g = A[A.key == k]; r0 = g.iloc[0]; reps[k] = shape_curve(json.loads(r0.z_orbit), r0["T"])
        w = [hausdorff(reps[k], shape_curve(json.loads(r.z_orbit), r["T"])) for _, r in g.iloc[1:].iterrows()]; within[k] = max(w) if w else np.nan
        lines.append(f"group {k:16s} id {r0.id:10s} n={len(g):3d}  max distance to the group's first member: {within[k]:.1e}")
    pairs = sorted((hausdorff(reps[a], reps[b]), a, b) for i, a in enumerate(keys) for b in keys[i + 1:]); wmax = np.nanmax(list(within.values()))
    lines += ["", f"groups: {len(keys)}; orbits: {len(A)}; largest within-group distance: {wmax:.1e}", "five closest pairs of distinct groups:"] + [f"   {d:.3f}  {a}  {b}" for d, a, b in pairs[:5]]
    open(os.path.join(RES, "shape_check.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines[-7:]))
    json.dump(dict(groups=len(keys), orbits=int(len(A)), within_max=float(wmax), between_min=float(pairs[0][0]), between_min_pair=[pairs[0][1], pairs[0][2]], between_second=float(pairs[1][0])),
              open(os.path.join(RES, "shape_check.json"), "w"))
