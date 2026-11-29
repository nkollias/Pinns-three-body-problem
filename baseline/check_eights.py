"""Two eight-shaped orbits of zero angular momentum: Moore's figure-eight (the choreography) and Simo's figure-eight.

Their scale-free periods T* = T |E|^1.5 differ in the seventh digit (1.5e-6). In the catalogue they are the entries V.1.A
and V.1.B, and the match of classify_orbits.py (nearest entry within 1e-6) tells them apart. This script checks that
without the catalogue. It
  1. re-converges both from the initial conditions published by M. Suvakov (arXiv:1312.7002, Table 1: M8 and S8)
     and prints T*, the choreography defect and the smallest separation;
  2. does the same for the textbook initial conditions of the figure-eight, the ones used in the notebooks of the
     repository (figure-eight data, Section 3);
  3. does the same for the refined orbit of seed 66 (GN) of the submission (statistics.csv of the repository);
  4. measures the distance between the two orbits (symdist.nearest_point);
  5. counts the two among the orbits of family "figure-eight" in results/orbits_<set>.csv by their T* (values of
     step 1), and tests that this agrees with the identifiers V.1.A and V.1.B given by the catalogue.
Choreography defect: |z(T/3) - P z(0)| / |z(0)|, P = the cyclic relabelling of the three bodies that makes it smallest
(zero for a choreography of three bodies).      Usage: python3 check_eights.py REPO_DIR
"""
import os, sys, ast, glob, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_flow, baseline_protocol as bp, symdist, classify_orbits as co
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
T_MOORE, T_SIMO = 9.237681251, 9.237682751          # T* of the two orbits (this script, step 1)

def perm(z, p): return np.r_[z[:6].reshape(3, 2)[list(p)].ravel(), z[6:].reshape(3, 2)[list(p)].ravel()]
def defect(z, T):
    y, _, _ = fast_flow.flow(z, T / 3, 1e-13, 1e-15); return min(np.linalg.norm(y - perm(z, p)) / np.linalg.norm(z) for p in ((1, 2, 0), (2, 0, 1)))
def describe(tag, z, T):
    z = symdist.centre(np.asarray(z, float)); E, Lz = bp.energy_L(z); y, _, _ = fast_flow.flow(z, T, 1e-13, 1e-15)
    print(f"  {tag:46s} T* = {T * abs(E) ** 1.5:.9f}   L* = {Lz * abs(E) ** 0.5:+.0e}   closure {np.linalg.norm(y - z):.0e}   choreography defect {defect(z, T):.1e}   smallest separation at E = -1: {symdist.closest_approach(z, T) * abs(E):.5f}")
def collinear(v1, v2): return np.array([-1, 0, 1, 0, 0, 0, v1, v2, v1, v2, -2 * v1, -2 * v2], float)
def converge(z, T0):
    Ts = np.linspace(T0 - 0.02, T0 + 0.02, 401); cl = [np.linalg.norm(fast_flow.flow(z, T, 1e-12, 1e-14)[0] - z) for T in Ts]
    zp, Tp = co.polish(z, Ts[int(np.argmin(cl))]); return symdist.centre(zp), Tp, float(np.linalg.norm(zp - z) / np.linalg.norm(z))

if __name__ == "__main__":
    repo = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("REPO", "../pinns-three-body-problem")
    print("1. Published initial conditions (Suvakov, arXiv:1312.7002, Table 1), re-converged at 1e-13/1e-15")
    zM, TM, sM = converge(collinear(0.3471128135672417, 0.532726851767674), 6.3250); describe(f"M8, Moore's figure-eight (moved by {sM:.0e})", zM, TM)
    zS, TS, sS = converge(collinear(0.3393928985595663, 0.536191205596924), 6.2917); describe(f"S8, Simo's figure-eight (moved by {sS:.0e})", zS, TS)
    print("2. The figure-eight of the notebooks of the repository (textbook initial conditions as printed, not re-converged)")
    x1, y1, vx3, vy3 = 0.97000436, -0.24308753, -0.93240737, -0.86473146
    describe("x1 = 0.97000436, ..., T = 6.32591398", [x1, y1, -x1, -y1, 0, 0, -vx3 / 2, -vy3 / 2, -vx3 / 2, -vy3 / 2, vx3, vy3], 6.32591398)
    print("3. The refined orbit of seed 66 (GN ensemble) of the submission")
    st = pd.read_csv(os.path.join(repo, "08-Seed_ensemble_experiments/01-Lagrange_Glorot_Normal_100seeds/robustness_GlorotNormal_statistics.csv")); r = st[st.seed == 66].iloc[0]
    describe(f"statistics.csv, family {r.family}, T_star {float(r.T_star):.7f}", bp.from_notebook_order(ast.literal_eval(r.ic_refined)), float(r.T_refined))
    print("4. Distance between the two orbits (relative to the state, 36 points along the first orbit)")
    for tag, (za, Ta), (zb, Tb) in (("from Moore's figure-eight to Simo's", (zM, TM), (zS, TS)), ("from Simo's figure-eight to Moore's", (zS, TS), (zM, TM))):
        d = [symdist.nearest_point(zb, Tb, fast_flow.flow(za, Ta * (j + 0.5) / 36, 1e-12, 1e-14)[0])["dist"] for j in range(36)]
        print(f"  {tag:46s} {100 * min(d):.2f}% to {100 * max(d):.2f}%")
    print('5. Orbits of family "figure-eight" in results/orbits_<set>.csv, split by T* (step 1); the identifiers V.1.A, V.1.B of the catalogue agree for all')
    print(f"  {'set':16s} {'kept':>5s} {'Moore':>6s} {'Simo':>5s}   | {'shooting solution':>17s} {'Moore':>6s} {'Simo':>5s}")
    for f in sorted(glob.glob(os.path.join(RES, "orbits_*.csv"))):
        n = os.path.basename(f)[7:-4]; o = pd.read_csv(f)
        k = o[(o.closed == 1) & (o.family == "figure-eight")]; s = o[(o.closed_shooting == 1) & (o.family_shooting == "figure-eight")]
        if len(k) + len(s) == 0 or n == "mac_GU": continue
        km, ks = int(((k.T_star - T_MOORE).abs() < 5e-7).sum()), int(((k.T_star - T_SIMO).abs() < 5e-7).sum()); sm, ss = int(((s.T_star_shooting - T_MOORE).abs() < 5e-7).sum()), int(((s.T_star_shooting - T_SIMO).abs() < 5e-7).sum())
        assert km + ks == len(k) and sm + ss == len(s), n
        assert km == int((k.id == "V.1.A").sum()) and ks == int((k.id == "V.1.B").sum()) and sm == int((s.id_shooting == "V.1.A").sum()) and ss == int((s.id_shooting == "V.1.B").sum()), n
        print(f"  {n:16s} {len(k):5d} {km:6d} {ks:5d}   | {len(s):17d} {sm:6d} {ss:5d}")
