"""Independent check of the orbits that the paper reports. Uses numpy and scipy only: no other file of this folder.

The whole analysis reduces, for every starting state z0, to one statement:
    "the periodic orbit through the point z_orbit, with period T, lies at the relative distance d from z0".
This script tests that statement directly, for every state of a set:
  1. periodic    z_orbit is integrated over T with scipy's DOP853 (rtol 1e-13, atol 1e-15) and must return to itself;
  2. distance    d = |z_orbit - z0| / |z0|, computed here, against the column "refine" of the result file;
  3. family      T* = T |E|^1.5 and L* = L |E|^0.5, computed here, against the columns T_star, L_star;
  4. admissible  E < 0 and no two bodies closer than 0.01 along the orbit.
It then counts the states with an orbit within 5% and within 10%.
What it does NOT test: whether an even nearer orbit exists (the counts are lower bounds; the paper says so).

Three equal masses, G = m = 1.  Order of the 12 numbers: x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3.
Input:  states/<set>.csv (label, z0)  and  results/orbits_<set>.csv (label, closed, z_orbit, T, refine, T_star, L_star).
Usage (inside the baseline folder):  python3 verify_independent.py [set ... | all]
        default: A_GU A_GN A_BHH B B_clean (one minute);  "all" = every results/orbits_<set>.csv (three minutes;
        tests/verify_independent.txt of the package is its output)
"""
import os, sys, csv, json
import numpy as np
from scipy.integrate import solve_ivp

HERE = os.environ.get("BASELINE_DIR") or os.path.dirname(os.path.abspath(__file__))
STATES = {"B": "B_random", "B_clean": "B_random_clean", "sweep_GN": "A_sweep_GN", "sweep_BHH": "A_sweep_BHH"}   # result name -> states file
PAIRS = [(0, 1), (0, 2), (1, 2)]

def rhs(t, y):
    """equations of motion"""
    r, v = y[:6].reshape(3, 2), y[6:].reshape(3, 2)
    a = np.zeros((3, 2))
    for i, j in PAIRS:
        d = r[j] - r[i]
        f = d / np.linalg.norm(d) ** 3
        a[i] += f
        a[j] -= f
    return np.concatenate([v.ravel(), a.ravel()])

def energy_and_angular_momentum(z):
    r, v = z[:6].reshape(3, 2), z[6:].reshape(3, 2)
    E = 0.5 * (v ** 2).sum() - sum(1 / np.linalg.norm(r[i] - r[j]) for i, j in PAIRS)
    L = (r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]).sum()
    return E, L

def check_set(name):
    z0 = {r["label"]: np.array(json.loads(r["z0"])) for r in csv.DictReader(open(os.path.join(HERE, "states", STATES.get(name, name) + ".csv")))}
    rows = list(csv.DictReader(open(os.path.join(HERE, "results", f"orbits_{name}.csv"))))
    n = bound = far = w5 = w10 = 0
    closure = d_dist = d_T = d_L = 0.0
    for r in rows:
        if r["closed"] != "1":          # no orbit is reported for this state
            continue
        n += 1
        z, T, start = np.array(json.loads(r["z_orbit"])), float(r["T"]), z0[r["label"]]
        sol = solve_ivp(rhs, [0, T], z, method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
        closure = max(closure, np.linalg.norm(sol.y[:, -1] - z))                              # 1. periodic
        d = np.linalg.norm(z - start) / np.linalg.norm(start)                                 # 2. distance
        d_dist = max(d_dist, abs(d - float(r["refine"])))
        E, L = energy_and_angular_momentum(z)                                                 # 3. family
        d_T = max(d_T, abs(T * abs(E) ** 1.5 - float(r["T_star"])))
        d_L = max(d_L, abs(abs(L) * abs(E) ** 0.5 - abs(float(r["L_star"]))))
        Y = sol.sol(np.linspace(0, T, 4000))                                                  # 4. admissible
        approach = min(np.hypot(Y[2 * i] - Y[2 * j], Y[2 * i + 1] - Y[2 * j + 1]).min() for i, j in PAIRS)
        bound += E < 0
        far += approach > 0.01
        w5 += d < 0.05
        w10 += d < 0.10
    print(f"{name:16s} {len(rows):6d} {n:6d} | {closure:13.1e} | {d_dist:9.1e} {d_T:9.1e} {d_L:9.1e} | {bound:5d} {far:9d} | {w5:5d} {w10:5d}", flush=True)
    return len(rows), n, closure, d_dist, d_T, d_L, bound, far

if __name__ == "__main__":
    sets = sys.argv[1:] or ["A_GU", "A_GN", "A_BHH", "B", "B_clean"]
    if sets == ["all"]:
        sets = sorted(f[7:-4] for f in os.listdir(os.path.join(HERE, "results")) if f.startswith("orbits_") and f != "orbits_mac_GU.csv")
    print(f"{'':16s} {'':6s} {'with':>6s} | {'largest':>13s} | {'largest difference from':^29s} | {'':5s} {'approach':>9s} | {'within':>5s} {'within':>5s}")
    print(f"{'set':16s} {'states':>6s} {'orbit':>6s} | {'closure error':>13s} | {'distance':>9s} {'T*':>9s} {'|L*|':>9s} | {'E < 0':>5s} {'> 0.01':>9s} | {'5%':>5s} {'10%':>5s}")
    res = [check_set(name) for name in sets]
    print(f"\n{len(sets)} sets, {sum(r[0] for r in res)} states, {sum(r[1] for r in res)} with an orbit. Largest closure error {max(r[2] for r in res):.1e}. "
          f"Largest differences from the result files: distance {max(r[3] for r in res):.1e}, T* {max(r[4] for r in res):.1e}, |L*| {max(r[5] for r in res):.1e}. "
          f"E < 0 for {sum(r[6] for r in res)}; no approach closer than 0.01 for {sum(r[7] for r in res)}.")
