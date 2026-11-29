"""Four ways to measure how far a state is from the periodic orbits that the shooting protocol accepts for it.
  raw        distance to the initial condition that the solver returned, |z_solver - z0| / |z0|     (the submission)
  centred    the same after moving the centre of mass of the returned solution to the origin        (translation only)
  continuous distance to the nearest point of the orbit under translation, time shift, rotation and scaling
  all        the rule of the paper: in addition reflection, time reversal and relabelling of the three equal bodies
For each measure the shooting solution of a state is the accepted orbit with the smallest distance.
"With the closed form": the orbit kept is the nearest of that shooting solution and the admitted Euler and Lagrange
projections, as in the paper (a projection is the nearest point of its family, so its distance is the same in all four
measures). Counts of states within 10% and 5%, per set.
Output: results/distance_measures.csv (one row per state; read by make_paper_numbers.py) and the tables printed here.
Usage (inside the baseline folder):  python3 distance_measures.py [nproc=2] [set ...]     default: A_GU A_GN A_BHH B B_clean
                                     three minutes on 2 cores
"""
import os, sys, json, csv
import numpy as np
from multiprocessing import Pool
HERE = os.environ.get("BASELINE_DIR") or os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import symdist, symmetric_solutions as ss, classify_orbits as co

def one(job):
    label, z0, sols = job; z0 = np.array(z0, float); n0 = np.linalg.norm(z0); out = dict(label=label, n=len(sols))
    if not sols: return out
    raw = cen = con = np.inf; off = 0.0; seen = set()
    for Tg, T, rel, z in sols:
        key = (round(T, 7), round(rel, 7))
        if key in seen: continue
        seen.add(key); z = np.array(z, float); zc = symdist.centre(z)
        d_raw = np.linalg.norm(z - z0) / n0
        if d_raw < raw: raw = d_raw; off = np.linalg.norm(z - zc) / n0          # displacement of the centre of mass of the solution with the smallest raw distance
        cen = min(cen, np.linalg.norm(zc - z0) / n0)
        con = min(con, symdist.nearest_point(z, T, z0, discrete=False)["dist"])
    return dict(out, raw=raw, centred=cen, continuous=con, cm_offset=off)

if __name__ == "__main__":
    a = sys.argv[1:]; nproc = int(a.pop(0)) if a and a[0].isdigit() else 2
    names = a or ["A_GU", "A_GN", "A_BHH", "B", "B_clean"]; rows = []
    for name in names:
        sols = ss.accepted_solutions(name); cf = co.closed_form(name)
        z0s = {r["label"]: json.loads(r["z0"]) for r in csv.DictReader(open(os.path.join(HERE, "states", co.STATES_OF.get(name, name) + ".csv")))}
        beta = {r["label"]: float(r["refine"]) if r["closed"] == "1" else np.inf for r in csv.DictReader(open(os.path.join(HERE, "results", f"shooting_{name}.csv")))}
        with Pool(nproc) as pool: res = pool.map(one, [(l, z0s[l], sols.get(l, [])) for l in z0s], chunksize=2)
        for r in res:
            proj = min([c[0] for c in cf[r["label"]][2]], default=np.inf)
            rows.append(dict(set=name, label=r["label"], raw=r.get("raw", np.inf), centred=r.get("centred", np.inf), continuous=r.get("continuous", np.inf),
                             all=beta[r["label"]], projection=proj, cm_offset=r.get("cm_offset", np.nan)))
    import pandas as pd
    d = pd.DataFrame(rows); d.to_csv(os.path.join(HERE, "results", "distance_measures.csv"), index=False)
    M = ["raw", "centred", "continuous", "all"]
    for x in (0.10, 0.05):
        print(f"\nStates within {100 * x:.0f}% (100 per set)")
        print(f"{'':9s} | {'shooting solution alone':^39s} | {'with the closed-form Euler / Lagrange orbits':^44s}")
        print(f"{'set':9s} | " + " ".join(f"{m:>9s}" for m in M) + " | " + " ".join(f"{m:>10s}" for m in M))
        for name in names:
            q = d[d.set == name]
            print(f"{name:9s} | " + " ".join(f"{int((q[m] < x).sum()):9d}" for m in M) + " | " + " ".join(f"{int((np.minimum(q[m], q.projection) < x).sum()):10d}" for m in M))
    print("\nMedian ratio raw / all (states with a shooting solution), and displacement of the centre of mass of the returned solution (fraction of |z0|)")
    for name in names:
        q = d[(d.set == name) & np.isfinite(d.raw)]
        print(f"{name:9s} raw/all median {np.median(q.raw / q['all']):.2f}   continuous/all median {np.median(q.continuous / q['all']):.2f}   "
              f"centre of mass displaced by more than 1% of |z0|: {int((q.cm_offset > 0.01).sum())} of {len(q)} (median {100 * q.cm_offset.median():.2f}%, largest {100 * q.cm_offset.max():.1f}%)")
