"""Is the minimum found by symdist.nearest_point converged?

symdist.nearest_point minimises the distance from a state to a periodic orbit over time shift, rotation and scale with
a grid (720 phases x 97 scales, optimal rotation in closed form, 24 discrete images) followed by a local polish of the
3 best images. Here the distance to EVERY distinct accepted solution of the given sets is recomputed with a three
times finer search (2160 phases x 289 scales, 8 polished images), and for every state the result is compared with the
value in results/shooting_<set>.csv:
    refine          distance from the state to its shooting solution (the nearest accepted orbit)
    T_solver        which accepted solution that is
    within 5%, 10%  the two thresholds used in the paper
Output: results/nearest_check.csv (one row per state) and results/nearest_check.json (totals per set). The sets
given are computed again; the rows of the other sets already in these two files are kept.
Usage: python3 check_nearest_point.py <nproc> <set> [<set> ...]          e.g.  python3 check_nearest_point.py 2 A_GU A_GN A_BHH
"""
import os, sys, csv, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import symdist
from classify_orbits import STATES_OF
from symmetric_solutions import accepted_solutions
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
FINE = dict(n=2160, n_lam=289, n_polish=8)

def one(job):
    label, z0, sols = job; z0 = np.array(z0, float); seen = {}; best = None
    for Tg, T, rel, z in sorted(sols, key=lambda s: s[2]):          # same order and same definition of "distinct" as symmetric_solutions.py
        key = (round(T, 7), round(rel, 7))
        if key in seen: continue
        seen[key] = 1; r = symdist.nearest_point(np.array(z, float), T, z0, **FINE)
        if best is None or r["dist"] < best[0] - 1e-12: best = (r["dist"], T, rel)
    return label, best

if __name__ == "__main__":
    nproc = int(sys.argv[1]); rows = []; tot = {}
    for name in sys.argv[2:]:
        sols = accepted_solutions(name); sh = pd.read_csv(os.path.join(RES, f"shooting_{name}.csv")).set_index("label")
        z0s = {r["label"]: json.loads(r["z0"]) for r in csv.DictReader(open(os.path.join(HERE, "states", STATES_OF.get(name, name) + ".csv")))}
        jobs = [(l, z0s[l], s) for l, s in sols.items() if s]
        with Pool(nproc) as pool: res = pool.map(one, jobs, chunksize=2)
        t = dict(states=len(res), distinct_solutions=int(sh.n_distinct.sum()), largest_difference=0.0, other_solution=0, changes_5pct=0, changes_10pct=0, larger_with_fine=0)
        for label, (d, T, rel) in res:
            s = sh.loc[label]; diff = d - s.refine; same = abs(T - s.T_solver) < 1e-9 and abs(rel - s.d_solver) < 1e-9
            rows.append(dict(set=name, label=label, refine=s.refine, refine_fine=d, difference=diff, same_solution=int(same), T_solver=s.T_solver, T_solver_fine=T))
            t["largest_difference"] = max(t["largest_difference"], abs(diff)); t["other_solution"] += int(not same); t["larger_with_fine"] += int(diff > 1e-9)
            t["changes_5pct"] += int((d < 0.05) != (s.refine < 0.05)); t["changes_10pct"] += int((d < 0.10) != (s.refine < 0.10))
        tot[name] = t; print(name, t, flush=True)
    fc, fj = os.path.join(RES, "nearest_check.csv"), os.path.join(RES, "nearest_check.json"); new = pd.DataFrame(rows)
    if os.path.exists(fc) and os.path.exists(fj):          # keep the sets that were not computed again
        old = pd.read_csv(fc); new = pd.concat([old[~old.set.isin(tot)], new], ignore_index=True); tot = {**{k: v for k, v in json.load(open(fj)).items() if k not in tot}, **tot}
    new.to_csv(fc, index=False); json.dump(tot, open(fj, "w"), indent=1)
