"""The shooting solution of every state: the accepted orbit that is nearest to the state.

The shooting protocol (baseline_protocol.py) accepts, for a state z0, a number of periodic orbits (one per successful
T_guess). Each accepted solution is one point of its orbit; translated, shifted in time, rotated, rescaled, reflected,
time-reversed or relabelled, it is the same orbit. Here the distance from z0 to every accepted orbit is taken at the
nearest admissible point of that orbit under these symmetries (symdist.nearest_point), and the orbit with the smallest
distance is the SHOOTING SOLUTION of the state.

Input, per set   results/attempts_<set>.csv.gz   (all attempts; the three ensembles), or
                 results/accepted_<set>.csv.gz   (accepted attempts, reproduced by recompute_accepted.py), or, for the
                 run on the second machine, the one solution stored in results/protocol_mac_GU.csv.
Output           results/shooting_<set>.csv, one row per state:
    closed, n_accepted, n_distinct (distinct accepted solutions), and for the shooting solution
    T_guess, T_solver, z_solver            the solution as the solver returned it
    d_solver                               its distance to z0 (the "refinement distance" of the submission)
    d_solver_min                           the smallest such distance among all accepted solutions of the state
    refine_of_min                          the distance to the orbit of THAT solution (used for the comparison of two machines)
    refine, scale, image, z_near, T_near   the distance to the orbit; the scale factor and the discrete symmetry
                                           (relabelling, reflection, time reversal) of the nearest point; the nearest
                                           point (a state of a periodic orbit, centre of mass at rest) and its period
    same_as_raw                            1 if the shooting solution is also the solution with the smallest d_solver
Usage: python3 symmetric_solutions.py <nproc> [set prefix ...]
"""
import os, sys, csv, json, glob
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import symdist
from classify_orbits import STATES_OF
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
FIELDS = ["label", "closed", "n_accepted", "n_distinct", "T_guess", "T_solver", "d_solver", "d_solver_min", "refine", "refine_of_min", "scale", "image", "T_near", "same_as_raw", "z_solver", "z_near"]

def one(job):
    label, z0, sols = job                       # sols: list of (T_guess, T, rel_norm, z)
    if not sols: return dict(label=label, closed=0, n_accepted=0, n_distinct=0)
    z0 = np.array(z0, float); seen = {}; best = None; of_min = None
    assert np.abs(z0[:6].reshape(3, 2).mean(0)).max() < 1e-9 and np.abs(z0[6:].reshape(3, 2).mean(0)).max() < 1e-9, label          # centre-of-mass frame
    for Tg, T, rel, z in sorted(sols, key=lambda s: s[2]):          # sorted by solver distance: the first one is the solution with the smallest
        key = (round(T, 7), round(rel, 7))
        if key in seen: continue
        seen[key] = 1; r = symdist.nearest_point(np.array(z, float), T, z0)
        if of_min is None: of_min = r["dist"]
        if best is None or r["dist"] < best[0]["dist"] - 1e-12: best = (r, Tg, T, rel, z)
    r, Tg, T, rel, z = best; raw_min = min(s[2] for s in sols)
    return dict(label=label, closed=1, n_accepted=len(sols), n_distinct=len(seen), T_guess=Tg, T_solver=T, d_solver=rel, d_solver_min=raw_min, refine=r["dist"], refine_of_min=of_min, scale=r["lam"], image=r["image"], T_near=r["T"],
                same_as_raw=int(abs(rel - raw_min) < 1e-12), z_solver=json.dumps([float(x) for x in z]), z_near=json.dumps([float(x) for x in r["z"]]))

def accepted_solutions(name):
    """label -> [(T_guess, T, rel_norm, z)]"""
    out = {}
    fa = os.path.join(RES, f"attempts_{name}.csv.gz"); fb = os.path.join(RES, f"accepted_{name}.csv.gz")
    if os.path.exists(fa):
        a = pd.read_csv(fa); a = a[a.outcome == "accepted"]
        for r in a.itertuples(): out.setdefault(r.label, []).append((float(r.T_guess), float(r.T), float(r.rel_norm), json.loads(r.z)))
    elif os.path.exists(fb):
        a = pd.read_csv(fb); assert not a["T"].astype(str).str.startswith("NOT_REPRODUCED").any(), name
        for r in a.itertuples(): out.setdefault(r.label, []).append((float(r.T_guess), float(r[3]), float(r.rel_norm), json.loads(r.z)))
    elif name == "mac_GU":          # second machine: only the solution with the smallest d_solver was stored
        for p in csv.DictReader(open(os.path.join(RES, "protocol_mac_GU.csv"))):
            if p["closed"] == "1": out[p["label"]] = [(float(p["T_guess"]), float(p["T"]), float(p["rel_norm"]), json.loads(p["z_ref"]))]
    else: return None
    return out

if __name__ == "__main__":
    nproc = int(sys.argv[1]); pref = sys.argv[2:]
    for pf in sorted(glob.glob(os.path.join(RES, "protocol_*.csv"))):
        name = os.path.basename(pf)[len("protocol_"):-4]
        if pref and not any(name.startswith(p) for p in pref): continue
        sols = accepted_solutions(name)
        if sols is None: print(name, "no accepted solutions on file: run recompute_accepted.py first", flush=True); continue
        z0s = {r["label"]: json.loads(r["z0"]) for r in csv.DictReader(open(os.path.join(HERE, "states", STATES_OF.get(name, name) + ".csv")))}
        prot = list(csv.DictReader(open(pf))); jobs = [(p["label"], z0s[p["label"]], sols.get(p["label"], [])) for p in prot]
        for p in prot:          # the accepted solutions on file are those of the stored protocol result
            assert (p["closed"] == "1") == (len(sols.get(p["label"], [])) > 0), (name, p["label"])
            if p["closed"] == "1" and name != "mac_GU": assert len(sols[p["label"]]) == int(p["n_accepted"]) and abs(min(s[2] for s in sols[p["label"]]) - float(p["rel_norm"])) < 1e-12, (name, p["label"])
        with Pool(nproc) as pool: rows = pool.map(one, jobs, chunksize=2)
        with open(os.path.join(RES, f"shooting_{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        c = [r for r in rows if r["closed"]]
        print(f"shooting_{name}.csv: {len(rows)} states, {len(c)} with a shooting solution; distinct accepted solutions {sum(r['n_distinct'] for r in c)}; "
              f"nearest orbit is not the solution with the smallest solver distance for {sum(1 - r['same_as_raw'] for r in c)}; "
              f"median solver distance / distance to the orbit {np.median([r['d_solver'] / r['refine'] for r in c]) if c else float('nan'):.2f}", flush=True)
