"""Do the early-abandonment rules of the shooting protocol (rule 3 of baseline_protocol.py) lose orbits?

For the given states the T_guess grid is run WITHOUT early abandonment, as in the notebooks: the solver runs until it
stops by itself (or reaches max_nfev = 300), and only the finished attempt is tested, with the acceptance rules of the
protocol (rule 4). Safety net: an evaluation with |T| > 50 stops the attempt; an integration that cannot continue
returns the state it reached, as scipy does; T < 0 is integrated backwards.
Every accepted solution is written, so that the result can be compared with the protocol under the same measure
(distance to the orbit, symdist.py): analyze_guards.py.
Output: one row per state: n_accepted, reasons, seconds, solutions = [[T_guess, T, rel_norm, z], ...].
Usage:  python3 test_guards.py <states.csv> <labels|all> <out.csv> [nproc]
"""
import os, sys, csv, json, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_protocol as bp, fast_flow

def free_attempt(z0, Tg):
    nz0 = np.linalg.norm(z0)
    def f(v):
        if not abs(v[-1]) <= 50: raise bp._Abandon("T_runaway")
        return fast_flow.flow(v[:-1], v[-1], 1e-10, 1e-12, 0.0)[0] - v[:-1]
    try: r = least_squares(f, np.r_[z0, Tg], xtol=1e-10, max_nfev=bp.NFEV_MAX)
    except bp._Abandon as e: return None, e.reason
    except Exception as e: return None, "solver_error:" + type(e).__name__
    z, T = r.x[:-1], r.x[-1]
    if not (bp.T_LO <= T <= bp.T_HI): return None, "T_low" if T < bp.T_LO else "T_high"
    clos = np.linalg.norm(bp.SHOOT(r.x)); E, Lz = bp.energy_L(z); rel = np.linalg.norm(z - z0) / nz0
    if not clos < bp.CLOS_TOL: return None, "not_converged"
    if rel >= bp.REL_MAX: return None, "far"
    if E >= 0: return None, "unbound"
    if bp.min_pair_dist(z, T) <= bp.D_MIN: return None, "collision_on_orbit"
    return [float(Tg), float(T), float(rel), [float(x) for x in z]], "accepted"

def one(args):
    label, z0 = args; z0 = np.array(z0, float); t0 = time.time(); sols = []; reasons = {}
    for Tg in bp.T_GRID:
        s, why = free_attempt(z0, Tg); reasons[why] = reasons.get(why, 0) + 1
        if s is not None: sols.append(s)
    return dict(label=label, n_accepted=len(sols), reasons=json.dumps(reasons, sort_keys=True), seconds=round(time.time() - t0, 1), solutions=json.dumps(sols))

FIELDS = ["label", "n_accepted", "reasons", "seconds", "solutions"]
if __name__ == "__main__":
    states, want, outf = sys.argv[1:4]; nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    rows = [(r["label"], json.loads(r["z0"])) for r in csv.DictReader(open(states))]
    if want != "all": w = set(want.split(",")); rows = [r for r in rows if r[0] in w]
    done = set()
    if os.path.exists(outf): done = {r["label"] for r in csv.DictReader(open(outf))}
    else:
        with open(outf, "w", newline="") as f: csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    rows = [r for r in rows if r[0] not in done]
    with Pool(nproc) as pool:
        for o in pool.imap_unordered(one, rows):
            with open(outf, "a", newline="") as f: csv.DictWriter(f, fieldnames=FIELDS).writerow(o)
            print(o["label"], "accepted without the rules:", o["n_accepted"], f"({o['seconds']} s)", flush=True)
