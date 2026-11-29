"""The orbit kept for every starting state, with its minimal period, invariants and identification.

For every state of every set:
  1. the shooting solution: of the orbits accepted by the shooting protocol (baseline_protocol.py), the one nearest to
     the state, the distance to an orbit being taken at its nearest point under the symmetries of the problem
     (translation, time shift, rotation, scaling, reflection, time reversal, relabelling of the three equal bodies:
     symdist.py; symmetric_solutions.py -> results/shooting_<set>.csv);
  2. the nearest Euler and the nearest Lagrange orbit: the orthogonal projection of the state onto each family
     (homographic.py -> results/homographic_<states>.csv). The projection is a candidate if it is a bound orbit and
     satisfies the conditions of a shooting solution: T in [0.3, 5], no approach closer than 0.01, distance below 2 |z0|;
  3. of these, the orbit NEAREST to the state is kept. Single shooting can miss the (strongly unstable) Euler and
     Lagrange orbits even from a state very close to them; step 2 cannot. The columns *_shooting keep what the
     shooting protocol alone returned.
A shooting solution is brought to a standard form before it is described:
  - number of covers k: closure at T/k, k = 2..12 (tolerance 1e-6), tested on the solution as the solver returned it;
  - the point of the orbit nearest to the state (symdist.py) is a symmetry image of the solver's solution and inherits
    its closure error, amplified along an unstable orbit. It is therefore re-converged by the same solver with the flow
    at 1e-13/1e-15 (polish) and its centre of mass is put back at rest at the origin. This moves the point by
    polish_shift (relative; at most 1e-4) and leaves T*, L* unchanged (checked); the distance to the state is taken
    to the re-converged point.
For the kept orbit:
  - minimal period T = (period of the nearest point) / k;
  - T* = T |E|^1.5 and L* = L_z |E|^0.5 at the minimal period;
  - family: Lagrange if |T* - 6 pi / 2^1.5| < 1e-2, Euler if |T* - 5 pi / 2| < 1e-2; otherwise by the pair
    (T*, |L*|) against the catalogue below: the nearest entry within 1e-6 in both, or "unmatched";
  - the equilateral and collinearity measures along the orbit (columns eq, col; geom = the one of the orbit's own family);
  - refine = refinement distance = distance from the state to the kept orbit, relative to |z_start|; z_orbit = the
    point of the kept orbit nearest to the state, T = its minimal period; closure_ref = closure of (z_orbit, T)
    integrated at 1e-13/1e-15 with scipy (an implementation independent of the one used by the solver);
  - refine_solver (shooting solutions only) = distance to the initial condition that the solver returned, which is
    the "refinement distance" of the original submission; scale = scale factor between the returned solution and z_orbit;
    d_min = closest approach of two bodies along the kept copy (continuous minimum; exceeds 0.01 unless the copy is the
    solver's own solution, whose approach the protocol tests on 2000 samples).
Writes results/orbits_<set>.csv.      Usage:  python3 classify_orbits.py [nproc] [prefix ...]   (default: all sets)
"""
import os, sys, csv, json, glob
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_protocol as bp, fast_flow, symdist
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
TS_L, TS_E = 6 * np.pi / 2 ** 1.5, 5 * np.pi / 2
# The catalogue: every orbit of three equal masses of the Three Body Orbits Atlas (threebodyorbits.com), with T* and |L*|
# computed from the initial conditions of the Atlas by N. Kollias (atlas_invariants_scraper_v9.py, 24 Nov 2026):
# atlas_invariants_equal_mass_results.csv, 2215 entries. The identifier of an orbit is the code of its entry (A6, S4,
# V.1.B, ...). The table is looked for beside this file and, for the copies of the code that collision_limit.py and
# check_other_machine.py make in a subfolder, one level up.
ATLAS_CSV = next((p for p in (os.path.join(HERE, "atlas_invariants_equal_mass_results.csv"), os.path.join(HERE, "..", "atlas_invariants_equal_mass_results.csv"))
                  if os.path.exists(p)), None)
ALIAS = {"Two ovals": "two-ovals"}
EIGHTS = ("V.1.A", "V.1.B")          # the figure-eight choreography and Simo's figure-eight (family "figure-eight"; check_eights.py)
BROUCKE = ("brouckeA", "brouckeR", "brouckeS")          # families of the Atlas whose entries the paper calls BHH-like
def load_catalogue():
    """[(identifier, T*, |L*|, family of the Atlas)]"""
    assert ATLAS_CSV is not None, "atlas_invariants_equal_mass_results.csv is not in this folder"
    out = []
    for r in csv.DictReader(open(ATLAS_CSV, encoding="utf-8-sig", newline="")):
        code = r["Atlas_ID"].split(" ", 1)[1]
        out.append((ALIAS.get(code, code), float(r["Period_invariant_T_star"]), abs(float(r["Angular_momentum_invariant_L_star"])), r["Family"]))
    assert len({c[0] for c in out}) == len(out)
    return out
CATALOGUE = load_catalogue(); ATLAS_FAMILY = {name: fam for name, _, _, fam in CATALOGUE}; TOL_ID = 1e-6
def nearest_entry(Ts, Ls):
    """(distance, identifier) of the catalogue entry nearest to (T*, |L*|); distance = the larger of the two differences"""
    return min((max(abs(Ts - t), abs(abs(Ls) - l)), name) for name, t, l, _ in CATALOGUE)
def minimal_period(z, T, tol=1e-6, kmax=12):
    for k in range(kmax, 1, -1):
        if T / k < 0.05: continue
        y, s, _ = fast_flow.flow(z, T / k, 1e-11, 1e-13)
        if s == 0 and np.linalg.norm(y - z) < tol: return T / k, k
    return T, 1
def catalogue_id(Ts, Ls):
    d, name = nearest_entry(Ts, Ls)
    return name if d < TOL_ID else "unmatched"
def family_of(ident):
    if ident in ("Lagrange", "Euler"): return ident
    if ident in EIGHTS: return "figure-eight"
    return "Broucke" if ATLAS_FAMILY.get(ident) in BROUCKE else "other"
def geometry(z, T, n=48):
    """Largest values along the orbit of the two measures defined in the paper:
       equilateral measure max|d_ij - mean d| / mean d,  collinearity measure |d_min + d_mid - d_max|."""
    eq = col = 0.0; y = np.array(z, float)
    for _ in range(n):
        r = y[:6].reshape(3, 2); d = np.sort([np.linalg.norm(r[i] - r[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
        eq = max(eq, np.abs(d - d.mean()).max() / d.mean()); col = max(col, abs(d[0] + d[1] - d[2]))
        y, _, _ = fast_flow.flow(y, T / n, 1e-11, 1e-13)
    return eq, col
def polish(z, T):
    """the shooting solver of the protocol restarted from (z, T), with the flow at 1e-13/1e-15"""
    f = lambda v: fast_flow.flow(v[:-1], v[-1], 1e-13, 1e-15)[0] - v[:-1]
    r = least_squares(f, np.r_[np.asarray(z, float), T], xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=60)
    return r.x[:-1], float(r.x[-1])
def shooting_orbit(z_solver, T_solver, z_near, T_near, z0):
    """Standard form of a shooting solution: its nearest point to z0, re-converged, at the minimal period.
    Returns dict(z, T, k, refine, polish_shift, polished)."""
    z_near = np.asarray(z_near, float); z0 = np.asarray(z0, float)
    _, k = minimal_period(symdist.centre(z_solver), float(T_solver)); T = float(T_near) / k; z, Tp = polish(z_near, T)
    z = symdist.centre(z)          # the solver does not constrain the centre of mass: put it back at rest at the origin
    E0, L0 = bp.energy_L(z_near); E1, L1 = bp.energy_L(z); shift = float(np.linalg.norm(z - z_near) / np.linalg.norm(z_near))
    ok = shift < 1e-4 and abs(Tp * abs(E1) ** 1.5 - T * abs(E0) ** 1.5) < 1e-5 and abs(abs(L1) * abs(E1) ** 0.5 - abs(L0) * abs(E0) ** 0.5) < 1e-5
    if not ok: z, Tp = z_near, T          # kept as it was, and reported: polished = 0 (make_paper_numbers.py asserts that this does not occur)
    return dict(z=z, T=Tp, k=k, refine=float(np.linalg.norm(z - z0) / np.linalg.norm(z0)), polish_shift=shift, polished=int(ok))
FIELDS = ["label", "closed", "family", "id", "T", "k", "T_star", "L_star", "E", "refine", "closure_ref", "geom", "eq", "col", "z_orbit", "source", "scale", "refine_solver", "polish_shift", "polished", "d_min",
          "closed_shooting", "family_shooting", "id_shooting", "refine_shooting", "T_star_shooting", "refine_solver_shooting", "refine_solver_min", "d_euler", "d_lagrange"]
# protocol set -> file of starting states (where the names differ)
STATES_OF = {"B": "B_random", "B_clean": "B_random_clean", "sweep_GN": "A_sweep_GN", "sweep_BHH": "A_sweep_BHH", "mac_GU": "A_GU"}

def closed_form(name):
    """label -> (d_euler, d_lagrange, admissible members [(distance, family, state, T)]).
    A family offers a candidate if the projection of the state onto it (homographic.py) is a bound orbit that
    satisfies the conditions of a shooting solution: T in [T_LO, T_HI], no approach closer than D_MIN (the smallest
    separation of two bodies along the orbit is a (1 - e) for Euler and sqrt(3) a (1 - e) for Lagrange), and
    distance below REL_MAX |z0|."""
    f = os.path.join(RES, f"homographic_{STATES_OF.get(name, name)}.csv"); out = {}
    if not os.path.exists(f): return None
    for r in csv.DictReader(open(f)):
        cand = []
        for fam, key, fac in (("Euler", "euler", 1.0), ("Lagrange", "lagrange", 3 ** 0.5)):
            if r[f"bound_{key}"] != "1": continue
            T = float(r[f"T_{key}"]); e = float(r[f"e_{key}"]); d = float(r[f"d_{key}"]); a = float(r[f"a_{key}"])
            if bp.T_LO <= T <= bp.T_HI and fac * a * (1 - e) > bp.D_MIN and d < bp.REL_MAX:
                cand.append((d, fam, np.array(json.loads(r[f"z_{key}"])), T))
        out[r["label"]] = (float(r["d_euler"]), float(r["d_lagrange"]), cand)
    return out

def describe(z, T):
    """invariants, identification and geometric measures of the periodic orbit (z, T), T minimal"""
    E, Lz = bp.energy_L(z); Ts = T * abs(E) ** 1.5; Ls = Lz * abs(E) ** 0.5
    ident = "Lagrange" if abs(Ts - TS_L) < 1e-2 else "Euler" if abs(Ts - TS_E) < 1e-2 else catalogue_id(Ts, Ls)
    eq, col = geometry(z, T); g = eq if ident == "Lagrange" else col if ident == "Euler" else ""
    return dict(family=family_of(ident), id=ident, T=T, T_star=Ts, L_star=Ls, E=E, geom=g, eq=eq, col=col, z_orbit=json.dumps([float(x) for x in z]))

def _one(job):
    s, (dE, dL, cand), want_closure, z0 = job
    row = dict(label=s["label"], d_euler=dE, d_lagrange=dL, closed_shooting=int(s["closed"] == "1")); shoot = None
    if s["closed"] == "1":
        so = shooting_orbit(json.loads(s["z_solver"]), s["T_solver"], json.loads(s["z_near"]), s["T_near"], z0)
        assert abs(so["refine"] - float(s["refine"])) < 2e-4, (s["label"], so["refine"], s["refine"])
        shoot = dict(describe(so["z"], so["T"]), k=so["k"], refine=so["refine"], source="shooting", scale=float(s["scale"]), refine_solver=float(s["d_solver"]),
                     polish_shift=so["polish_shift"], polished=so["polished"])
        row.update(family_shooting=shoot["family"], id_shooting=shoot["id"], refine_shooting=shoot["refine"], T_star_shooting=shoot["T_star"],
                   refine_solver_shooting=float(s["d_solver"]), refine_solver_min=float(s["d_solver_min"]))
    best = min(cand, key=lambda c: c[0]) if cand else None
    if best is not None and (shoot is None or best[0] < shoot["refine"]):
        d, fam, z, T = best; kept = dict(describe(z, T), k=1, refine=d, source="closed form"); assert kept["id"] == fam, (s["label"], fam, kept["id"])
    else: kept = shoot
    if kept is None: return dict(row, closed=0, family="not closed")
    if want_closure:
        zk = np.array(json.loads(kept["z_orbit"])); kept["closure_ref"] = float(np.linalg.norm(bp.SHOOT_REF(np.r_[zk, kept["T"]])))
        if kept["source"] == "shooting": kept["d_min"] = float(symdist.closest_approach(zk, kept["T"]))          # closest approach along the kept copy, continuous minimum (closed-form orbits: analytic, tested in closed_form())
        if kept["source"] == "closed form": assert kept["closure_ref"] < 1e-8, (s["label"], kept["closure_ref"])          # every closed-form orbit is checked by integration
    return dict(row, closed=1, **kept)

def process(name, nproc=2):
    from multiprocessing import Pool
    sfile = os.path.join(RES, f"shooting_{name}.csv"); ofile = os.path.join(RES, f"orbits_{name}.csv"); cf = closed_form(name)
    assert os.path.exists(sfile), f"results/shooting_{name}.csv is missing: run symmetric_solutions.py first"
    assert cf is not None, f"results/homographic_{STATES_OF.get(name, name)}.csv is missing: run homographic.py first"
    z0s = {r["label"]: json.loads(r["z0"]) for r in csv.DictReader(open(os.path.join(HERE, "states", STATES_OF.get(name, name) + ".csv")))}
    jobs = [(s, cf[s["label"]], name != "mac_GU", z0s[s["label"]]) for s in csv.DictReader(open(sfile))]
    with Pool(nproc) as pool: rows = pool.map(_one, jobs, chunksize=4)
    with open(ofile, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    c = [r for r in rows if r["closed"]]; fam = {}
    for r in c: fam[r["family"]] = fam.get(r["family"], 0) + 1
    print(f"{os.path.basename(ofile):34s} n={len(rows):3d} with an orbit={len(c):3d} (closed by shooting {sum(r['closed_shooting'] for r in rows):3d}; kept from the closed form {sum(r['source'] == 'closed form' for r in c):3d}) "
          f"within 10%: {sum(r['refine'] < .10 for r in c):3d} {fam}", flush=True)
if __name__ == "__main__":
    args = sys.argv[1:]; nproc = int(args.pop(0)) if args and args[0].isdigit() else 2
    for pf in sorted(glob.glob(os.path.join(RES, "protocol_*.csv"))):
        name = os.path.basename(pf)[len("protocol_"):-4]
        if args and not any(name.startswith(a) for a in args): continue
        process(name, nproc)
