"""Baseline / automatic refinement protocol for the New Astronomy revision (NEWAST-D-26-00431).

Everything in this file is for three equal masses, G = m1 = m2 = m3 = 1 (equations of motion, energy, angular
momentum, centre of mass), as in the paper.

Rules, identical for every starting state z0 (12 numbers, centre-of-mass frame):
  1. T_guess grid: 0.50, 0.52, ..., 3.50 (151 values).
  2. Solver exactly as in the ensemble notebooks (cell 10), except for the limit on the number of evaluations:
     scipy.optimize.least_squares (trf, no bounds) on the 13 unknowns (state, T); residual z(T) - z(0);
     DOP853 rtol 1e-10 / atol 1e-12; xtol 1e-10; max_nfev 300 (the notebooks leave max_nfev at its default).
  3. An attempt is abandoned as soon as one evaluation violates one of the following (reason code in brackets):
       T < 0.3  [T_low]      the shooting residual z(T) - z(0) tends to 0 as T -> 0, so without a lower bound the
                             solver slides to this trivial "solution"; this is the most frequent reason
       T > 5    [T_high]     keeps the search and the integration error bounded
       |z - z0| >= 2 |z0|  [far]        collapse or escape: such a state is no longer a refinement of z0
       two bodies closer than 0.01 at a step of the integrator  [collision]   the integration is not reliable
                             there (the separation is tested at the accepted steps, not between them)
       the integrator cannot continue  [step_underflow]
     NOTE: this is a rule about the path of the solver, not only about its result. An attempt that would leave
     the limits for a few steps and come back is lost. The attempts file (see "run" below) records the reason
     for every attempt, so that this can be examined; see also README.txt, "What the protocol can miss".
  4. A finished attempt is accepted iff closure error < 1e-8 (measured with the solver's own integrator, DOP853
     1e-10/1e-12), E < 0, T in [0.3, 5], |z - z0| < 2 |z0| and no approach closer than 0.01 along the refined
     orbit. Otherwise its reason is [not_converged], [far], [unbound] or [collision_on_orbit].
     closure_ref = the same closure re-integrated at 1e-13/1e-15 (reported only).
  5. (internal) the columns T_min, k_cover, T_star, L_star of the output use a quick test at T/4, T/3, T/2.
     The minimal period and the invariants used in the paper are computed afterwards, for every kept orbit,
     by classify_orbits.py (closure at T/k, k = 2..12, tolerance 1e-6).
  6. Keep the accepted solution with the smallest refinement distance |z_ref - z0| / |z0|;
     none -> "did not close". Every state gets one CSV row (written immediately; reruns skip done rows).

Order of the 12 numbers
  internal order (this file, states/*.csv column z0, results column z_ref):
        [x1, y1, x2, y2, x3, y3, vx1, vy1, vx2, vy2, vx3, vy3]
  notebook order (statistics.csv columns ic_pinn_com and ic_refined; results column z_ref_nb):
        [x1, y1, vx1, vy1, x2, y2, vx2, vy2, x3, y3, vx3, vy3]
  from_notebook_order() and to_notebook_order() convert between them, without any test on the values.

Output of "run", one row per state
  closed, n_accepted, n_grid; outcomes = {abandon_first, abandon, not_closed, rejected, accepted: counts};
  reasons = {reason code: count} for the attempts that were not accepted;
  the kept orbit: T_guess, T, closure, closure_ref, E, Lz, T_star, L_star, rel_norm (refinement distance),
  z_ref (internal order), z_ref_nb (notebook order).
Optional attempts file, one row per attempt (151 per state): outcome, reason, number of evaluations, the last
  T that was evaluated, and for every finished attempt T, closure, E, T*, L*, rel_norm and the state in both orders.

Usage
  python3 baseline_protocol.py states-from-statistics <statistics.csv> <prefix> <states.csv>
        set A: one state per row of a statistics.csv (column ic_pinn_com), label = prefix:seed
  python3 baseline_protocol.py states-random <states_A1.csv> [<states_A2.csv> ...] -- <states.csv>
        set B: 100 random bound states, scale from the 95th percentiles of |r_i|, |v_i| over the set-A states
  python3 baseline_protocol.py states-random-clean <states_A1.csv> [...] -- <states.csv>
        set B': same, keeping only states whose own trajectory has no near-collision (< 0.01) at t = 0 or up to
        t = 3.5 (has_near_collision). This condition is selective: 100 of 1162 bound draws satisfy it.
  python3 baseline_protocol.py states-perturbed <lagrange|bhh|fig8> <level> <states.csv>
        set C: 100 states = data-orbit ICs (centre of mass) + Gaussian perturbation with
        |delta| / |z| = level (e.g. 0.10); the perturbation has zero centre of mass and zero total momentum
  python3 baseline_protocol.py run <states.csv> <out.csv> <labels|all> <nproc> [<attempts.csv>]
        the protocol; labels = comma-separated subset or "all"; with a fifth argument every attempt is written too
"""
import sys, csv, ast, json, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

T_GRID = np.round(np.arange(0.5, 3.5001, 0.02), 2)
T_LO, T_HI = 0.3, 5.0
NFEV_MAX = 300
CLOS_TOL, D_MIN, REL_MAX = 1e-8, 0.01, 2.0
_I = np.array([0, 0, 1]); _J = np.array([1, 2, 2])

class _Abandon(Exception):
    """An evaluation violated rule 3; .reason is the code of the rule."""
    def __init__(self, reason):
        super().__init__(reason); self.reason = reason

# internal order <-> notebook order (see the module docstring); pure re-ordering, no test on the values
_NB = [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
def to_notebook_order(z):
    """[x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3] -> [x1,y1,vx1,vy1,x2,y2,vx2,vy2,x3,y3,vx3,vy3]"""
    return np.asarray(z, float)[_NB]
def from_notebook_order(v):
    """[x1,y1,vx1,vy1,x2,y2,vx2,vy2,x3,y3,vx3,vy3] -> [x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3]"""
    z = np.empty(12); z[_NB] = np.asarray(v, float); return z

# ---------------------------------------------------------------- dynamics (G = 1, m = 1, 1, 1)
def rhs(t, y):
    r = y[:6].reshape(3, 2); v = y[6:].reshape(3, 2)
    d = r[_J] - r[_I]
    f = d * ((d[:, 0] ** 2 + d[:, 1] ** 2) ** -1.5)[:, None]
    a = np.empty((3, 2)); a[0] = f[0] + f[1]; a[1] = -f[0] + f[2]; a[2] = -f[1] - f[2]
    return np.concatenate([v.ravel(), a.ravel()])

def _close_approach(t, y):
    r = y[:6].reshape(3, 2)
    return min(np.linalg.norm(r[i] - r[j]) for i, j in [(0, 1), (0, 2), (1, 2)]) - D_MIN
_close_approach.terminal = True; _close_approach.direction = -1

def flow(z0, T, rtol, atol, n_eval=None, guard=False):
    kw = {} if n_eval is None else {"t_eval": np.linspace(0, T, n_eval)}
    if guard: kw["events"] = _close_approach
    sol = solve_ivp(rhs, [0, T], z0, method="DOP853", rtol=rtol, atol=atol, **kw)
    if guard and sol.status == 1:
        raise _Abandon("collision")  # two bodies came closer than D_MIN: the attempt is abandoned
    return sol

def make_shoot(rtol, atol, guard=False):
    def shoot(v):
        return flow(v[:-1], v[-1], rtol, atol, guard=guard).y[:, -1] - v[:-1]
    return shoot
SHOOT_REF = make_shoot(1e-13, 1e-15)             # scipy, tight tolerances: independent verification (closure_ref)

# Inside the solver, and for the closure that decides acceptance, the DOP853 method of scipy (same tableau, same
# tolerances 1e-10/1e-12, same error estimate and step-size controller) runs in compiled form (fast_flow.py, numba):
# ~150x faster than scipy's Python loop. One detail differs: the first step is chosen with the Euclidean norm
# instead of scipy's RMS norm and is up to 14% smaller, so the two do not take identical steps. Both satisfy the same
# tolerances: on the 300 network states they differ by 5e-12 at T = 1 and 9e-10 at T = 3.5 (medians, relative), while
# each of them differs from a solution at 1e-13/1e-15 by 1e-10 and 1e-8 (check_integrator.py). At T = 3.5 the
# integration error thus reaches the closure threshold; so the closure is always measured with the integrator that
# did the solve (as in the notebook), and every accepted orbit is additionally re-integrated at 1e-13/1e-15 with
# scipy (closure_ref, reported, not used for acceptance).
# Set BASELINE_SLOW=1 to use scipy inside the solver as well (the original, ~150x slower).
if os.environ.get("BASELINE_SLOW") == "1":
    SHOOT = make_shoot(1e-10, 1e-12)
    SHOOT_GUARDED = make_shoot(1e-10, 1e-12, True)
else:
    import fast_flow
    def SHOOT(v):
        return fast_flow.flow(v[:-1], v[-1], 1e-10, 1e-12, 0.0)[0] - v[:-1]
    def SHOOT_GUARDED(v):
        zT, status, _ = fast_flow.flow(v[:-1], v[-1], 1e-10, 1e-12, D_MIN)
        if status != 0:
            raise _Abandon("collision" if status == 1 else "step_underflow")  # 1: two bodies closer than D_MIN; 2: step-size underflow
        return zT - v[:-1]

def energy_L(z):
    r = z[:6].reshape(3, 2); v = z[6:].reshape(3, 2)
    K = 0.5 * (v ** 2).sum(); U = -sum(1.0 / np.linalg.norm(r[i] - r[j]) for i, j in [(0, 1), (0, 2), (1, 2)])
    Lz = (r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]).sum()
    return K + U, Lz

def closure(z, T):
    return np.linalg.norm(SHOOT(np.r_[z, T]))

def min_pair_dist(z, T):
    Y = flow(z, T, 1e-10, 1e-12, 2000).y
    return min(np.hypot(Y[2*i] - Y[2*j], Y[2*i+1] - Y[2*j+1]).min() for i, j in [(0, 1), (0, 2), (1, 2)])

def com_centre(z):
    """Centre-of-mass frame for equal masses: subtract the mean position and the mean velocity.
    (Equal masses are assumed in the whole file, see the module docstring.)"""
    z = np.array(z, float); r = z[:6].reshape(3, 2); v = z[6:].reshape(3, 2)
    return np.concatenate([(r - r.mean(0)).ravel(), (v - v.mean(0)).ravel()])

# ---------------------------------------------------------------- the protocol
def _guarded(shoot, z0, log):
    nz0 = np.linalg.norm(z0)
    def f(v):
        # early abandonment: the criteria of rule 3, applied at every evaluation
        log["n_eval"] += 1; log["v_last"] = v
        T = v[-1]
        if not (T_LO <= T <= T_HI): raise _Abandon("T_low" if T < T_LO else "T_high" if T > T_HI else "T_not_finite")
        if np.linalg.norm(v[:-1] - z0) >= REL_MAX * nz0: raise _Abandon("far")
        return shoot(v)
    return f

def refine_one(z0, Tg):
    """One attempt from (z0, Tg). Returns (accepted solution dict or None, outcome, detail).
    outcome is one of accepted / abandon_first / abandon / not_closed / rejected (as in the result files);
    detail["reason"] says which rule ended the attempt."""
    log = dict(n_eval=0, v_last=np.r_[z0, Tg]); nz0 = np.linalg.norm(z0)
    f = _guarded(SHOOT_GUARDED, z0, log)
    def last():
        v = np.asarray(log["v_last"], float)
        return dict(n_eval=log["n_eval"], T_last=float(v[-1]), rel_last=float(np.linalg.norm(v[:-1] - z0) / nz0))
    try:
        r = least_squares(f, np.r_[z0, Tg], xtol=1e-10, max_nfev=NFEV_MAX)
    except _Abandon as e:
        return None, ("abandon_first" if log["n_eval"] <= 1 else "abandon"), dict(reason=e.reason, **last())
    except Exception as e:   # not a rule of the protocol: a failure inside the solver, recorded under its own name
        return None, ("abandon_first" if log["n_eval"] <= 1 else "abandon"), dict(reason="solver_error:" + type(e).__name__, **last())
    z, T = r.x[:-1], r.x[-1]
    clos = np.linalg.norm(SHOOT(r.x)); E, Lz = energy_L(z); rel = np.linalg.norm(z - z0) / nz0
    d = dict(n_eval=log["n_eval"], T_last=float(T), rel_last=float(rel), nfev=int(r.nfev), status=int(r.status), T=float(T), closure=float(clos),
             E=float(E), Lz=float(Lz), rel_norm=float(rel), z=[float(x) for x in z])
    if clos >= CLOS_TOL or not (T_LO <= T <= T_HI):
        return None, "not_closed", dict(d, reason=("not_converged" if clos >= CLOS_TOL else "T_low" if T < T_LO else "T_high"))
    if rel >= REL_MAX: return None, "rejected", dict(d, reason="far")
    if E >= 0: return None, "rejected", dict(d, reason="unbound")
    if min_pair_dist(z, T) <= D_MIN: return None, "rejected", dict(d, reason="collision_on_orbit")
    Tmin, k = T, 1
    for kk in (4, 3, 2):
        if closure(z, T / kk) < CLOS_TOL:
            Tmin, k = T / kk, kk; break
    sol = dict(T_guess=float(Tg), T=float(T), T_min=float(Tmin), k_cover=k, closure=float(clos),
               closure_ref=float(np.linalg.norm(SHOOT_REF(np.r_[z, Tmin]))),
               E=float(E), Lz=float(Lz), T_star=float(Tmin * abs(E) ** 1.5), L_star=float(Lz * abs(E) ** 0.5),
               rel_norm=float(rel), nfev=int(r.nfev), z_ref=[float(x) for x in z])
    return sol, "accepted", dict(d, reason="", T_min=float(Tmin), k_cover=k)

ATTEMPT_FIELDS = ["label", "T_guess", "outcome", "reason", "n_eval", "nfev", "status", "T_last", "rel_last", "T", "T_min", "k_cover", "closure",
                  "E", "Lz", "T_star", "L_star", "rel_norm", "z", "z_nb"]

def _attempt_row(label, Tg, why, d):
    row = dict(label=label, T_guess=float(Tg), outcome=why, reason=d.get("reason", ""))
    for key in ("n_eval", "nfev", "status", "T_last", "rel_last", "T", "T_min", "k_cover", "closure", "E", "Lz", "rel_norm"): row[key] = d.get(key, "")
    if "z" in d:
        Tm = d.get("T_min", d["T"]); row["T_star"] = Tm * abs(d["E"]) ** 1.5; row["L_star"] = d["Lz"] * abs(d["E"]) ** 0.5
        row["z"] = json.dumps(d["z"]); row["z_nb"] = json.dumps([float(x) for x in to_notebook_order(d["z"])])
    return row

def run_state(args):
    label, z0 = args[0], args[1]; want_attempts = len(args) > 2 and args[2]
    z0 = np.asarray(z0, float); t0 = time.time()
    acc, outcomes, reasons, attempts = [], {}, {}, []
    for Tg in T_GRID:
        r, why, d = refine_one(z0, Tg)
        outcomes[why] = outcomes.get(why, 0) + 1
        if why != "accepted": reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
        if r is not None: acc.append(r)
        if want_attempts: attempts.append(_attempt_row(label, Tg, why, d))
    best = min(acc, key=lambda r: r["rel_norm"]) if acc else None
    return dict(label=label, n_accepted=len(acc), n_grid=len(T_GRID), seconds=round(time.time() - t0),
                n_abandon_first=outcomes.get("abandon_first", 0), outcomes=outcomes, reasons=reasons,
                accepted_T_guess=[r["T_guess"] for r in acc],
                all_T_star=sorted({round(r["T_star"], 4) for r in acc}), best=best, attempts=attempts)

FIELDS = ["label", "closed", "n_accepted", "n_grid", "n_abandon_first", "outcomes", "accepted_T_guess", "all_T_star", "T_guess", "T", "T_min",
          "k_cover", "closure", "closure_ref", "E", "Lz", "T_star", "L_star", "rel_norm", "nfev", "z_ref", "seconds", "reasons", "z_ref_nb"]

def to_row(res):
    b = res["best"] or {}
    return dict(label=res["label"], closed=int(b != {}), n_accepted=res["n_accepted"], n_grid=res["n_grid"],
                n_abandon_first=res["n_abandon_first"], outcomes=json.dumps(res["outcomes"]),
                accepted_T_guess=json.dumps(res["accepted_T_guess"]), all_T_star=json.dumps(res["all_T_star"]),
                T_guess=b.get("T_guess", ""), T=b.get("T", ""), T_min=b.get("T_min", ""), k_cover=b.get("k_cover", ""),
                closure=b.get("closure", ""), closure_ref=b.get("closure_ref", ""), E=b.get("E", ""), Lz=b.get("Lz", ""), T_star=b.get("T_star", ""),
                L_star=b.get("L_star", ""), rel_norm=b.get("rel_norm", ""), nfev=b.get("nfev", ""),
                z_ref=json.dumps(b.get("z_ref", [])), seconds=res["seconds"], reasons=json.dumps(res["reasons"]),
                z_ref_nb=json.dumps([float(x) for x in to_notebook_order(b["z_ref"])] if b else []))

def cmd_run(states_csv, out_csv, want, nproc, attempts_csv=None):
    want = None if want == "all" else set(want.split(","))
    done = {r["label"] for r in csv.DictReader(open(out_csv))} if os.path.exists(out_csv) else set()
    jobs = [(r["label"], ast.literal_eval(r["z0"]), bool(attempts_csv)) for r in csv.DictReader(open(states_csv))
            if (want is None or r["label"] in want) and r["label"] not in done]
    print(f"{len(jobs)} states to do ({len(done)} already in {out_csv}); grid {len(T_GRID)} values", flush=True)
    new = not os.path.exists(out_csv)
    if not new:
        assert next(csv.reader(open(out_csv))) == FIELDS, f"{out_csv} was written by an older version (different columns): write to a new file"
    fa = open(attempts_csv, "a", newline="") if attempts_csv else None
    wa = csv.DictWriter(fa, fieldnames=ATTEMPT_FIELDS) if fa else None
    if fa and fa.tell() == 0: wa.writeheader()
    with open(out_csv, "a", newline="") as f, Pool(nproc) as p:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader(); f.flush()
        for res in p.imap_unordered(run_state, jobs):
            w.writerow(to_row(res)); f.flush()
            if wa: wa.writerows(res["attempts"]); fa.flush()
            b = res["best"]
            print(f"{res['label']}: accepted {res['n_accepted']}/{res['n_grid']}, best T*={b['T_star']:.4f} rel={100*b['rel_norm']:.1f}%" if b
                  else f"{res['label']}: did not close", f"({res['seconds']}s)", flush=True)
    if fa: fa.close()

# ---------------------------------------------------------------- starting states
def write_states(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["label", "z0"])
        for label, z in rows: w.writerow([label, json.dumps([float(x) for x in z])])
    print(f"{len(rows)} states -> {path}")

def cmd_states_from_statistics(stat_csv, prefix, out_csv):
    rows = []
    for r in csv.DictReader(open(stat_csv)):
        z = from_notebook_order(ast.literal_eval(r["ic_pinn_com"]))     # the column is in notebook order
        com = np.abs(z[:6].reshape(3, 2).sum(0)).max(); mom = np.abs(z[6:].reshape(3, 2).sum(0)).max()
        assert com < 1e-9 and mom < 1e-9, f"seed {r['seed']}: ic_pinn_com is not centred in notebook order (|sum r| = {com:.1e}, |sum v| = {mom:.1e})"
        rows.append((f"{prefix}:{r['seed']}", z))
    write_states(out_csv, rows)

def has_near_collision(z, T=T_GRID[-1]):
    """True if two bodies are closer than D_MIN at t = 0, or come closer than D_MIN before t = T (DOP853 at
    1e-12/1e-14), or if the integration cannot be completed. (The event detects only a crossing from above, so the
    separation at t = 0 is tested separately.)"""
    if _close_approach(0.0, np.asarray(z, float)) <= 0: return True
    sol = solve_ivp(rhs, [0, T], z, method="DOP853", rtol=1e-12, atol=1e-14, events=_close_approach)
    return sol.status != 0

def random_states(setA_csvs, n=100, seed=2026, clean=False):
    """The n random states of set B (clean=False) or B' (clean=True), with the number of draws and of bound draws
    (E < 0) that were needed. Returns (rows, draws, bound), rows = [(label, state)]."""
    Z = np.array([ast.literal_eval(r["z0"]) for p in setA_csvs for r in csv.DictReader(open(p))])
    R = np.percentile(np.linalg.norm(Z[:, :6].reshape(-1, 3, 2), axis=2), 95)
    V = np.percentile(np.linalg.norm(Z[:, 6:].reshape(-1, 3, 2), axis=2), 95)
    print(f"scale from {len(Z)} set-A states: R = {R:.4f}, V = {V:.4f}")
    rng = np.random.default_rng(seed); rows = []; tried = bound = 0
    def disc(radius):  # uniform in a disc
        rad = radius * np.sqrt(rng.random(3)); ang = 2 * np.pi * rng.random(3)
        return np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    while len(rows) < n:
        tried += 1
        z = com_centre(np.concatenate([disc(R).ravel(), disc(V).ravel()]))
        E, _ = energy_L(z)
        if E >= 0: continue
        bound += 1
        if clean and has_near_collision(z): continue
        rows.append((f"{'randclean' if clean else 'rand'}:{len(rows)+1}", z))
    return rows, tried, bound

def cmd_states_random(setA_csvs, out_csv, n=100, seed=2026, clean=False):
    rows, tried, bound = random_states(setA_csvs, n, seed, clean)
    print(f"{tried} draws, {bound} of them bound (E < 0), for {n} states")
    write_states(out_csv, rows)

def training_orbit(name):
    """Training-orbit initial conditions exactly as in the ensemble notebooks, in the centre-of-mass frame."""
    if name == "lagrange":
        scale = 4 ** (1 / 3); omega = 0.3; s3 = np.sqrt(3)
        pos = np.array([-1.0, 0.0, 1.0, 0.0, 0.0, s3]) / scale ** 2
        vel = np.array([-s3 / 3 * omega, omega, -s3 / 3 * omega, -omega, 2 * s3 / 3 * omega, 0.0]) * scale
    elif name == "bhh":
        scale = 1.9576839728 ** (1 / 3)
        pos = np.array([-0.31419301197156835, 0.30918357255893836, 0.33118703503677344, -0.09366713457929235,
                        -0.007168594040408609, -0.23448180046984127]) / scale ** 2
        vel = np.array([-1.0203664147475486, -0.9969397938264225, 0.8780975534973038, -0.5438253358694487,
                        0.1422688612502696, 1.5407651296962668]) * scale
    elif name == "fig8":
        # figure-eight orbit (standard initial conditions), scaled as in the figure-eight-data notebook: period 6.3259 -> 1
        scale = 6.3259 ** (1 / 3)
        pos = np.array([-0.97000436, 0.24308753, 0.97000436, -0.24308753, 0.0, 0.0]) / scale ** 2
        vel = np.array([0.4662036850, 0.4323657300, 0.4662036850, 0.4323657300, -0.93240737, -0.86473146]) * scale
    else:
        raise SystemExit("orbit must be lagrange, bhh or fig8")
    return com_centre(np.concatenate([pos, vel]))

def cmd_states_perturbed(name, level, out_csv, n=100, seed=2026):
    z = training_orbit(name); level = float(level)
    rng = np.random.default_rng(seed + int(round(1000 * level))); rows = []
    for i in range(n):
        d = com_centre(rng.standard_normal(12))          # zero centre of mass, zero total momentum
        d *= level * np.linalg.norm(z) / np.linalg.norm(d)  # |delta| / |z| = level exactly
        rows.append((f"{name}-{int(round(100*level))}%:{i+1}", z + d))
    write_states(out_csv, rows)

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: raise SystemExit(__doc__)
    if a[0] == "run": cmd_run(a[1], a[2], a[3], int(a[4]), a[5] if len(a) > 5 else None)
    elif a[0] == "states-from-statistics": cmd_states_from_statistics(a[1], a[2], a[3])
    elif a[0] in ("states-random", "states-random-clean"):
        k = a.index("--"); cmd_states_random(a[1:k], a[k + 1], clean=(a[0] == "states-random-clean"))
    elif a[0] == "states-perturbed": cmd_states_perturbed(a[1], a[2], a[3])
    else: raise SystemExit(__doc__)
