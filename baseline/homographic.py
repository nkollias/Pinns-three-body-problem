"""Nearest Euler and Lagrange orbit to a state, in closed form (no integration, no solver).

For three equal masses (G = m = 1) the Euler (collinear) and Lagrange (equilateral) periodic orbits are
homographic: every body moves on a Kepler ellipse about the centre of mass, with gravitational parameter
    mu_E = 5/4      Euler: the two outer bodies; the middle body rests at the centre of mass
    mu_L = 3**-0.5  Lagrange: the three bodies, 120 degrees apart
Therefore, in the centre-of-mass frame,
    the Euler orbits with middle body m are exactly the states with
          r_m = v_m = 0,   r_j = -r_i,   v_j = -v_i          and   |v_i|^2 / 2 - mu_E / |r_i| < 0,
    the Lagrange orbits with a given cyclic order of the bodies are exactly the states with
          r_b = Rot(order * 120 deg * b) r,   v_b = Rot(order * 120 deg * b) v   (b = 0, 1, 2)
                                                             and   |v|^2 / 2 - mu_L / |r| < 0
(r, v: position and velocity of one body; both senses of rotation are included; zero angular momentum excluded).
Each of these five sets is a four-dimensional LINEAR subspace of the state space, cut by the condition of negative
Kepler energy. The point of a linear subspace nearest to a state z0 is its orthogonal projection, so the nearest
member of each family is obtained without any search:
    Euler      r = (r_i - r_j) / 2, v = (v_i - v_j) / 2;  distance^2 = (3/2) (|r_m|^2 + |v_m|^2)
               the middle body m is the one that minimises this distance
    Lagrange   r, v = mean over the bodies of the positions / velocities rotated back by order * 120 deg * b;
               the cyclic order is the one with the smaller distance
If the projection has non-negative Kepler energy (or zero angular momentum) it is not a periodic orbit and the
family offers no candidate for that state (column bound_* = 0).
nearest(z0) returns, for each family, the distance / |z0|, the state, and the period, eccentricity and semi-major
axis of the Kepler motion. The result does not depend on the stability of the orbit.

State order: internal order [x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3], centre-of-mass frame.
Usage:  python3 homographic.py [prefix ...]   sets in states/ whose name starts with a prefix (default all)
                                              ->  results/homographic_<set>.csv
        python3 homographic.py selftest
"""
import os, sys, csv, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MU_E, MU_L = 1.25, 3 ** -0.5
FIELDS = ["label", "d_euler", "bound_euler", "T_euler", "e_euler", "a_euler", "euler_choice", "z_euler",
          "d_lagrange", "bound_lagrange", "T_lagrange", "e_lagrange", "a_lagrange", "lagrange_choice", "z_lagrange"]

def rot(v, a):
    c, s = np.cos(a), np.sin(a); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

def kepler(r, v, mu):
    """(bound, T, e, a) of the Kepler motion with parameter mu through position r, velocity v"""
    E = v @ v / 2 - mu / np.linalg.norm(r); L = r[0] * v[1] - r[1] * v[0]
    if not (E < 0 and L != 0): return False, np.nan, np.nan, np.nan
    a = -mu / (2 * E); e = np.sqrt(max(0.0, 1 + 2 * E * L * L / mu ** 2))
    return True, 2 * np.pi * np.sqrt(a ** 3 / mu), e, a

def euler_state(r, v, mid):
    """state of the Euler configuration: body `mid` at rest at the centre, the other two at (r, v) and (-r, -v)"""
    R = np.zeros((3, 2)); V = np.zeros((3, 2)); i, j = [b for b in range(3) if b != mid]
    R[i], V[i], R[j], V[j] = r, v, -np.asarray(r), -np.asarray(v)
    return np.concatenate([R.ravel(), V.ravel()])

def lagrange_state(r, v, order):
    """state of the Lagrange configuration: body b at Rot(order * 120 deg * b) (r, v); order = +1 / -1"""
    R = np.array([rot(r, order * 2 * np.pi * b / 3) for b in range(3)]); V = np.array([rot(v, order * 2 * np.pi * b / 3) for b in range(3)])
    return np.concatenate([R.ravel(), V.ravel()])

def nearest(z0):
    """nearest Euler and Lagrange family members of the state z0 (orthogonal projections, see the module docstring)"""
    z0 = np.asarray(z0, float); R = z0[:6].reshape(3, 2); V = z0[6:].reshape(3, 2); n0 = np.linalg.norm(z0); out = {}
    cand = []
    for mid in range(3):
        i, j = [b for b in range(3) if b != mid]; r = (R[i] - R[j]) / 2; v = (V[i] - V[j]) / 2; z = euler_state(r, v, mid)
        cand.append((np.linalg.norm(z - z0) / n0, z, r, v, f"middle body {mid + 1}"))
    d, z, r, v, tag = min(cand, key=lambda c: c[0]); out["Euler"] = _pack(d, z, r, v, MU_E, tag)
    cand = []
    for order in (1, -1):
        r = np.mean([rot(R[b], -order * 2 * np.pi * b / 3) for b in range(3)], axis=0); v = np.mean([rot(V[b], -order * 2 * np.pi * b / 3) for b in range(3)], axis=0)
        z = lagrange_state(r, v, order); cand.append((np.linalg.norm(z - z0) / n0, z, r, v, f"order {order:+d}"))
    d, z, r, v, tag = min(cand, key=lambda c: c[0]); out["Lagrange"] = _pack(d, z, r, v, MU_L, tag)
    return out

def _pack(d, z, r, v, mu, tag):
    bound, T, e, a = kepler(r, v, mu)
    return dict(dist=float(d), z=[float(x) for x in z], bound=bool(bound), T=float(T), e=float(e), a=float(a), choice=tag)

def run_all(only=None):
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(HERE, "states", "*.csv"))):
        name = os.path.basename(f)[:-4]; out = os.path.join(HERE, "results", f"homographic_{name}.csv")
        if only and not any(name.startswith(o) for o in only): continue
        rows = []
        for r in csv.DictReader(open(f)):
            n = nearest(json.loads(r["z0"])); E, L = n["Euler"], n["Lagrange"]
            rows.append([r["label"], E["dist"], int(E["bound"]), E["T"], E["e"], E["a"], E["choice"], json.dumps(E["z"]),
                         L["dist"], int(L["bound"]), L["T"], L["e"], L["a"], L["choice"], json.dumps(L["z"])])
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(FIELDS); w.writerows(rows)
        print(f"{name}: {len(rows)} states -> {out}", flush=True)

def selftest():
    """(1) the family states are periodic orbits of the equations of motion with the stated period and the exact T*;
       (2) nearest() of a family state is that state; (3) no member of the family is nearer than the projection
           (random search over the family, as a check of the projection argument)."""
    sys.path.insert(0, HERE); import baseline_protocol as bp
    rng = np.random.default_rng(1); worst = 0
    for fam, make, mu, Ts in (("Euler", lambda r, v: euler_state(r, v, 1), MU_E, 5 * np.pi / 2), ("Lagrange", lambda r, v: lagrange_state(r, v, -1), MU_L, 6 * np.pi / 2 ** 1.5)):
        n_ok = 0
        while n_ok < 5:
            r = rng.normal(size=2) * 0.4; v = rng.normal(size=2) * 1.2; bound, T, e, a = kepler(r, v, mu)
            if not bound or e > 0.7 or T > 4: continue
            n_ok += 1; z = make(r, v); E, _ = bp.energy_L(z); clos = np.linalg.norm(bp.SHOOT_REF(np.r_[z, T])); n = nearest(z)[fam]
            worst = max(worst, clos, abs(T * abs(E) ** 1.5 - Ts), n["dist"])
            print(f"{fam}: e={e:.3f} T={T:.4f} closure={clos:.1e} T*-exact={T * abs(E) ** 1.5 - Ts:+.1e} nearest() distance {n['dist']:.1e}")
    print("largest deviation:", worst)
    z0 = np.array(json.loads(next(csv.DictReader(open(os.path.join(HERE, "states", "A_GN.csv"))))["z0"])); n = nearest(z0); n0 = np.linalg.norm(z0); better = 0
    for fam, mu in (("Euler", MU_E), ("Lagrange", MU_L)):
        zb = np.array(n[fam]["z"]); R = zb[:6].reshape(3, 2); V = zb[6:].reshape(3, 2); i = 0 if fam == "Lagrange" else [b for b in range(3) if np.abs(R[b]).sum() > 0][0]
        for _ in range(20000):
            r = R[i] + rng.normal(size=2) * 0.05; v = V[i] + rng.normal(size=2) * 0.05
            for alt in ([euler_state(r, v, m) for m in range(3)] if fam == "Euler" else [lagrange_state(r, v, o) for o in (1, -1)]):
                better += np.linalg.norm(alt - z0) / n0 < n[fam]["dist"] - 1e-13
    print("random members of the two families nearer to the first GN state than the projection:", better, "(must be 0)")

if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else run_all(sys.argv[1:] or None)
