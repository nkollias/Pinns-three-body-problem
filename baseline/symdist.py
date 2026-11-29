"""Distance from a state to a periodic orbit (not to one particular initial condition of it).

A periodic orbit (z*, T) of three equal masses stays a periodic orbit under the symmetries of the problem:
    translation    all positions shifted by the same vector (the solver does not keep the centre of mass at the origin)
    time shift     z*(tau),                       tau in [0, T)
    rotation       all positions and velocities rotated by an angle phi
    scaling        positions x lam, velocities x lam**-0.5      (period x lam**1.5)
    reflection     y -> -y for all positions and velocities
    time reversal  all velocities reversed (the orbit run backwards)
    relabelling    any permutation of the three (equal) bodies
A shooting solver may return any of these copies. nearest_point() returns the point of this set that is nearest to a
given state z0, among the copies that satisfy the conditions of the protocol:
    period in [T_LO, T_HI]   and   no approach closer than D_MIN      (limits on the scale factor lam).
The closest approach of the orbit is its continuous minimum (closest_approach(): dense output, refined), not a sampled
value, so that no admitted copy comes closer than D_MIN.
The solution returned by the solver is always one of the admissible points, so the distance returned here never
exceeds the distance to the returned initial condition. The state z0 is in the centre-of-mass frame, so the nearest
translate of the orbit is the one centred at the origin (exact). Time shift, rotation and scaling are minimised
numerically (a grid over phase and scale with the optimal rotation in closed form, then a local least-squares
polish); the 24 discrete combinations (6 relabellings x reflection x time reversal) are all tried.
For the Euler and Lagrange families the corresponding minimum (which there also includes the eccentricity) is the
orthogonal projection computed by homographic.py.
State order: [x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3].     Self-test:  python3 symdist.py
"""
import os, sys, itertools
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.integrate import solve_ivp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_flow
T_LO, T_HI, D_MIN = 0.3, 5.0, 0.01          # the limits of the protocol (baseline_protocol.py)

def transform(y, lam, phi):
    c = np.exp(1j * phi); r = (y[0:6:2] + 1j * y[1:6:2]) * c * lam; v = (y[6:12:2] + 1j * y[7:12:2]) * c * lam ** -0.5
    out = np.empty(12); out[0:6:2] = r.real; out[1:6:2] = r.imag; out[6:12:2] = v.real; out[7:12:2] = v.imag
    return out

def centre(z):
    """the copy of the state with its centre of mass at rest at the origin (equal masses)"""
    z = np.array(z, float); r = z[:6].reshape(3, 2); v = z[6:].reshape(3, 2)
    return np.concatenate([(r - r.mean(0)).ravel(), (v - v.mean(0)).ravel()])

def sample_orbit(z_orb, T, n):
    """n states along one period, and the smallest distance between two bodies among them"""
    Y = np.empty((n, 12)); y = np.asarray(z_orb, float).copy()
    for k in range(n):
        Y[k] = y; y, _, _ = fast_flow.flow(y, T / n, 1e-11, 1e-13)
    R = Y[:, 0:6:2] + 1j * Y[:, 1:6:2]
    dmin = min(np.abs(R[:, i] - R[:, j]).min() for i, j in ((0, 1), (0, 2), (1, 2)))
    return Y, float(dmin)

def _rhs(t, y):
    r = y[:6].reshape(3, 2); a = np.zeros((3, 2))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = r[j] - r[i]; f = d / (d[0] * d[0] + d[1] * d[1]) ** 1.5; a[i] += f; a[j] -= f
    return np.concatenate([y[6:], a.ravel()])

def closest_approach(z_orb, T, n=20001):
    """Smallest distance between two bodies along one period of the orbit (z_orb, T): the continuous minimum. DOP853 at
    1e-10/1e-12 with dense output, evaluated at the integrator's own steps and at n equidistant times; for each pair
    of bodies the smallest value is then refined by a bounded one-dimensional minimisation on the dense output."""
    sol = solve_ivp(_rhs, [0.0, float(T)], np.asarray(z_orb, float), method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True)
    t = np.unique(np.r_[np.linspace(0.0, float(T), n), sol.t]); Y = sol.sol(t); best = np.inf
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = np.hypot(Y[2 * i] - Y[2 * j], Y[2 * i + 1] - Y[2 * j + 1]); k = int(d.argmin())
        def f(u, i=i, j=j):
            y = sol.sol(u); return float(np.hypot(y[2 * i] - y[2 * j], y[2 * i + 1] - y[2 * j + 1]))
        r = minimize_scalar(f, bounds=(t[max(k - 1, 0)], t[min(k + 1, len(t) - 1)]), method="bounded", options=dict(xatol=1e-13 * max(float(T), 1.0)))
        best = min(best, float(d[k]), float(r.fun))
    return best

GROUP = [(p, refl, trev) for p in itertools.permutations(range(3)) for refl in (0, 1) for trev in (0, 1)]          # the 24 discrete symmetries; GROUP[0] = identity

def apply(z, g):
    """image of the state z under the discrete symmetry g = (permutation, reflection, time reversal)"""
    p, refl, trev = g; z = np.asarray(z, float); r = z[:6].reshape(3, 2)[list(p)].copy(); v = z[6:].reshape(3, 2)[list(p)].copy()
    if refl: r[:, 1] *= -1; v[:, 1] *= -1
    if trev: v *= -1
    return np.concatenate([r.ravel(), v.ravel()])

def apply_inverse(z, g):
    p, refl, trev = g; z = np.asarray(z, float); r = z[:6].reshape(3, 2).copy(); v = z[6:].reshape(3, 2).copy()
    if trev: v *= -1
    if refl: r[:, 1] *= -1; v[:, 1] *= -1
    ri = np.empty_like(r); vi = np.empty_like(v); ri[list(p)] = r; vi[list(p)] = v
    return np.concatenate([ri.ravel(), vi.ravel()])

def tag(g):
    p, refl, trev = g; return "".join(str(i + 1) for i in p) + ("+reflection" if refl else "") + ("+time reversal" if trev else "")

def nearest_point(z_orb, T, z0, n=720, n_lam=97, n_polish=3, discrete=True, Y=None, dmin=None):
    """Nearest admissible point, to the state z0, of the symmetry set of the periodic orbit (z_orb, T).
    Returns dict(dist = distance / |z0|, z = the point (a state of a periodic orbit with period T), T, lam, image)."""
    z0 = np.asarray(z0, float); n0 = np.linalg.norm(z0); z_orb = centre(z_orb)          # translation: the centred copy is the nearest one
    if Y is None: Y, _ = sample_orbit(z_orb, T, n)
    if dmin is None: dmin = closest_approach(z_orb, T)          # continuous minimum (the sampled one can be 20% too large)
    n = len(Y)
    lam_lo = max((T_LO / T) ** (2 / 3) * (1 + 1e-9), D_MIN / dmin * (1 + 1e-6)); lam_hi = (T_HI / T) ** (2 / 3) * (1 - 1e-9)
    lam_lo, lam_hi = min(lam_lo, 1.0), max(lam_hi, 1.0)          # the returned solution itself (lam = 1) is admissible
    R = Y[:, 0:6:2] + 1j * Y[:, 1:6:2]; V = Y[:, 6:12:2] + 1j * Y[:, 7:12:2]; R2 = (np.abs(R) ** 2).sum(1); V2 = (np.abs(V) ** 2).sum(1)
    lam = np.unique(np.r_[np.exp(np.linspace(np.log(lam_lo), np.log(lam_hi), n_lam)), 1.0]); base = lam[None, :] ** 2 * R2[:, None] + V2[:, None] / lam[None, :] + n0 ** 2
    cands = []
    for g in (GROUP if discrete else GROUP[:1]):
        zi = apply(z0, g); r0 = zi[0:6:2] + 1j * zi[1:6:2]; v0 = zi[6:12:2] + 1j * zi[7:12:2]
        a = (R * np.conj(r0)).sum(1); b = (V * np.conj(v0)).sum(1)
        f = base - 2 * np.abs(lam[None, :] * a[:, None] + lam[None, :] ** -0.5 * b[:, None])
        k, j = np.unravel_index(np.argmin(f), f.shape); cands.append((f[k, j], g, zi, k, j, -np.angle(lam[j] * a[k] + lam[j] ** -0.5 * b[k])))
    cands.sort(key=lambda c: c[0]); best = None; lo, hi = np.log(lam_lo), np.log(lam_hi)
    for _, g, zi, k, j, phi0 in cands[:n_polish]:
        def state(q, k=k):
            tau, loglam, phi = q; yk = Y[k] if tau == 0 else fast_flow.flow(Y[k], tau, 1e-11, 1e-13)[0]          # tau may be negative
            return transform(yk, np.exp(loglam), phi)
        q = np.array([0.0, np.log(lam[j]), phi0]); d = np.linalg.norm(state(q) - zi) / n0
        try:
            s = least_squares(lambda q_: state(q_) - zi, [0.0, min(max(q[1], lo + 1e-12), hi - 1e-12), phi0], xtol=1e-12, ftol=1e-12, gtol=1e-12, diff_step=1e-6, max_nfev=200,
                              bounds=([-T / 2, lo, -np.inf], [T / 2, hi, np.inf]))
            if np.sqrt(2 * s.cost) / n0 < d: q, d = s.x, np.sqrt(2 * s.cost) / n0
        except Exception:
            pass
        if best is None or d < best[0]: best = (d, g, state(q), float(np.exp(q[1])))
    d, g, y, lm = best; d_ret = np.linalg.norm(z_orb - z0) / n0
    if d_ret <= d: return dict(dist=float(d_ret), z=z_orb.copy(), T=float(T), lam=1.0, image=tag(GROUP[0]))          # never worse than the point returned by the solver
    z = apply_inverse(y, g)
    return dict(dist=float(np.linalg.norm(z - z0) / n0), z=z, T=float(T * lm ** 1.5), lam=lm, image=tag(g))

if __name__ == "__main__":     # self-test: a shifted, rotated, scaled, relabelled / reflected / time-reversed copy of an orbit is at distance 0
    import baseline_protocol as bp
    z = centre(bp.training_orbit("bhh")); rng = np.random.default_rng(0); worst = 0
    for i in range(8):
        tau, lam, phi = rng.uniform(0, 1), rng.uniform(0.6, 1.6), rng.uniform(-3, 3); g = GROUP[int(rng.integers(24))] if i >= 3 else GROUP[0]
        z0 = apply(transform(fast_flow.flow(z, tau, 1e-11, 1e-13)[0], lam, phi), g); shift = np.r_[np.tile(rng.normal(size=2) * 0.3, 3), np.zeros(6)]
        r = nearest_point(z + shift, 1.0, z0)          # the orbit is handed over with a displaced centre of mass
        clos = np.linalg.norm(fast_flow.flow(r["z"], r["T"], 1e-11, 1e-13)[0] - r["z"]); worst = max(worst, r["dist"], abs(r["lam"] - lam))
        print(f"tau={tau:.3f} lam={lam:.3f} phi={phi:+.3f} image {tag(g):28s} -> distance {r['dist']:.1e}, lam {r['lam']:.6f}, period {r['T']:.6f} (expected {lam ** 1.5:.6f}), closure of the returned point {clos:.1e}")
    for g in GROUP: assert np.allclose(apply_inverse(apply(z, g), g), z)
    Yd, ds = sample_orbit(z, 1.0, 720); dc = closest_approach(z, 1.0); dd = min(np.abs((Yf[0:6:2] + 1j * Yf[1:6:2])[[0, 0, 1]] - (Yf[0:6:2] + 1j * Yf[1:6:2])[[1, 2, 2]]).min() for Yf in sample_orbit(z, 1.0, 20000)[0])
    assert dc <= ds + 1e-12 and abs(dc - dd) < 1e-6 * dd, (dc, ds, dd)
    print(f"closest approach of the BHH training orbit: continuous minimum {dc:.8f} (720 samples {ds:.8f}, 20000 samples {dd:.8f})")
    z0 = z + 0.02 * np.linalg.norm(z) * rng.normal(size=12) / np.sqrt(12); r = nearest_point(z, 1.0, z0)
    print(f"perturbed state: distance to the returned initial condition {np.linalg.norm(z - z0) / np.linalg.norm(z0):.4f}, to the orbit {r['dist']:.4f} (must not be larger)")
    print("largest deviation:", worst)
