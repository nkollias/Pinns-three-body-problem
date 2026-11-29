"""Compiled DOP853 for the planar equal-mass three-body problem (numba).

The method of scipy.integrate.solve_ivp(method="DOP853") written as a compiled loop: same Butcher tableau
(scipy.integrate._ivp.dop853_coefficients), same error norm and step-size controller (SAFETY 0.9,
MIN_FACTOR 0.2, MAX_FACTOR 10, exponent -1/8), same tolerances.
Two things differ from scipy:
  1. the first step. scipy chooses it with the RMS norm, this file with the Euclidean norm (_norm below), so the
     first step here is up to 14% smaller (factor 12^(-1/16)); from the second step on the same controller runs.
     The two integrators therefore do not take identical steps. Both satisfy the same tolerances; with scipy
     started from the same first step they take the same number of steps and differ by rounding only, amplified
     along unstable trajectories (check_integrator.py);
  2. the summation order inside dot products, i.e. rounding.

flow_fast(z0, T, rtol, atol, d_min) -> (z_T, status, n_steps)
  status 0: reached T;  1: two bodies closer than d_min at an accepted step (near-collision; the separation is
  tested at the accepted steps only, not between them);  2: step size underflow.
State order (solver order): [x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3].
"""
import numpy as np
from numba import njit
from scipy.integrate._ivp import rk as _rk

_A = np.ascontiguousarray(_rk.DOP853.A, dtype=np.float64)
_B = np.ascontiguousarray(_rk.DOP853.B, dtype=np.float64)
_C = np.ascontiguousarray(_rk.DOP853.C, dtype=np.float64)
_E3 = np.ascontiguousarray(_rk.DOP853.E3, dtype=np.float64)
_E5 = np.ascontiguousarray(_rk.DOP853.E5, dtype=np.float64)
_NS = _rk.DOP853.n_stages           # 12
_ORDER_ERR = _rk.DOP853.error_estimator_order   # 7
SAFETY, MIN_FACTOR, MAX_FACTOR = _rk.SAFETY, _rk.MIN_FACTOR, _rk.MAX_FACTOR


@njit(cache=True, fastmath=False)
def rhs(y, out):
    # positions r_i = (y[2i], y[2i+1]), velocities v_i = (y[6+2i], y[7+2i])
    for i in range(6):
        out[i] = y[6 + i]
    ax1 = 0.0; ay1 = 0.0; ax2 = 0.0; ay2 = 0.0; ax3 = 0.0; ay3 = 0.0
    # pair (1,2)
    dx = y[2] - y[0]; dy = y[3] - y[1]; r3 = (dx * dx + dy * dy) ** -1.5
    fx = dx * r3; fy = dy * r3
    ax1 += fx; ay1 += fy; ax2 -= fx; ay2 -= fy
    # pair (1,3)
    dx = y[4] - y[0]; dy = y[5] - y[1]; r3 = (dx * dx + dy * dy) ** -1.5
    fx = dx * r3; fy = dy * r3
    ax1 += fx; ay1 += fy; ax3 -= fx; ay3 -= fy
    # pair (2,3)
    dx = y[4] - y[2]; dy = y[5] - y[3]; r3 = (dx * dx + dy * dy) ** -1.5
    fx = dx * r3; fy = dy * r3
    ax2 += fx; ay2 += fy; ax3 -= fx; ay3 -= fy
    out[6] = ax1; out[7] = ay1; out[8] = ax2; out[9] = ay2; out[10] = ax3; out[11] = ay3


@njit(cache=True, fastmath=False)
def _min_pair(y):
    d = 1e300
    for i in range(3):
        for j in range(i + 1, 3):
            dx = y[2 * i] - y[2 * j]; dy = y[2 * i + 1] - y[2 * j + 1]
            r = (dx * dx + dy * dy) ** 0.5
            if r < d:
                d = r
    return d


@njit(cache=True, fastmath=False)
def _norm(v):
    s = 0.0
    for i in range(v.shape[0]):
        s += v[i] * v[i]
    return s ** 0.5


@njit(cache=True, fastmath=False)
def flow_fast(z0, T, rtol, atol, d_min, A, B, C, E3, E5):
    n = 12
    ns = 12
    y = z0.copy()
    f = np.empty(n); rhs(y, f)
    t = 0.0
    t_bound = T
    # ---- select_initial_step (scipy.integrate._ivp.common) ----
    scale = np.empty(n)
    for i in range(n):
        scale[i] = atol + abs(y[i]) * rtol
    tmp = np.empty(n)
    for i in range(n):
        tmp[i] = y[i] / scale[i]
    d0 = _norm(tmp)
    for i in range(n):
        tmp[i] = f[i] / scale[i]
    d1 = _norm(tmp)
    if d0 < 1e-5 or d1 < 1e-5:
        h0 = 1e-6
    else:
        h0 = 0.01 * d0 / d1
    h0 = min(h0, abs(t_bound - t))
    y1 = np.empty(n); f1 = np.empty(n)
    for i in range(n):
        y1[i] = y[i] + h0 * f[i]
    rhs(y1, f1)
    for i in range(n):
        tmp[i] = (f1[i] - f[i]) / scale[i]
    d2 = _norm(tmp) / h0
    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** (1.0 / (7 + 1))
    h_abs = min(100 * h0, h1, abs(t_bound - t))
    # ---- stepping (scipy RungeKutta._step_impl + rk_step + DOP853 error norm) ----
    K = np.empty((ns + 1, n))
    y_new = np.empty(n); f_new = np.empty(n); ystage = np.empty(n)
    err5 = np.empty(n); err3 = np.empty(n)
    error_exponent = -1.0 / (7 + 1)
    nsteps = 0
    while t < t_bound:
        min_step = 10 * abs(np.nextafter(t, np.inf) - t)
        if h_abs < min_step:
            h_abs = min_step
        step_accepted = False
        step_rejected = False
        while not step_accepted:
            if h_abs < min_step:
                return y, 2, nsteps
            h = h_abs
            t_new = t + h
            if t_new > t_bound:
                t_new = t_bound
            h = t_new - t
            h_abs = abs(h)
            # rk_step
            for i in range(n):
                K[0, i] = f[i]
            for s in range(1, ns):
                for i in range(n):
                    acc = 0.0
                    for j in range(s):
                        acc += K[j, i] * A[s, j]
                    ystage[i] = y[i] + acc * h
                rhs(ystage, K[s])
            for i in range(n):
                acc = 0.0
                for j in range(ns):
                    acc += K[j, i] * B[j]
                y_new[i] = y[i] + h * acc
            rhs(y_new, f_new)
            for i in range(n):
                K[ns, i] = f_new[i]
            # error norm
            for i in range(n):
                scale[i] = atol + max(abs(y[i]), abs(y_new[i])) * rtol
            e5 = 0.0; e3 = 0.0
            for i in range(n):
                a5 = 0.0; a3 = 0.0
                for j in range(ns + 1):
                    a5 += K[j, i] * E5[j]
                    a3 += K[j, i] * E3[j]
                a5 /= scale[i]; a3 /= scale[i]
                e5 += a5 * a5; e3 += a3 * a3
            if e5 == 0.0 and e3 == 0.0:
                error_norm = 0.0
            else:
                denom = e5 + 0.01 * e3
                error_norm = abs(h) * e5 / (denom * n) ** 0.5
            if error_norm < 1:
                if error_norm == 0:
                    factor = MAX_FACTOR
                else:
                    factor = min(MAX_FACTOR, SAFETY * error_norm ** error_exponent)
                if step_rejected:
                    factor = min(1.0, factor)
                h_abs *= factor
                step_accepted = True
            else:
                h_abs *= max(MIN_FACTOR, SAFETY * error_norm ** error_exponent)
                step_rejected = True
        t = t_new
        nsteps += 1
        for i in range(n):
            y[i] = y_new[i]; f[i] = f_new[i]
        if d_min > 0.0 and _min_pair(y) < d_min:
            return y, 1, nsteps
    return y, 0, nsteps


def flow(z0, T, rtol=1e-10, atol=1e-12, d_min=0.0):
    """z(T) from z0 (solver order); status as in flow_fast.
    T < 0: backward integration, done through the time-reversal symmetry of the equations (velocities reversed,
    forward integration over |T|, velocities reversed again). The protocol itself never asks for T < 0.3."""
    z0 = np.asarray(z0, dtype=np.float64); T = float(T)
    if T >= 0: return flow_fast(z0, T, rtol, atol, d_min, _A, _B, _C, _E3, _E5)
    zr = z0.copy(); zr[6:] *= -1.0
    y, status, nsteps = flow_fast(zr, -T, rtol, atol, d_min, _A, _B, _C, _E3, _E5)
    y = y.copy(); y[6:] *= -1.0
    return y, status, nsteps
