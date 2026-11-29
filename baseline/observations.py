"""Reproduce the training observations exactly as in the ensemble notebooks."""
import numpy as np
from scipy.integrate import solve_ivp
eps = 1e-9
def rhs_nb(t, y):
    x1,y1,vx1,vy1,x2,y2,vx2,vy2,x3,y3,vx3,vy3 = y
    r12 = np.sqrt((x1-x2)**2 + (y1-y2)**2 + eps); r13 = np.sqrt((x1-x3)**2 + (y1-y3)**2 + eps); r23 = np.sqrt((x2-x3)**2 + (y2-y3)**2 + eps)
    ax1 = (x2-x1)/r12**3 + (x3-x1)/r13**3; ay1 = (y2-y1)/r12**3 + (y3-y1)/r13**3
    ax2 = (x1-x2)/r12**3 + (x3-x2)/r23**3; ay2 = (y1-y2)/r12**3 + (y3-y2)/r23**3
    ax3 = (x1-x3)/r13**3 + (x2-x3)/r23**3; ay3 = (y1-y3)/r13**3 + (y2-y3)/r23**3
    return [vx1,vy1,ax1,ay1,vx2,vy2,ax2,ay2,vx3,vy3,ax3,ay3]
def training_y0(name):
    if name == "lagrange":
        scale = 4**(1/3); endTime = 4/scale**3; omega = 0.3
        p = np.array([-1.0,0.0, 1.0,0.0, 0.0,np.sqrt(3)])/scale**2
        v = np.array([(-np.sqrt(3)/3)*omega, omega, (-np.sqrt(3)/3)*omega, -omega, (2*np.sqrt(3)/3)*omega, 0.0])*scale
    else:
        scale = 1.9576839728**(1/3); endTime = 1.9576839728/scale**3
        p = np.array([-0.31419301197156835, 0.30918357255893836, 0.33118703503677344, -0.09366713457929235, -0.007168594040408609, -0.23448180046984127])/scale**2
        v = np.array([-1.0203664147475486, -0.9969397938264225, 0.8780975534973038, -0.5438253358694487, 0.1422688612502696, 1.5407651296962668])*scale
    y0 = [p[0],p[1],v[0],v[1], p[2],p[3],v[2],v[3], p[4],p[5],v[4],v[5]]
    return np.array(y0), endTime
def observations(name, noise_seed=137, num_obs=30, noise_level=0.2):
    y0, endTime = training_y0(name)
    t_eval = np.linspace(0, endTime, 5000)
    sol = solve_ivp(rhs_nb, (0, endTime), y0, t_eval=t_eval, rtol=1e-10, atol=1e-12)
    rng = np.random.default_rng(noise_seed)
    idx = np.sort(rng.choice(len(t_eval), num_obs, replace=False))
    t_obs = t_eval[idx]
    y_true = np.vstack([sol.y[0][idx], sol.y[1][idx], sol.y[4][idx], sol.y[5][idx], sol.y[8][idx], sol.y[9][idx]]).T
    noise = noise_level*np.std(y_true, axis=0)*rng.standard_normal(y_true.shape)
    return t_obs, y_true, y_true + noise, noise, y0, endTime
if __name__ == "__main__":
    for name in ["lagrange", "bhh"]:
        t, yt, yo, nz, y0, T = observations(name)
        sig = np.std(yt, axis=0)
        print(name, "endTime", T, "t_obs range", t.min(), t.max())
        print("  std of clean obs per coordinate:", sig.round(4), " rms of stds:", np.sqrt(np.mean(sig**2)).round(4))
        print("  realised noise RMS:", np.sqrt(np.mean(nz**2)).round(5), " expected 0.2*rms(std):", (0.2*np.sqrt(np.mean(sig**2))).round(5))
        const = np.sqrt(np.mean((yo - yo.mean(0))**2)); print("  RMSE of constant predictor (per-coordinate mean of noisy obs):", const.round(4), "ratio to noise", (const/np.sqrt(np.mean(nz**2))).round(2))
        print("  RMSE of the true orbit vs noisy obs:", np.sqrt(np.mean((yo-yt)**2)).round(5))
