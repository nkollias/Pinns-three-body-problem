"""Our own re-creation of the set-up lines of the ensemble notebooks (seeds, data object, network), with the library
versions printed in those notebooks (DeepXDE 1.15.0, TensorFlow 2.21.0). No training. It answers two questions:
  (1) at which points is the ODE residual evaluated (data.train_x_all), and are they the same for every network seed;
  (2) are the two 64x64 kernels of the network equal at initialization.
The notebooks print the sum and the norm of all initial kernel weights for one seed each; reproducing those numbers shows
that the network built here is the network of the notebooks."""
import os, sys
os.environ["DDE_BACKEND"] = "tensorflow"; os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf, deepxde as dde, keras
print("versions: deepxde", dde.__version__, "| tensorflow", tf.__version__, "| keras", keras.__version__, "| numpy", np.__version__)
dde.config.set_default_float("float64")
G = 1.0; m = [1.0, 1.0, 1.0]; eps = 1e-9
def ode(t, y):
    x1, y1, x2, y2, x3, y3 = [y[:, i:i + 1] for i in range(6)]
    r12 = tf.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + eps); r13 = tf.sqrt((x1 - x3) ** 2 + (y1 - y3) ** 2 + eps); r23 = tf.sqrt((x2 - x3) ** 2 + (y2 - y3) ** 2 + eps)
    acc = [G * (m[1] * (x2 - x1) / r12 ** 3 + m[2] * (x3 - x1) / r13 ** 3), G * (m[1] * (y2 - y1) / r12 ** 3 + m[2] * (y3 - y1) / r13 ** 3),
           G * (m[0] * (x1 - x2) / r12 ** 3 + m[2] * (x3 - x2) / r23 ** 3), G * (m[0] * (y1 - y2) / r12 ** 3 + m[2] * (y3 - y2) / r23 ** 3),
           G * (m[0] * (x1 - x3) / r13 ** 3 + m[1] * (x2 - x3) / r23 ** 3), G * (m[0] * (y1 - y3) / r13 ** 3 + m[1] * (y2 - y3) / r23 ** 3)]
    return [dde.grad.hessian(y, t, component=i, i=0, j=0) - acc[i] for i in range(6)]
def build(init_name, net_seed, global_seed=137, noise_seed=137, end_time=1.0):
    # the order of the calls is that of the notebooks
    dde.config.set_random_seed(global_seed); np.random.seed(global_seed); tf.random.set_seed(global_seed)
    initializer = getattr(tf.keras.initializers, init_name)(seed=net_seed)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-4, weight_decay=0.004)
    t_eval = np.linspace(0, end_time, 5000)
    rng_noise = np.random.default_rng(noise_seed)                       # independent generator, as in the notebooks
    idx = np.sort(rng_noise.choice(len(t_eval), 30, replace=False)); t_obs = t_eval[idx][:, None]
    y_obs = rng_noise.standard_normal((30, 6))                           # placeholder values: only the shapes matter here
    geom = dde.geometry.TimeDomain(0, end_time)
    bcs = [dde.PointSetBC(t_obs, y_obs[:, i:i + 1], component=i) for i in range(6)]
    data = dde.data.PDE(geom, ode, bcs, num_domain=64, num_boundary=12, num_test=100)
    net = dde.nn.FNN([1] + [64] * 3 + [6], "sin", initializer)
    model = dde.Model(data, net); model.compile(optimizer=optimizer, loss_weights=[1] * 12)
    model.predict([[0.0]])
    return data, model
PRINTED = {("GlorotUniform", 74): (5.808169219804356, 11.850294578149995),     # GU ensemble notebook
           ("GlorotNormal", 15): (15.09684484322941, 12.032418217136808),      # GN ensemble notebook
           ("GlorotUniform", 3): (-1.5630562614768446, 12.037845149791734)}    # BHH-data ensemble notebook
ref = None
for (name, seed), (s0, n0) in PRINTED.items():
    data, model = build(name, seed)
    W = [layer.get_weights()[0] for layer in model.net.layers]
    w_all = np.concatenate([w.flatten() for w in W]); s, n = float(np.sum(w_all)), float(np.linalg.norm(w_all))
    print(f"\n{name} seed {seed}: kernel shapes {[w.shape for w in W]}")
    print(f"   sum  here {s!r}   notebook {s0!r}   difference {abs(s - s0):.1e}")
    print(f"   norm here {n!r}   notebook {n0!r}   difference {abs(n - n0):.1e}")
    print(f"   the two 64x64 kernels are identical: {np.array_equal(W[1], W[2])}   (largest difference {np.abs(W[1] - W[2]).max():.1e})")
    X = data.train_x_all; b = X[:12, 0]; d = X[12:, 0]
    print(f"   residual points data.train_x_all: {X.shape}; first 12 (boundary): {int((b == 0).sum())} at t = 0, {int((b == 1).sum())} at t = 1; "
          f"other {len(d)} in ({d.min():.6f}, {d.max():.6f}), all distinct: {len(np.unique(d)) == len(d)}")
    print(f"   data.train_x {data.train_x.shape} = {sum(data.num_bcs)} observation rows + {X.shape[0]} residual points; num_bcs {data.num_bcs}")
    if ref is None: ref = X.copy()
    else: print(f"   residual points equal to those of the first case: {np.array_equal(ref, X)}")
# same residual points for other network seeds?
for seed in (1, 2, 50, 100):
    data, model = build("GlorotUniform", seed); print(f"network seed {seed:3d}: residual points equal to the first case: {np.array_equal(ref, data.train_x_all)}")
