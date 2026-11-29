"""What the baseline takes from the public repository pinns-three-body-problem of N. Kollias, with one correction.

1. The per-seed tables of the three ensembles, folder 08-Seed_ensemble_experiments of the repository:
       table(key, repo)      robustness_*_statistics.csv (one row per seed),   key = GU, GN or BHH
       released(key, repo)   the same table exactly as released (used where the labels of the submission are meant)
       full(key, repo)       robustness_*_full.csv (every refinement of the submission, as released)
   CORRECTION. In the released table of the GN ensemble the row of seed 17 repeats the row of seed 16: the network of
   seed 17 had not been trained. N. Kollias trained it with the settings of the ensemble (27 Nov 2026). Its row is the
   file seed_17_robustness_GlorotNormal_statistics.csv of this folder; table("GN", repo) puts it in the place of the
   released row. The released file is not changed, and nothing else is.
2. From the output stored in two notebook files (the notebooks are not executed):
       figure_eight_state(repo)     the network state of the released figure-eight-data notebook (folder 06, network
                                    seed 22): the twelve numbers that the notebook prints for t = 0
       figure_eight_refined(repo)   the initial conditions and the period that the least-squares refinement of that
                                    notebook returned (the orbit drawn in its second figure)
       figure_eight_loss(repo)      the final training loss printed by that notebook (weighted sum of the two terms)
       trainable_C(repo)            the value of the trainable parameter C printed at the end of the run of the
                                    supplementary material (folder 04)
       stored_figure(repo, name)    a figure exactly as it is stored in a notebook file (PNG bytes): the two panels of
                                    Figure 1 (the two notebooks of folder 05) and the two panels of Figure 7 (folder 06)

python3 repository_inputs.py REPO_DIR
    writes states/A_GU.csv, states/A_GN.csv, states/A_BHH.csv (column ic_pinn_com of the tables) and the row
    "fig8data:nb" of states/A_fig8data.csv (the notebook state, moved to the centre of mass), and says which rows of
    the files on disk change.
"""
import os, sys, re, csv, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import baseline_protocol as bp
FOLDER = {"GU": "02-Lagrange_Glorot_Uniform_100seeds", "GN": "01-Lagrange_Glorot_Normal_100seeds", "BHH": "03-BHH_Glorot_Uniform_100seeds"}
STATISTICS = {"GU": "robustness_GlorotUniform_statistics.csv", "GN": "robustness_GlorotNormal_statistics.csv", "BHH": "robustness_BHH_GlorotUniform_statistics.csv"}
FULL = {"GU": "robustness_Lagrange-GlorotUniform_full.csv", "GN": "robustness_GlorotNormal_full.csv", "BHH": "robustness_BHH_GlorotUniform_full.csv"}
SEED17 = os.path.join(HERE, "seed_17_robustness_GlorotNormal_statistics.csv")
FIG8_NOTEBOOK = os.path.join("06-Cross-family orbit discovery", "git_Cross_family_orbit_discovery.ipynb")
# figure of the paper -> (notebook, title of the plot in the cell that drew it); the last figure stored with that cell is taken
FIGURES = {"fig_orbit_glorot_uniform.png": (os.path.join("05-Orbit_discovery_metrics", "1 Glorot_Uniform", "git_Glorot_uniform_from_Lagrange_to_Euler.ipynb"), "3-Body System: PINN vs Numerical vs Noisy Observations"),
           "fig_orbit_glorot_normal.png": (os.path.join("05-Orbit_discovery_metrics", "2 Glorot_Normal", "git_Glorot_Normal_from_Lagrange_to_Lagrange.ipynb"), "3-Body System: PINN vs Numerical vs Noisy Observations"),
           "fig_bhh_pinn_solution.png": (FIG8_NOTEBOOK, "3-Body System: PINN vs Numerical vs Noisy Observations"),
           "fig_bhh_extrapolated_ics.png": (FIG8_NOTEBOOK, "Least-Squares Refined Orbit")}
C_NOTEBOOK = os.path.join("04-noisy_data", "3 pinn_no_ICs_and_trainable_variable", "Trainable_variable_no_ICs", "git_noisy_data_no_ICs_trainable_variable.ipynb")

def _path(repo, key, names):
    key = "BHH" if key == "BH" else key
    return os.path.join(repo, "08-Seed_ensemble_experiments", FOLDER[key], names[key])

def full(key, repo):
    return pd.read_csv(_path(repo, key, FULL))

def released(key, repo):
    st = pd.read_csv(_path(repo, key, STATISTICS)); assert sorted(st.seed) == list(range(1, 101)), key
    return st

def table(key, repo):
    st = released(key, repo)
    if key == "GN":
        new = pd.read_csv(SEED17); assert list(new.columns) == list(st.columns) and list(new.seed) == [17]
        assert st[st.seed == 16].ic_pinn_com.iloc[0] == st[st.seed == 17].ic_pinn_com.iloc[0], "the released row of seed 17 no longer repeats that of seed 16: is the correction still needed?"
        i = int(np.flatnonzero(st.seed.values == 17)[0]); st = pd.concat([st.iloc[:i], new, st.iloc[i + 1:]], ignore_index=True)
    return st

def _printed(repo, notebook):
    """everything that the code cells of a notebook printed, as stored in the notebook file"""
    nb = json.load(open(os.path.join(repo, notebook), encoding="utf-8"))
    return "\n".join("".join(o["text"]) for c in nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []) or [] if "text" in o)

def figure_eight_state(repo):
    """the state printed by the notebook, internal order [x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3], as printed (not centred)"""
    text = _printed(repo, FIG8_NOTEBOOK)
    rows = re.findall(r"^body_([123])\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", text, re.M); assert [r[0] for r in rows] == ["1", "2", "3"], rows
    a = np.array([[float(x) for x in r[1:]] for r in rows])          # per body: x, y, vx, vy
    return np.concatenate([a[:, :2].ravel(), a[:, 2:].ravel()])

def figure_eight_refined(repo):
    """(state in internal order, period) returned by the least-squares refinement of the notebook, as printed"""
    text = _printed(repo, FIG8_NOTEBOOK); names = ["x1", "y1", "x2", "y2", "x3", "y3", "vx1", "vy1", "vx2", "vy2", "vx3", "vy3"]
    z = [re.findall(r"^\s*" + n + r"\s*=\s*(\S+)\s*$", text, re.M) for n in names]; T = re.findall(r"^Refined period:\s*(\S+)\s*$", text, re.M)
    assert all(len(v) == 1 for v in z) and len(T) == 1, (z, T)
    return np.array([float(v[0]) for v in z]), float(T[0])

def figure_eight_loss(repo):
    v = set(re.findall(r"^Final Training Loss\s*:\s*(\S+)\s*$", _printed(repo, FIG8_NOTEBOOK), re.M)); assert len(v) == 1, v          # printed twice, same value
    return float(v.pop())

def trainable_C(repo):
    v = re.findall(r"final value of trainable variable C:.*numpy=([0-9.]+)", _printed(repo, C_NOTEBOOK)); assert len(v) == 1, v
    return float(v[0])

def stored_figure(repo, name):
    import base64
    notebook, title = FIGURES[name]; nb = json.load(open(os.path.join(repo, notebook), encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code" and f'plt.title("{title}")' in "".join(c["source"])]; assert len(cells) == 1, (name, len(cells))
    png = [o["data"]["image/png"] for o in cells[0].get("outputs", []) or [] if "image/png" in o.get("data", {})]; assert png, name
    return base64.b64decode("".join(png[-1]) if isinstance(png[-1], list) else png[-1])

def _changed(path, rows):
    old = {r["label"]: r["z0"] for r in csv.DictReader(open(path))} if os.path.exists(path) else {}
    return [l for l, z in rows if old.get(l) != json.dumps([float(x) for x in z])]

if __name__ == "__main__":
    if len(sys.argv) < 2: raise SystemExit(__doc__)
    repo = sys.argv[1]
    for key in ("GU", "GN", "BHH"):
        rows = []
        for r in table(key, repo).itertuples():
            z = bp.from_notebook_order(json.loads(r.ic_pinn_com))          # the column is in notebook order
            com = np.abs(z[:6].reshape(3, 2).sum(0)).max(); mom = np.abs(z[6:].reshape(3, 2).sum(0)).max()
            assert com < 1e-9 and mom < 1e-9, f"{key} seed {r.seed}: ic_pinn_com is not centred (|sum r| = {com:.1e}, |sum v| = {mom:.1e})"
            rows.append((f"{key}:{r.seed}", z))
        path = os.path.join(HERE, "states", f"A_{key}.csv"); ch = _changed(path, rows); bp.write_states(path, rows); print(f"   rows that changed: {ch if ch else 'none'}")
    path = os.path.join(HERE, "states", "A_fig8data.csv"); old = [(r["label"], json.loads(r["z0"])) for r in csv.DictReader(open(path))]
    z = bp.com_centre(figure_eight_state(repo)); rows = [(l, z if l == "fig8data:nb" else z0) for l, z0 in old]; assert [l for l, _ in rows] == ["fig8data:table9", "fig8data:nb"]
    ch = _changed(path, rows); bp.write_states(path, rows); print(f"   rows that changed: {ch if ch else 'none'}")
