"""Protocol results in the layout of the statistics.csv files of the repository, so that the functions written
for those files can read them unchanged, and old and new results can be compared line by line.

For each ensemble writes results/statistics_protocol_<set>.csv with the columns of robustness_*_statistics.csv
    seed, train_loss, LPDE, LDATA, family, collinearity, equilateral, T_refined, T_star, closure_error,
    ic_pinn_raw, ic_pinn_com, ic_refined, rel_norm
where family, T_refined, T_star, closure_error, ic_refined and rel_norm are those of the orbit kept by the protocol
(ic_refined = the point of the orbit nearest to the network state; T_refined = its minimal period; rel_norm = the
distance from the network state to the orbit; closure_error = closure re-integrated at 1e-13/1e-15), and the extra
columns L_star, catalogue_id, source ("shooting" or "closed form") and rel_norm_solver (shooting solutions: the
distance to the initial condition that the solver returned, as in the submission).
The losses and the network state of GN seed 17 are those of the network trained on 27 Nov 2026 (repository_inputs.py).
ic_pinn_com and ic_refined are in notebook order [x1,y1,vx1,vy1,x2,y2,vx2,vy2,x3,y3,vx3,vy3], as in the original
files. States that do not close have family "not closed" and empty orbit columns.
Usage: python3 export_for_notebooks.py REPO_DIR
"""
import os, sys, json
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_protocol as bp, repository_inputs as ri
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
REPO = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("REPO", "../pinns-three-body-problem")
FAM = {"Lagrange": "L", "Euler": "E", "Broucke": "B", "figure-eight": "IA_1", "other": "other", "not closed": "not closed"}
for k in ("GU", "GN", "BHH"):
    st = ri.table(k, REPO); o = pd.read_csv(os.path.join(RES, f"orbits_A_{k}.csv")); o["seed"] = o.label.str.split(":").str[1].astype(int); o = o.set_index("seed")
    rows = []
    for r in st.itertuples():
        p = o.loc[r.seed]; closed = int(p.closed) == 1
        rows.append(dict(seed=r.seed, train_loss=r.train_loss, LPDE=r.LPDE, LDATA=r.LDATA, family=FAM[p.family],
                         collinearity=f"{p['col']:.2e}" if closed else "", equilateral=f"{p['eq']:.2e}" if closed else "",
                         T_refined=repr(float(p['T'])) if closed else "", T_star=f"{p.T_star:.10f}" if closed else "", closure_error=f"{p.closure_ref:.2e}" if closed else "",
                         ic_pinn_raw=r.ic_pinn_raw, ic_pinn_com=r.ic_pinn_com,
                         ic_refined=json.dumps([float(x) for x in bp.to_notebook_order(json.loads(p.z_orbit))]) if closed else "",
                         rel_norm=f"{100 * p.refine:.2f}%" if closed else "", L_star=f"{p.L_star:.6f}" if closed else "", catalogue_id=p.id if closed else "",
                         source=p.source if closed else "", rel_norm_solver=f"{100 * p.refine_solver:.2f}%" if closed and p.source == "shooting" else ""))
    out = os.path.join(RES, f"statistics_protocol_{k}.csv"); pd.DataFrame(rows).to_csv(out, index=False); print(f"{k}: {len(rows)} seeds -> {out}")
