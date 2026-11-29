"""Protocol against the hand-initialised refinement of the submitted version, seed by seed.

For every seed of the three ensembles:
  manual     the orbit stored in the statistics.csv of the repository (ic_refined, T_refined, rel_norm): one
             least_squares run from a period guess chosen by hand (GN seed 17: the row of the network trained on
             27 Nov 2026, repository_inputs.py);
  protocol   the orbit kept by the protocol (results/orbits_A_<set>.csv).
Both are measured in the same way: by the distance from the network state to the ORBIT (its nearest copy under the
symmetries of the problem; symdist.py). manual_solver_pct is the distance to the initial condition that the manual
run returned (the value printed in the submission), manual_refine_pct the distance to that orbit.
The manual orbit is also tested against the acceptance rules of the protocol (E < 0, T in [0.3, 5], distance
< 2 |z0|, no approach < 0.01). Its closure is re-computed with the protocol's integrator from the stored initial
conditions and reported (column manual_closure); because the stored digits limit it (1e-8 .. 3e-7 for some seeds),
the manual orbit is taken as an orbit if this closure is below 1e-6.
Writes results/compare_manual_<set>.csv and prints a summary.      Usage: python3 compare_manual.py REPO_DIR
"""
import os, sys, ast, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_protocol as bp, symdist, repository_inputs as ri
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
REPO = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("REPO", "../pinns-three-body-problem")
MANFAM = {"L": "Lagrange", "E": "Euler", "B": "BHH-like", "IA_1": "figure-eight", "other": "other"}
PROFAM = {"Broucke": "BHH-like"}
TOL = 5e-4          # two refinement distances are called equal within 0.05 percentage points

def manual_check(zp, zr, T):
    """the manual orbit against the acceptance rules of the protocol"""
    clos = bp.closure(zr, T); E, _ = bp.energy_L(zr); rel = np.linalg.norm(zr - zp) / np.linalg.norm(zp)
    dmin = bp.min_pair_dist(zr, T) if (0.05 < T < 20) else float("nan")
    why = [w for w, bad in (("closure>=1e-6", clos >= 1e-6), ("E>=0", E >= 0), ("T outside [0.3,5]", not (bp.T_LO <= T <= bp.T_HI)),
                            ("distance>=200%", rel >= bp.REL_MAX), ("approach<0.01", not (dmin > bp.D_MIN))) if bad]
    return clos, dmin, rel, "; ".join(why)

def main():
    tot = {}
    for k in ("GU", "GN", "BHH"):
        st = ri.table(k, REPO); o = pd.read_csv(os.path.join(RES, f"orbits_A_{k}.csv")); o["seed"] = o.label.str.split(":").str[1].astype(int)
        hpath = os.path.join(RES, f"homographic_A_{k}.csv"); h = pd.read_csv(hpath) if os.path.exists(hpath) else None
        if h is not None: h["seed"] = h.label.str.split(":").str[1].astype(int); h = h.set_index("seed")
        o = o.set_index("seed"); rows = []
        for r in st.itertuples():
            zp = bp.from_notebook_order(ast.literal_eval(r.ic_pinn_com)); zr = bp.from_notebook_order(ast.literal_eval(r.ic_refined))
            clos, dmin, rel_solver, why = manual_check(zp, zr, float(r.T_refined)); p = o.loc[r.seed]; closed = int(p.closed) == 1
            rel = symdist.nearest_point(zr, float(r.T_refined), zp)["dist"] if (clos < 1e-6 and 0.05 < float(r.T_refined) < 20) else rel_solver
            pro = float(p.refine) if closed else np.nan
            if not closed: nearer = "protocol keeps no orbit"
            elif why: nearer = "manual orbit not within the rules"
            elif rel < pro - TOL: nearer = "manual"
            elif pro < rel - TOL: nearer = "protocol"
            else: nearer = "equal"
            row = dict(seed=r.seed, manual_family=MANFAM.get(r.family, r.family), manual_T=r.T_refined, manual_T_star=r.T_star, manual_solver_pct=round(100 * rel_solver, 2), manual_refine_pct=round(100 * rel, 2),
                       manual_closure=clos, manual_min_distance=dmin, manual_outside_rules=why,
                       protocol_family=PROFAM.get(p.family, p.family), protocol_id=p.id if closed else "", protocol_T=p["T"] if closed else "", protocol_T_star=p.T_star if closed else "",
                       protocol_refine_pct=round(100 * pro, 2) if closed else "", nearer=nearer)
            if h is not None:
                row.update(euler_distance_pct=round(100 * h.loc[r.seed].d_euler, 2), lagrange_distance_pct=round(100 * h.loc[r.seed].d_lagrange, 2))
            rows.append(row)
        d = pd.DataFrame(rows); d.to_csv(os.path.join(RES, f"compare_manual_{k}.csv"), index=False)
        c = d.nearer.value_counts().to_dict(); tot = {x: tot.get(x, 0) + c.get(x, 0) for x in set(tot) | set(c)}
        print(f"{k}: " + ", ".join(f"{a}: {b}" for a, b in sorted(c.items())))
        for r in d[d.nearer == "manual"].itertuples():
            print(f"     seed {r.seed}: manual {r.manual_family} {r.manual_refine_pct}%  |  protocol {r.protocol_family} {r.protocol_refine_pct}%")
    print("all three ensembles: " + ", ".join(f"{a}: {b}" for a, b in sorted(tot.items())))

if __name__ == "__main__":
    main()
