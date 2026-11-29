"""Summary of the test without the early-abandonment rules (tests/free_A_*.csv, written by test_guards.py).

The test covers every ensemble state for which the protocol keeps no orbit within 10% (asserted here; states in the
test files that do have such an orbit are not used). For each of them the shooting solution without the rules is the
accepted orbit nearest to the state (distance to the orbit, symdist.py), exactly as in the protocol, and it is compared
with the orbit that the protocol keeps (results/orbits_A_*.csv).
Writes tests/guards_summary.csv, tests/guards_summary.json and prints the totals.      Usage: python3 analyze_guards.py
"""
import os, sys, glob, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classify_orbits as co, symdist
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); TOL = 5e-4
rows = []; extra = []
for k in ("GU", "GN", "BHH"):
    f = os.path.join(HERE, "tests", f"free_A_{k}.csv")
    orb = pd.read_csv(os.path.join(RES, f"orbits_A_{k}.csv")).set_index("label")
    z0s = {r.label: np.array(json.loads(r.z0)) for r in pd.read_csv(os.path.join(HERE, "states", f"A_{k}.csv")).itertuples()}
    att = pd.read_csv(os.path.join(RES, f"attempts_A_{k}.csv.gz"))
    free = pd.read_csv(f); need = [l for l, o in orb.iterrows() if not (o.closed == 1 and o.refine < 0.10)]          # no kept orbit within 10%
    assert set(need) <= set(free.label), (k, "not tested:", sorted(set(need) - set(free.label)))
    extra += [l for l in free.label if l not in set(need)]
    for r in free[free.label.isin(need)].itertuples():
        o = orb.loc[r.label]; sols = json.loads(r.solutions); best = None
        for Tg, T, rel, z in sols:
            n = symdist.nearest_point(np.array(z), T, z0s[r.label])
            if best is None or n["dist"] < best[0]["dist"]: best = (n, Tg, T, rel, z)
        row = dict(label=r.label, kept_family=o.family, kept_pct=round(100 * o.refine, 3) if o.closed else np.nan, kept_source=o.source if o.closed else "",
                   accepted_without_rules=r.n_accepted, seconds=r.seconds)
        if best is not None:
            n, Tg, T, rel, z = best; so = co.shooting_orbit(z, T, n["z"], n["T"], z0s[r.label]); d = co.describe(so["z"], so["T"])          # the same standard form as in classify_orbits.py
            a = att[(att.label == r.label) & (np.abs(att.T_guess - Tg) < 1e-9)]
            row.update(free_pct=round(100 * so["refine"], 3), free_solver_pct=round(100 * rel, 3), free_family=d["family"], free_id=d["id"], free_T_star=round(d["T_star"], 4), free_T_guess=Tg,
                       protocol_reason_at_that_T_guess=(a.iloc[0].reason if isinstance(a.iloc[0].reason, str) and a.iloc[0].reason else a.iloc[0].outcome) if len(a) else "")
        fr, kp = row.get("free_pct", np.nan), row["kept_pct"]
        row["nearer_without_rules"] = int(not np.isnan(fr) and (np.isnan(kp) or fr < kp - 100 * TOL)); row["new_within_10pct"] = int(not np.isnan(fr) and fr < 10)
        rows.append(row)
d = pd.DataFrame(rows); d.to_csv(os.path.join(HERE, "tests", "guards_summary.csv"), index=False)
nc = d[d.kept_pct.isna()]; oth = d[d.kept_pct.notna()]; assert (oth.kept_pct >= 10).all()
out = dict(ensembles=dict(states=int(len(d)), not_closed=int(len(nc)), not_closed_closed_without_rules=int(nc.free_pct.notna().sum()),
                          not_closed_lo=float(nc.free_pct.min()), not_closed_hi=float(nc.free_pct.max()), others=int(len(oth)), others_nearer_without_rules=int(oth.nearer_without_rules.sum()),
                          new_within_10=int(d.new_within_10pct.sum()), new_within_10_labels=d[d.new_within_10pct == 1].label.tolist(),
                          reasons_of_the_protocol=d[d.nearer_without_rules == 1].protocol_reason_at_that_T_guess.value_counts().to_dict()))
json.dump(out, open(os.path.join(HERE, "tests", "guards_summary.json"), "w"), indent=1)
print(d[["label", "kept_family", "kept_pct", "free_pct", "free_solver_pct", "free_family", "free_id", "protocol_reason_at_that_T_guess", "nearer_without_rules", "new_within_10pct"]].to_string(index=False))
print(out["ensembles"]); print("tested but not needed (the protocol keeps an orbit within 10%):", extra)
