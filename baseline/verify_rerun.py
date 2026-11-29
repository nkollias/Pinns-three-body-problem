"""Do the result files written by the current code (results_rerun/) equal the stored results (results/)?
Compares every column the two files share, for every state.   Usage: python3 verify_rerun.py [GU GN BHH]
First re-run the ensembles into results_rerun/, e.g.
    mkdir results_rerun; python3 baseline_protocol.py run states/A_GU.csv results_rerun/protocol_A_GU.csv all 2 results_rerun/attempts_A_GU.csv"""
import sys, json
import numpy as np, pandas as pd
tot = {}; ok_all = True
for k in sys.argv[1:] or ["GU", "GN", "BHH"]:
    a = pd.read_csv(f"results/protocol_A_{k}.csv").set_index("label"); b = pd.read_csv(f"results_rerun/protocol_A_{k}.csv").set_index("label")
    if len(b) < len(a): print(k, "incomplete:", len(b), "of", len(a)); ok_all = False; continue
    b = b.loc[a.index]; bad = []
    for c in a.columns:
        if c == "seconds" or c not in b.columns: continue
        x, y = a[c], b[c]
        same = (x.isna() & y.isna()) | (x.astype(str) == y.astype(str))
        if not same.all():
            xn, yn = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
            same = same | ((xn - yn).abs() <= 0)
        if not same.all(): bad.append((c, int((~same).sum())))
    for r in b.reasons:
        for kk, v in json.loads(r).items(): tot[kk] = tot.get(kk, 0) + v
    print(f"{k}: {len(a)} states; columns compared: {len([c for c in a.columns if c in b.columns and c != 'seconds'])}; differences: {bad if bad else 'none'}; accepted attempts {int(b.n_accepted.sum())} of {int(b.n_grid.sum())}")
    ok_all &= not bad
n = sum(tot.values())
print("attempts that were not accepted:", n, "|", ", ".join(f"{kk} {v} ({100 * v / n:.0f}%)" for kk, v in sorted(tot.items(), key=lambda kv: -kv[1])))
print("IDENTICAL" if ok_all else "NOT IDENTICAL")
