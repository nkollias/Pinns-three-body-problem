"""All accepted shooting solutions of a set, recomputed from the list of accepted T_guess values stored in
results/protocol_<set>.csv (the protocol is deterministic on a given machine, so each attempt is reproduced exactly;
the nearest of them must be the stored kept solution - this is checked).
Writes results/accepted_<set>.csv.gz : label, T_guess, T, rel_norm, E, Lz, T_star, L_star, closure, z (internal order).
Usage: python3 recompute_accepted.py <nproc> [set prefix ...]      (sets that already have an attempts file are skipped)
"""
import os, sys, csv, json, glob, gzip
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_protocol as bp
from classify_orbits import STATES_OF
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")

def one(job):
    label, z0, tgs, T_kept, rel_kept = job; z0 = np.array(z0, float); out = []; best = None
    for Tg in tgs:
        s, outcome, d = bp.refine_one(z0, Tg)
        if s is None: out.append([label, Tg, "NOT_REPRODUCED:" + outcome] + [""] * 8); continue
        out.append([label, Tg, s["T"], s["rel_norm"], s["E"], s["Lz"], s["T_star"], s["L_star"], s["closure"], json.dumps(s["z_ref"]), ""])
        if best is None or s["rel_norm"] < best[0]: best = (s["rel_norm"], s["T"])
    ok = best is not None and abs(best[0] - rel_kept) < 1e-12 and abs(best[1] - T_kept) < 1e-12
    return out, label, ok

if __name__ == "__main__":
    nproc = int(sys.argv[1]); pref = sys.argv[2:]
    for pf in sorted(glob.glob(os.path.join(RES, "protocol_*.csv"))):
        name = os.path.basename(pf)[len("protocol_"):-4]; outf = os.path.join(RES, f"accepted_{name}.csv.gz")
        if name == "mac_GU" or os.path.exists(os.path.join(RES, f"attempts_{name}.csv.gz")) or os.path.exists(outf): continue
        if pref and not any(name.startswith(p) for p in pref): continue
        z0s = {r["label"]: json.loads(r["z0"]) for r in csv.DictReader(open(os.path.join(HERE, "states", STATES_OF.get(name, name) + ".csv")))}
        jobs = [(p["label"], z0s[p["label"]], json.loads(p["accepted_T_guess"]), float(p["T"]), float(p["rel_norm"])) for p in csv.DictReader(open(pf)) if p["closed"] == "1"]
        with Pool(nproc) as pool: res = pool.map(one, jobs, chunksize=2)
        bad = [lab for _, lab, ok in res if not ok]
        with gzip.open(outf + ".tmp", "wt", newline="") as fh:
            w = csv.writer(fh); w.writerow(["label", "T_guess", "T", "rel_norm", "E", "Lz", "T_star", "L_star", "closure", "z", "note"])
            for rows, _, _ in res: w.writerows(rows)
        os.replace(outf + ".tmp", outf)
        print(f"{name}: {len(jobs)} states, {sum(len(r) for r, _, _ in res)} accepted attempts; kept solution reproduced for {len(jobs) - len(bad)} of {len(jobs)}" + (f"; NOT for {bad[:8]}" if bad else ""), flush=True)
