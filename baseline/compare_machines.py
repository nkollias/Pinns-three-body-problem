"""The shooting protocol run on another machine, compared with the results of this folder, state by state.

Usage:  python3 compare_machines.py OTHER_RESULTS [nproc] [OUT]
        OTHER_RESULTS  a folder with protocol_<set>.csv written by baseline_protocol.py on the other machine (any
                       version since 16 Nov 2026: the rules of the protocol have not changed), and, if the whole
                       pipeline was run there (check_other_machine.py), orbits_<set>.csv. Every set found there
                       that this folder also has is compared with results/ of this folder.
        OUT            output name without extension (default: compare_machines) -> OUT.csv, OUT.json
        "self" as OTHER_RESULTS uses the protocol files of this folder: no state may then differ (test of the method).

The protocol is deterministic on one machine. On another machine rounding differs and single shooting on chaotic
dynamics amplifies it, so an attempt can end differently. Two comparisons are made.

1. What the solver did (exact; protocol files only), per state:
     closed          is there an accepted solution on each machine?
     same periods    is the list of initial periods whose attempt was accepted the same (accepted_T_guess)?
     same orbits     is the set of T* of the accepted solutions the same (all_T_star, 4 decimals)?
   and per attempt (151 initial periods per state): accepted on both machines, here only, there only. An attempt
   "ends differently" if it is accepted on one machine only.
2. What the rule of the paper keeps: the nearest of the accepted orbits, the Euler projection and the Lagrange
   projection (classify_orbits.py).
   EXACT, for a set whose orbits_<set>.csv is in OTHER_RESULTS: the two orbits_<set>.csv are compared directly.
     same          no orbit on either machine, or the same orbit (same identification, T* within 1e-5, |L*| within
                   1e-4) at the same distance (within 0.01 percentage points)
     differs       anything else; "same orbit, other distance" is counted here and marked in OUT.csv
   ESTIMATE, for a set with the protocol file only. The file holds ONE accepted solution in full (z_ref) and the
   T* of all of them; the two projections are closed-form and do not depend on the machine:
     - the distance to the stored solution's orbit is computed from z_ref itself (symdist.nearest_point);
     - every other accepted orbit is identified by its T* (4 decimals) with accepted solutions of THIS folder, and
       the distance is computed on them. The distance to an orbit does not depend on the copy, with one exception:
       the conditions on a copy (T in [0.3, 5]) apply to the period of the solution as the solver returned it, so a
       solution that covers the orbit k times admits other copies than one that covers it once. The file does not
       say how many times the other solutions cover their orbit, so every k that this folder has is tried and the
       result is a range. The same is done if two different orbits of this folder share the T* to 4 decimals
       (difference below 6e-5; e.g. the figure-eight choreography and Simo's figure-eight, 9.2376813 and 9.2376828). An orbit with no
       copy here is "unknown";
     - an accepted Euler or Lagrange solution other than the stored one cannot be nearer than the projection onto
       its family: it is ignored if that projection is admitted, otherwise the projection distance is taken as the
       lower end of the range.
     Per state the result is the distance of the orbit kept on the other machine, as a range [low, high]:
     same          low and high both equal the distance of results/orbits_<set>.csv within 0.01 percentage points
                   (or no orbit on either machine)
     differs       the distance of this folder is outside the range (or an orbit is kept on one machine only)
     undetermined  the distance of this folder is inside a range wider than 0.01 points, or an accepted orbit of
                   the other machine is unknown here and could be the nearest
Output: one line per set and the totals; OUT.csv = one row per state; OUT.json = the counts.
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); sys.path.insert(0, HERE)
import symdist, classify_orbits as co
TOL_T = 6e-5          # a T* given to 4 decimals against a full-precision T* of the same orbit (rounding 5e-5 + scatter of T* between solutions of one orbit, below 1e-5)
TOL_D = 1e-4          # "same distance": 0.01 percentage points (re-converging the nearest point moves it by at most 5e-5)
INF = float("inf"); FAMS = ("Lagrange", "Euler", "Broucke", "figure-eight", "other", "not closed")

def family(Ts, tol):
    """'Euler' / 'Lagrange' if Ts is the scale-free period of a member of the family covered k = 1..12 times, else None"""
    for name, t in (("Lagrange", co.TS_L), ("Euler", co.TS_E)):
        k = max(1, round(Ts / t))
        if k <= 12 and abs(Ts - k * t) < tol: return name
    return None

def name_of(Ts, Ls):
    """catalogue name of an orbit, or its (T*, |L*|)"""
    if Ls is None: return f"T*={Ts:.4f}"
    ident = co.catalogue_id(Ts, Ls)
    return ident if ident != "unmatched" else f"({Ts:.3f}, {Ls:.3f})"

def library():
    """one accepted solution of this folder per orbit and number of covers (T* to 6 decimals, |L*| to 3, k), Euler and
    Lagrange members excluded. T* in the files is taken at T/k, k = the quick cover test of the protocol. Six decimals
    are needed: the figure-eight choreography (T* = 9.2376813) and Simo's figure-eight (9.2376828) differ in the sixth."""
    lib = {}
    for f in sorted(glob.glob(os.path.join(RES, "attempts_*.csv.gz"))) + sorted(glob.glob(os.path.join(RES, "accepted_*.csv.gz"))):
        a = pd.read_csv(f)
        if "outcome" in a: a = a[a.outcome == "accepted"]
        a = a[~a["T"].astype(str).str.startswith("NOT")]
        for Ts, Ls, T, E, z in zip(a.T_star.astype(float), a.L_star.astype(float).abs(), a["T"].astype(float), a.E.astype(float), a.z):
            if family(Ts, 1e-6) is None: lib.setdefault((round(Ts, 6), round(Ls, 3), round(T * abs(E) ** 1.5 / Ts)), (z, T, Ts, Ls))
    return [(np.array(json.loads(z)), T, Ts, Ls, key[2]) for key, (z, T, Ts, Ls) in lib.items()]

def _one(job):
    lab, z0, z_ref, T, Ts_ref, Ls_ref, k_ref, Tstars, cf, dfam, reps = job; z0 = np.array(z0, float); unknown = []; copies = 0.0
    cands = [(d, d, fam + " (closed form)") for fam, d in cf.items()]          # (low, high, name): high = INF if the orbit is not certainly among the accepted ones
    if z_ref is not None:
        d_ref = float(symdist.nearest_point(np.array(z_ref, float), T, z0)["dist"]); fam = family(Ts_ref, 1e-6)
        cands.append((d_ref, d_ref, fam + " (shooting)" if fam else name_of(Ts_ref, Ls_ref)))          # the stored solution is certainly there
        for t in Tstars:
            fam = family(t, 1e-4)
            if fam is not None:
                if fam not in cf: cands.append((dfam[fam], INF, fam + " (shooting, member not stored)"))          # not nearer than the projection onto its family
                continue
            is_ref = abs(Ts_ref - t) <= TOL_T; ds = []
            for z, Tr, Ts, Ls, k in reps:
                if abs(Ts - t) > TOL_T: continue
                d = float(symdist.nearest_point(z, Tr, z0)["dist"]); ds.append((d, name_of(Ts, Ls)))
                if is_ref and abs(Ts - Ts_ref) < 5e-7 and abs(Ls - Ls_ref) < 1e-3 and k == k_ref: copies = max(copies, abs(d - d_ref))          # two copies of the stored orbit with the same k: the distance must agree
            if not ds and not is_ref: unknown.append(float(t)); continue
            if ds: cands.append((min(ds)[0], INF if is_ref else max(ds)[0], min(ds)[1]))          # at least one orbit with this T* was accepted
    lo = min(cands, key=lambda c: c[0], default=(INF, INF, "")); hi = min(cands, key=lambda c: c[1], default=(INF, INF, ""))
    return lab, lo[0], hi[1], unknown, copies, lo[2], (hi[2] if np.isfinite(hi[1]) else "")

def pct(x): return "" if not np.isfinite(x) else round(100 * x, 4)

if __name__ == "__main__":
    other = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2; out = sys.argv[3] if len(sys.argv) > 3 else "compare_machines"
    self_test = other == "self"
    if self_test: other = RES
    names = sorted(os.path.basename(f)[9:-4] for f in glob.glob(os.path.join(other, "protocol_*.csv")))
    names = [n for n in names if os.path.exists(os.path.join(RES, f"orbits_{n}.csv")) and n != "mac_GU"]; assert names, "no protocol_<set>.csv there that this folder also has"
    lib = None; rows = []; summary = {}
    KEYS = ["states", "closed_both", "closed_here_only", "closed_there_only", "same_periods", "same_orbits", "same", "differs", "undetermined", "same_orbit_other_distance",
            "w10_here", "w10_there_low", "w10_there_high", "w5_here", "w5_there_low", "w5_there_high", "rows_equal", "rows_equal_but_time", "exact",
            "attempts", "accepted_both", "accepted_here_only", "accepted_there_only"]
    rng = lambda a, b: f"{a}" if a == b else f"{a}-{b}"
    line = lambda n, k: (f"{n:18s} {k['states']:6d} | {k['closed_both']:6d} {k['closed_here_only']:5d} {k['closed_there_only']:6d} | {k['same_periods']:8d} {k['same_orbits']:7d} || {k['same']:6d} {k['differs']:8d} {k['undetermined']:13d} |"
                         f" {k['w10_here']:6d} {rng(k['w10_there_low'], k['w10_there_high']):>7s} | {k['w5_here']:6d} {rng(k['w5_there_low'], k['w5_there_high']):>7s}")
    print(f"{'':18s} {'':6s} | {'accepted solution on':^19s} | {'accepted: same':^16s} || {'orbit kept by the rule':^29s} | {'within 10%':^14s} | {'within 5%':^14s}")
    print(f"{'set':18s} {'states':>6s} | {'both':>6s} {'here':>5s} {'there':>6s} | {'periods':>8s} {'orbits':>7s} || {'same':>6s} {'differs':>8s} {'undetermined':>13s} | {'here':>6s} {'there':>7s} | {'here':>6s} {'there':>7s}")
    worst = 0.0; copies = 0.0; cf_agree = 0.0; fam_lines = []
    for n in names:
        b = pd.read_csv(os.path.join(other, f"protocol_{n}.csv")).drop_duplicates("label").set_index("label"); a = pd.read_csv(os.path.join(RES, f"protocol_{n}.csv")).set_index("label")
        o = pd.read_csv(os.path.join(RES, f"orbits_{n}.csv")).set_index("label"); cf = co.closed_form(n)
        st = pd.read_csv(os.path.join(HERE, "states", co.STATES_OF.get(n, n) + ".csv")).set_index("label")
        lab = [l for l in a.index if l in b.index]
        if len(lab) < len(a): print(f"   {n}: only {len(lab)} of the {len(a)} states are in the other folder")
        a, b = a.loc[lab], b.loc[lab]; ca, cb = a.closed == 1, b.closed == 1
        par = lambda x, nd: tuple(np.round(json.loads(x), nd)) if isinstance(x, str) else ()
        same_acc = pd.Series([par(x, 2) == par(y, 2) for x, y in zip(a.accepted_T_guess, b.accepted_T_guess)], index=lab); same_orb = pd.Series([par(x, 4) == par(y, 4) for x, y in zip(a.all_T_star, b.all_T_star)], index=lab)
        acc = [(set(par(x, 2)), set(par(y, 2))) for x, y in zip(a.accepted_T_guess, b.accepted_T_guess)]          # per attempt: the initial periods whose attempt was accepted
        assert (a.n_grid == b.n_grid).all()
        shared = [c for c in a.columns if c in b.columns]; nt = [c for c in shared if c != "seconds"]
        def eqr(cols):          # rows equal in these columns (as text, or as numbers: 1 and 1.0 are the same value)
            ok = pd.Series(True, index=a.index)
            for c in cols:
                x, y = a[c], b[c]; xn, yn = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
                ok &= (x.astype(str) == y.astype(str)) | (x.isna() & y.isna()) | (xn.notna() & yn.notna() & (xn == yn))
            return ok
        eq_all = eqr(shared) & ca & cb; eq_nt = eqr(nt) & ca & cb          # rows with an accepted solution: every value equal (eq_nt: run time aside)
        fo = os.path.join(other, f"orbits_{n}.csv"); exact = os.path.exists(fo) and not self_test
        k = dict.fromkeys(KEYS, 0); k.update(states=len(lab), closed_both=int((ca & cb).sum()), closed_here_only=int((ca & ~cb).sum()), closed_there_only=int((~ca & cb).sum()), exact=int(exact),
                                             same_periods=int(same_acc.sum()), same_orbits=int(same_orb.sum()), rows_equal=int(eq_all.sum()), rows_equal_but_time=int(eq_nt.sum()),
                                             attempts=int(a.n_grid.sum()), accepted_both=sum(len(x & y) for x, y in acc), accepted_here_only=sum(len(x - y) for x, y in acc),
                                             accepted_there_only=sum(len(y - x) for x, y in acc))
        base = lambda l: dict(set=n, label=l, here_family=o.family[l], here_id=o.id[l] if o.closed[l] == 1 else "", here_source=o.source[l] if o.closed[l] == 1 else "")
        tail = lambda l: dict(closed_here=int(ca[l]), closed_there=int(cb[l]), n_accepted_here=int(a.n_accepted[l]), n_accepted_there=int(b.n_accepted[l]), same_periods=int(same_acc[l]), same_orbits=int(same_orb[l]))
        if exact:          # ---- the other machine ran the whole pipeline: compare the kept orbits directly
            ob = pd.read_csv(fo).drop_duplicates("label").set_index("label"); assert all(l in ob.index for l in lab), f"{fo}: states missing"
            for l in lab:
                p, q = o.loc[l], ob.loc[l]; h = float(p.refine) if p.closed == 1 else INF; d = float(q.refine) if q.closed == 1 else INF
                cf_agree = max(cf_agree, abs(float(p.d_euler) - float(q.d_euler)), abs(float(p.d_lagrange) - float(q.d_lagrange)))
                same_orbit = h < INF and d < INF and p.id == q.id and abs(p.T_star - q.T_star) < 1e-5 and abs(abs(p.L_star) - abs(q.L_star)) < 1e-4
                status = "same" if (h == INF and d == INF) or (same_orbit and abs(h - d) < TOL_D) else "same orbit, other distance" if same_orbit else "differs"
                if status == "same" and h < INF: worst = max(worst, abs(h - d))
                k["same" if status == "same" else "differs"] += 1; k["same_orbit_other_distance"] += status == "same orbit, other distance"
                k["w10_here"] += h < 0.10; k["w10_there_low"] += d < 0.10; k["w10_there_high"] += d < 0.10; k["w5_here"] += h < 0.05; k["w5_there_low"] += d < 0.05; k["w5_there_high"] += d < 0.05
                who = (q.id if q.id != "unmatched" else f"({q.T_star:.3f}, {abs(q.L_star):.3f})") if d < INF else ""
                rows.append(dict(base(l), status=status, here_pct=pct(h), there_pct_low=pct(d), there_pct_high=pct(d), there_orbit_low=who, there_orbit_high=who, unknown_T_star="",
                                 there_family=q.family, there_source=q.source if d < INF else "", there_T_star=q.T_star if d < INF else "", there_L_star=q.L_star if d < INF else "", **tail(l)))
            fh = o.loc[lab].family.value_counts(); ft = ob.loc[lab].family.value_counts()
            fam_lines.append(f"   {n:14s} here  " + " / ".join(f"{int(fh.get(f, 0)):3d}" for f in FAMS) + f"\n   {'':14s} there " + " / ".join(f"{int(ft.get(f, 0)):3d}" for f in FAMS))
            k["families_here"] = {f: int(fh.get(f, 0)) for f in FAMS}; k["families_there"] = {f: int(ft.get(f, 0)) for f in FAMS}
        else:          # ---- protocol file only: estimate
            if lib is None: lib = library()
            jobs = []
            for l in lab:
                p = b.loc[l]; closed = p.closed == 1; Ts_all = list(par(p.all_T_star, 4)) if closed else []
                jobs.append((l, json.loads(st.loc[l].z0), json.loads(p.z_ref) if closed else None, float(p["T"]) if closed else 0.0, float(p.T_star) if closed else 0.0, abs(float(p.L_star)) if closed else 0.0,
                             int(p.k_cover) if closed else 0, Ts_all, {c[1]: float(c[0]) for c in cf[l][2]}, {"Euler": float(cf[l][0]), "Lagrange": float(cf[l][1])}, [r for r in lib if any(abs(r[2] - t) <= TOL_T for t in Ts_all)]))
            with Pool(nproc) as pool: res = pool.map(_one, jobs, chunksize=4)
            for l, lo, hi, unknown, cp, who_lo, who_hi in res:
                h = float(o.refine[l]) if o.closed[l] == 1 else INF; copies = max(copies, cp)
                if unknown: lo, who_lo = 0.0, "unknown orbit"          # an orbit that this folder does not have can be at any distance
                eq = lambda x: (h == INF and x == INF) or (h < INF and x < INF and abs(h - x) < TOL_D)
                inside = (h == INF and hi == INF) or (h < INF and lo - TOL_D < h < hi + TOL_D)
                status = "same" if eq(lo) and eq(hi) else "undetermined" if inside else "differs"
                if status == "same" and h < INF: worst = max(worst, abs(h - lo), abs(h - hi))
                k[status] += 1; k["w10_here"] += h < 0.10; k["w10_there_low"] += hi < 0.10; k["w10_there_high"] += lo < 0.10; k["w5_here"] += h < 0.05; k["w5_there_low"] += hi < 0.05; k["w5_there_high"] += lo < 0.05
                rows.append(dict(base(l), status=status, here_pct=pct(h), there_pct_low="" if unknown else pct(lo), there_pct_high=pct(hi), there_orbit_low=who_lo, there_orbit_high=who_hi,
                                 unknown_T_star=json.dumps(unknown) if unknown else "", there_family="", there_source="", there_T_star="", there_L_star="", **tail(l)))
        k = {key: (int(v) if not isinstance(v, dict) else v) for key, v in k.items()}; summary[n] = k; print(line(n, k) + ("   exact" if exact else "   estimate"), flush=True)
    tot = {key: int(sum(s[key] for s in summary.values())) for key in KEYS}
    print(line(f"ALL {len(names)} SETS", tot))
    print(f"\n{tot['states']} states. The rule keeps an orbit at the same distance on both machines (or none on both) for {tot['same']}; a different result for {tot['differs']}"
          + (f" (the same orbit at another distance for {tot['same_orbit_other_distance']} of them)" if tot["exact"] else "") + f"; undetermined for {tot['undetermined']}.")
    print(f"Largest difference of distance among the states counted as same: {100 * worst:.4f} percentage points.")
    dif = tot["accepted_here_only"] + tot["accepted_there_only"]
    print(f"Attempts: {tot['attempts']}. Accepted on both {tot['accepted_both']}, here only {tot['accepted_here_only']}, there only {tot['accepted_there_only']}: "
          f"{dif} attempts ({100 * dif / tot['attempts']:.1f}%) end differently.")
    if tot["exact"]:
        print(f"Closed-form distances (Euler and Lagrange projections) on the two machines agree to {100 * cf_agree:.1e} points.")
        print("Families of the kept orbits (Lagrange / Euler / BHH-like / figure-eight / other / not closed):\n" + "\n".join(fam_lines))
    if tot["exact"] < len(names): print(f"Estimated sets: two copies of the stored orbit (its solution there, a solution here, same k) give distances that agree to {100 * copies:.1e} points.")
    if not self_test:
        print(f"Rows with an accepted solution whose every value equals this folder's (run time aside): {tot['rows_equal_but_time']} of {tot['closed_both']}."
              + (" The two runs did the same arithmetic (same kind of machine and libraries): this comparison then says nothing about the sensitivity to rounding." if tot["rows_equal_but_time"] == tot["closed_both"] > 0 else ""))
        if tot["rows_equal"] == tot["closed_both"] > 0: print("WARNING: the run times are equal too: the files of the other folder are copies of this folder's.")
    pd.DataFrame(rows).to_csv(out + ".csv", index=False)
    json.dump(dict(other=os.path.relpath(other, HERE), sets=summary, total=tot, largest_difference_same=float(worst), copies_agree=float(copies), closed_form_agree=float(cf_agree),
                   orbits_in_library=len(lib) if lib is not None else 0), open(out + ".json", "w"), indent=1)
    print(f"Details: {out}.csv (one row per state), {out}.json")
