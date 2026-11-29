"""Every number and table of Section 4 of the revised manuscript, generated from the result files.

The orbit kept for a state is the NEAREST of (a) its shooting solution (the accepted orbit nearest to the state, the
distance to an orbit being taken at its nearest point under the symmetries of the problem: symdist.py,
symmetric_solutions.py) and (b) the nearest Euler and Lagrange orbits computed from their closed form (homographic.py);
classify_orbits.py.
The refinement distance (column refine) is the distance from the state to the kept orbit. Columns *_shooting of the
orbit files keep what the shooting solver alone returned; macros with "Sh" in their name are computed from those.
refine_solver = distance to the initial condition returned by the solver (the refinement distance of the submission).

Inputs   results/orbits_<set>.csv (classify_orbits.py), states/<set>.csv, the per-seed tables of the three ensembles
         and the released figure-eight-data notebook (repository of N. Kollias, read through repository_inputs.py,
         which puts the row of the retrained GN seed 17 in its place), the checkpoint table of the Lagrange-data
         sweep, the catalogue (atlas_invariants_equal_mass_results.csv, through classify_orbits.py), observations.py;
         for the robustness of the baseline (section 6b of the output): results/homographic_<set>.csv,
         results/random_draws.json (random_draws.py), results/distance_measures.csv (distance_measures.py),
         collision_limit_0.0001/per_state.csv (collision_limit.py), last_bit/ (check_other_machine.py lastbit).
Outputs  results/paper_numbers.txt   human-readable record
         <OUT>/numbers.tex           one LaTeX macro per number (\\N...)
         <OUT>/gen/tab_*.tex         complete tabular environments
Usage:   python3 make_paper_numbers.py OUT_DIR REPO_DIR
"""
import os, sys, json, glob, csv, ast, hashlib
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency, binomtest, fisher_exact
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_protocol as bp, fast_flow, symdist, observations as ob, classify_orbits as co, repository_inputs as ri, check_eights as ce

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "paper")
REPO = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("REPO", "../pinns-three-body-problem")
SWEEP_GN = os.path.join(HERE, "checkpoint_sweep_results-GN-Lagrange.csv")
SETS = {"GU": "A_GU", "GN": "A_GN", "BH": "A_BHH", "Bq": "B", "Bc": "B_clean",
        "LLa": "C_lagrange_0.02", "LLb": "C_lagrange_0.05", "LLc": "C_lagrange_0.10", "LLd": "C_lagrange_0.20", "LLe": "C_lagrange_0.40", "LLf": "C_lagrange_0.60",
        "BBa": "C_bhh_0.02", "BBb": "C_bhh_0.05", "BBc": "C_bhh_0.10", "BBd": "C_bhh_0.20", "BBe": "C_bhh_0.40", "BBf": "C_bhh_0.60",
        "FFa": "C_fig8_0.02", "FFb": "C_fig8_0.05", "FFc": "C_fig8_0.10", "FFd": "C_fig8_0.20", "FFe": "C_fig8_0.40", "FFf": "C_fig8_0.60"}
ROW = {"GU": "A. Network, Lagrange data, GU", "GN": "A. Network, Lagrange data, GN", "BH": "A. Network, BHH data, GU",
       "Bq": "B. Random, scale of A", "Bc": "B$'$. Random, no near-collision"}
for o, nm in (("LL", "Lagrange orbit"), ("BB", "BHH orbit"), ("FF", "Figure-eight orbit")):
    for s, lv in zip("abcdef", (2, 5, 10, 20, 40, 60)): ROW[o + s] = f"C. {nm} $+{lv}\\%$"
FAMS = ("Lagrange", "Euler", "Broucke", "figure-eight", "other")
FK = {"Lagrange": "L", "Euler": "E", "Broucke": "B", "figure-eight": "F", "other": "O", "not closed": "N"}
N = {}; LOG = []
def M(name, val):
    assert name.isalpha() and name not in N, name
    N[name] = str(val); return val
def log(*a):
    s = " ".join(str(x) for x in a); LOG.append(s); print(s)
def p1(x): return f"{100 * x:.1f}"
def sci(x):
    m, e = f"{x:.1e}".split("e"); return f"{m}\\times10^{{{int(e)}}}"
def sci_up(x):
    """like sci, with the mantissa rounded up: for a number that the text gives as an upper bound (p <= ...)"""
    e = int(np.floor(np.log10(x))); m = np.ceil(x / 10.0 ** e * 10 - 1e-9) / 10
    if m >= 10: m, e = 1.0, e + 1
    return f"{m:.1f}\\times10^{{{e}}}"
def pval(p): return f"{p:.2f}" if p >= 0.095 else (f"{p:.3f}" if p >= 0.001 else sci(p))
def med_iqr(x):
    x = np.asarray(x, float); return f"{100 * np.median(x):.1f} ({100 * np.quantile(x, .25):.1f}--{100 * np.quantile(x, .75):.1f})" if len(x) else "---"
def load(name):
    f = os.path.join(RES, f"orbits_{name}.csv")
    return pd.read_csv(f) if os.path.exists(f) else None
def spath(name): return os.path.join(HERE, "states", name + ".csv")
def ids(s):
    """'A7 (5), A5 (3); unmatched T*: 9.352, 12.097 (5)' for a set of closed non-homographic orbits."""
    m = s[s.id != "unmatched"].id.value_counts(); out = ", ".join(f"{k} ({v})" for k, v in m.items())
    u = s[s.id == "unmatched"].T_star.round(3).value_counts().sort_index()
    if len(u): out += ("; " if out else "") + "unmatched $T^*$: " + ", ".join(f"{t:.3f}" + (f" ({c})" if c > 1 else "") for t, c in u.items())
    return (out or "---").replace("two-ovals", "two ovals")
EIGHT_A, EIGHT_B = co.EIGHTS          # the figure-eight choreography and Simo's figure-eight (entries V.1.A, V.1.B of the catalogue)
D = {k: load(v) for k, v in SETS.items()}

# ------------------------------------------------------------------ 1. training orbits and observations
log("=" * 100); log("1. TRAINING ORBITS AND OBSERVATIONS")
OBS = {}
for key, name in (("Lag", "lagrange"), ("Bhh", "bhh")):
    z = bp.training_orbit(name); E, Lz = bp.energy_L(z)
    t_obs, y_true, y_obs, noise, y0, endT = ob.observations(name)
    T = (6 * np.pi / 2 ** 1.5) / abs(E) ** 1.5 if key == "Lag" else 1.0
    Ts = T * abs(E) ** 1.5; Ls = Lz * abs(E) ** .5
    if key == "Lag":
        e = np.sqrt(1 - (abs(Ls) / (3 / np.sqrt(2))) ** 2); M("LagEcc", f"{e:.3f}"); M("LagWindowFrac", f"{endT / T:.2f}")
    M(key + "E", f"{E:.4f}"); M(key + "Lz", f"{Lz:.4f}"); M(key + "Ls", f"{Ls:+.4f}"); M(key + "T", f"{T:.4f}"); M(key + "Ts", f"{Ts:.6f}")
    nrms = np.sqrt(np.mean(noise ** 2)); M(key + "Noise", f"{nrms:.4f}")
    OBS[key] = dict(t=t_obs, y=y_obs, noise=nrms, Lz=Lz)
    M(key + "Clos", sci(np.linalg.norm(bp.SHOOT_REF(np.r_[z, T]))))
    log(f"{name}: E={E:.6f} Lz={Lz:.6f} L*={Ls:+.6f} T={T:.6f} T*={Ts:.6f} closure(1e-13)={np.linalg.norm(bp.SHOOT_REF(np.r_[z, T])):.1e} window/T={endT / T:.4f} "
        f"noise RMS={nrms:.5f} t_obs in [{t_obs.min():.3f},{t_obs.max():.3f}]")
z = bp.training_orbit("fig8"); E, Lz = bp.energy_L(z); M("FigE", f"{E:.4f}"); M("FigTs", f"{abs(E) ** 1.5:.4f}")
log(f"fig8: E={E:.6f} T*={abs(E) ** 1.5:.6f} closure at T=1: {np.linalg.norm(bp.SHOOT_REF(np.r_[z, 1.0])):.1e}")
# the BHH training orbit is the refined solution of seed 15 of the GU ensemble in the released table (same numbers, scaled to T = 1)
g15 = ri.released("GU", REPO); g15 = g15[g15.seed == 15].iloc[0]; z15 = bp.from_notebook_order(json.loads(g15.ic_refined)); s15 = float(g15.T_refined) ** (1 / 3)
BHH_FROM_GU15 = bool(np.abs(bp.com_centre(np.r_[z15[:6] / s15 ** 2, z15[6:] * s15]) - bp.training_orbit("bhh")).max() < 1e-15) and g15.family == "B"
log(f"BHH training orbit = refined solution of GU seed 15 of the released table (family {g15.family}, T = {g15.T_refined}, rel_norm {g15.rel_norm}), scaled to T = 1: {BHH_FROM_GU15}")
# the trainable parameter C of Section 3.3: value printed at the end of the run of the supplementary material (released notebook)
C_ = ri.trainable_C(REPO); M("CFinal", f"{C_:.2f}"); M("CFourth", sci(C_ ** 4)); log(f"trainable C at the end of the released run: {C_!r}; C^4 = {C_ ** 4:.3e}")

# ------------------------------------------------------------------ 2. ensembles: families, data fit
log("=" * 100); log("2. ENSEMBLES (family = family of the orbit kept by the protocol)")
ST = {}
def mid_body(raw):
    a = np.array(raw, float).reshape(3, 4); r = a[:, :2]
    return int(np.argmin([np.linalg.norm(r[m] - (r[(m + 1) % 3] + r[(m + 2) % 3]) / 2) for m in range(3)])) + 1
for key in ("GU", "GN", "BH"):
    st = ri.table(key, REPO); o = OBS["Bhh" if key == "BH" else "Lag"]
    st["rmse"] = np.sqrt(st.LDATA / 6); st["label"] = ("BHH" if key == "BH" else key) + ":" + st.seed.astype(str)
    d = D[key].merge(st[["label", "seed", "train_loss", "LPDE", "LDATA", "rmse", "ic_pinn_raw", "family", "rel_norm", "T_star"]].rename(
        columns={"family": "orig_family", "rel_norm": "orig_rel", "T_star": "orig_Ts"}), on="label"); assert len(d) == 100
    d["mid"] = [mid_body(json.loads(r)) for r in d.ic_pinn_raw]          # middle body of the network state
    # middle body of the kept Euler orbit: the body that rests at the centre of mass
    d["mid_orbit"] = [int(np.argmin(np.linalg.norm(np.array(json.loads(z))[:6].reshape(3, 2), axis=1))) + 1 if f == "Euler" else 0 for z, f in zip(d.z_orbit, d.family)]
    c = d[d.closed == 1]; M(key + "Closed", len(c)); M(key + "NotClosed", 100 - len(c))
    M(key + "RefAll", p1(c.refine.median())); M(key + "WFive", int((c.refine < .05).sum())); M(key + "WTen", int((c.refine < .10).sum()))
    sh = d[d.closed_shooting == 1]
    M(key + "ShClosed", len(sh)); M(key + "ShWFive", int((sh.refine_shooting < .05).sum())); M(key + "ShWTen", int((sh.refine_shooting < .10).sum())); M(key + "ShRefAll", p1(sh.refine_shooting.median()))
    for fam in ("Lagrange", "Euler", "Broucke", "figure-eight", "other"): M(key + "ShF" + FK[fam], int((sh.family_shooting == fam).sum()))
    M(key + "ShFN", 100 - len(sh))
    M(key + "LrMed", sci(d.LPDE.median())); M(key + "LdMed", f"{d.LDATA.median():.3f}")
    M(key + "RatMin", f"{np.floor(10 * d.rmse.min() / o['noise']) / 10:.1f}"); M(key + "RmseMin", f"{d.rmse.min():.3f}")
    log(f"{key}: closed {len(c)}; refine median {100 * c.refine.median():.2f}%; <5%: {(c.refine < .05).sum()}, <10%: {(c.refine < .10).sum()}; "
        f"RMSE min {d.rmse.min():.4f} = {d.rmse.min() / o['noise']:.2f} x noise; L_r median {d.LPDE.median():.2e}; L_d median {d.LDATA.median():.3f}")
    rats = []
    for fam in ("Lagrange", "Euler", "Broucke", "figure-eight", "other", "not closed"):
        s = d[d.family == fam]; k = FK[fam]; M(key + "F" + k, len(s))
        M(key + "Rat" + k, f"{s.rmse.mean() / o['noise']:.1f}" if len(s) else "---"); M(key + "Loss" + k, f"{s.train_loss.mean():.3f}" if len(s) else "---")
        M(key + "Rmse" + k, f"{s.rmse.mean():.2f}" if len(s) else "---"); M(key + "RmseRange" + k, f"{s.rmse.min():.2f}--{s.rmse.max():.2f}" if len(s) else "---")
        if fam != "not closed":
            M(key + "Ref" + k, med_iqr(s.refine)); M(key + "RefMed" + k, p1(s.refine.median()) if len(s) else "---")
            M(key + "RefLo" + k, p1(s.refine.min()) if len(s) else "---"); M(key + "RefHi" + k, p1(s.refine.max()) if len(s) else "---")
            M(key + "Ten" + k, int((s.refine < .10).sum()))
        if len(s) and fam != "not closed": rats.append(s.rmse.mean() / o["noise"])
        log(f"   {fam:12s} n={len(s):3d} refine {med_iqr(s.refine) if fam != 'not closed' else '---':22s} RMSE mean {s.rmse.mean() if len(s) else np.nan:.3f} "
            f"({s.rmse.min() if len(s) else np.nan:.3f}-{s.rmse.max() if len(s) else np.nan:.3f}) = {s.rmse.mean() / o['noise'] if len(s) else np.nan:.2f} x noise; loss {s.train_loss.mean() if len(s) else np.nan:.3f}")
    M(key + "RatLo", f"{min(rats):.1f}"); M(key + "RatHi", f"{max(rats):.1f}")
    L = d[d.family == "Lagrange"]; Eu = d[d.family == "Euler"]
    eL = np.sqrt(np.clip(1 - (L.L_star.abs() / (3 / np.sqrt(2))) ** 2, 0, None)); eE = np.sqrt(np.clip(1 - (Eu.L_star.abs() / 2.5) ** 2, 0, None))
    nL = L.refine < .10; nE = Eu.refine < .10          # the descriptive ranges of the text refer to the orbits within 10% of their state
    M(key + "LeLo", f"{eL[nL].min():.2f}"); M(key + "LeHi", f"{eL[nL].max():.2f}"); M(key + "LLsLo", f"{L.L_star.abs()[nL].min():.2f}"); M(key + "LLsHi", f"{L.L_star.abs()[nL].max():.2f}")
    M(key + "EeHi", f"{eE[nE].max():.2f}"); M(key + "ELsLo", f"{Eu.L_star.abs()[nE].min():.2f}"); M(key + "ELsHi", f"{Eu.L_star.abs()[nE].max():.2f}")
    M(key + "LeHiAll", f"{eL.max():.2f}"); M(key + "EeHiAll", f"{eE.max():.2f}"); M(key + "LLsLoAll", f"{L.L_star.abs().min():.2f}"); M(key + "ELsLoAll", f"{Eu.L_star.abs().min():.2f}")
    M(key + "FarL", int((~nL).sum())); M(key + "FarE", int((~nE).sum())); M(key + "LeAboveData", int((eL[nL] > 0.76).sum()))
    log(f"   Lagrange orbits within 10%: {nL.sum()} (e {eL[nL].min():.3f}-{eL[nL].max():.3f}); farther: {(~nL).sum()} (e up to {eL.max():.3f}) | Euler within 10%: {nE.sum()} (e <= {eE[nE].max():.3f}); farther: {(~nE).sum()} (e up to {eE.max():.3f})")
    M(key + "EMidTwo", int((Eu.mid_orbit == 2).sum())); M(key + "ETenMidTwo", int((Eu.mid_orbit[nE] == 2).sum())); M(key + "GeomL", sci(L.geom.max())); M(key + "GeomE", sci(max(Eu.geom.max(), 1e-16)))
    assert (Eu.mid_orbit[nE] == Eu.mid[nE]).all()          # for the Euler outcomes within 10% the middle body of the orbit is that of the network state
    M(key + "Rest", int((~d.family.isin(["Lagrange", "Euler", "Broucke"])).sum()))
    B = d[d.family == "Broucke"]; O = d[d.family.isin(["other", "figure-eight"])]
    M(key + "Bids", ids(B)); M(key + "Oids", ids(O)); M(key + "Cross", int((c.family != ("Broucke" if key == "BH" else "Lagrange")).sum()))
    log(f"   Lagrange orbits: |L*| {L.L_star.abs().min():.3f}-{L.L_star.abs().max():.3f} (e {eL.min():.3f}-{eL.max():.3f}); max equilateral measure {L.geom.max():.1e}")
    log(f"   Euler orbits: |L*| {Eu.L_star.abs().min():.3f}-{Eu.L_star.abs().max():.3f} (e <= {eE.max():.3f}); max collinearity measure {Eu.geom.max():.1e}; "
        f"middle body of the kept orbit: {dict(Eu.mid_orbit.value_counts())} (within 10%: {dict(Eu.mid_orbit[nE].value_counts())})")
    log(f"   Broucke: {ids(B)} | other: {ids(O)}")
    log("   original family label (statistics.csv) vs family of the kept orbit:"); log(pd.crosstab(d.orig_family, d.family).to_string())
    log("   family returned by shooting alone (rows) vs family of the kept orbit (columns):"); log(pd.crosstab(d.family_shooting.fillna("not closed"), d.family).to_string())
    # states near an Euler / Lagrange orbit (closed form, within 10%) and what shooting alone returned for them
    for fam, k in (("Euler", "E"), ("Lagrange", "L")):
        near = d[(d.family == fam) & (d.refine < .10)]; hit = near[near.family_shooting == fam]; miss = near[near.family_shooting != fam]
        M(key + "Near" + k, len(near)); M(key + "NearHit" + k, len(hit)); M(key + "NearMiss" + k, len(miss))
        both = d[(d.family == fam) & (d.family_shooting == fam)]; M(key + "Ratio" + k, f"{(both.refine_shooting / both.refine).median():.1f}" if len(both) else "---")
        log(f"   within 10% of a {fam} orbit (closed form): {len(near)}; shooting alone returns a {fam} orbit for {len(hit)} of them; for the other {len(miss)} it returns "
            f"{miss.family_shooting.fillna('nothing').value_counts().to_dict()} at {[round(100 * x, 1) for x in miss.refine_shooting.dropna()]}% (closed form: {[round(100 * x, 1) for x in miss.refine]}%); "
            f"median ratio shooting / closed-form distance where both give {fam}: {N[key + 'Ratio' + k]}")
    ST[key] = d
M("EulerAll", sum(int(N[k + "FE"]) for k in ("GU", "GN", "BH"))); M("EulerMidTwo", sum(int(N[k + "EMidTwo"]) for k in ("GU", "GN", "BH")))
M("EulerTenAll", sum(int(N[k + "TenE"]) for k in ("GU", "GN", "BH"))); M("EulerTenMidTwo", sum(int(N[k + "ETenMidTwo"]) for k in ("GU", "GN", "BH")))
netE = pd.concat([ST[k] for k in ST]); nearE = netE[(netE.family == "Euler") & (netE.refine < .10)]; missE = nearE[nearE.family_shooting != "Euler"]
M("EulerNearAll", len(nearE)); M("EulerNearHit", int((nearE.family_shooting == "Euler").sum())); M("EulerNearMiss", len(missE))
M("EulerMissCfLo", p1(missE.refine.min())); M("EulerMissCfHi", p1(missE.refine.max()))
ms = missE.refine_shooting.dropna(); M("EulerMissShLo", p1(ms.min())); M("EulerMissShHi", p1(ms.max())); M("EulerMissShNone", int(missE.refine_shooting.isna().sum()))
nearL = netE[(netE.family == "Lagrange") & (netE.refine < .10)]; M("LagNearAll", len(nearL)); M("LagNearHit", int((nearL.family_shooting == "Lagrange").sum()))
bothL = netE[(netE.family == "Lagrange") & (netE.family_shooting == "Lagrange")]; bothE = netE[(netE.family == "Euler") & (netE.family_shooting == "Euler")]
M("LagRatioMed", f"{(bothL.refine_shooting / bothL.refine).median():.1f}"); M("EulerRatioMed", f"{(bothE.refine_shooting / bothE.refine).median():.1f}")
M("CfChanged", int(((netE.family != netE.family_shooting.fillna("not closed"))).sum()))
log(f"three ensembles: within 10% of an Euler orbit {len(nearE)} states, shooting alone returns Euler for {N['EulerNearHit']}; missed {len(missE)}: closed-form distance {N['EulerMissCfLo']}-{N['EulerMissCfHi']}%, "
    f"shooting kept another orbit at {N['EulerMissShLo']}-{N['EulerMissShHi']}% ({N['EulerMissShNone']} not closed); within 10% of a Lagrange orbit {len(nearL)}, shooting Lagrange for {N['LagNearHit']}; "
    f"median ratio shooting/closed-form distance: Lagrange {N['LagRatioMed']}, Euler {N['EulerRatioMed']}; family differs from shooting-only for {N['CfChanged']} of 300 states")
M("AllWTenLo", min(int(N[k + "WTen"]) for k in ST)); M("AllWTenHi", max(int(N[k + "WTen"]) for k in ST)); M("AllClosedLo", min(int(N[k + "Closed"]) for k in ST)); M("AllClosedHi", max(int(N[k + "Closed"]) for k in ST))
bl = pd.concat([ST[k][ST[k].family == "Broucke"] for k in ("GU", "GN")]).refine; M("LagBroRefLo", p1(bl.min())); M("LagBroRefHi", p1(bl.max()))
M("GeomLMax", sci(max(ST[k][ST[k].family == "Lagrange"].geom.max() for k in ST))); M("GeomEMax", sci(max(ST[k][ST[k].family == "Euler"].geom.max() for k in ST)))
M("AllRatLo", f"{min(float(N[k + 'RatLo']) for k in ST):.1f}"); M("AllRatHi", f"{max(float(N[k + 'RatHi']) for k in ST):.1f}")
ncr = [float(N[k + "RatN"]) for k in ST if N[k + "RatN"] != "---"]; M("NCRatLo", f"{min(ncr):.1f}"); M("NCRatHi", f"{max(ncr):.1f}")
log(f"family-mean misfit / noise over the families of the three ensembles: {N['AllRatLo']}-{N['AllRatHi']}; seeds that do not close: {N['NCRatLo']}-{N['NCRatHi']}")
dd = ST["BH"]; dc = dd[(dd.closed == 1) & (np.abs(dd.T_star - 14.652) < 5e-3)]; a7 = pd.concat([ST[k][ST[k].id == "A7"] for k in ST])
if len(dc):
    half = [np.linalg.norm(fast_flow.flow(np.array(json.loads(r.z_orbit)), r["T"] / 2, 1e-11, 1e-13)[0] - np.array(json.loads(r.z_orbit))) for _, r in dc.iterrows()]
    M("DblN", len(dc)); M("DblTs", f"{dc.T_star.mean():.4f}"); M("DblLs", f"{dc.L_star.abs().mean():.4f}"); M("DblHalf", f"{np.floor(10 * min(half)) / 10:.1f}"); M("AsevenTs", f"{a7.T_star.mean():.4f}"); M("AsevenLs", f"{a7.L_star.abs().mean():.4f}")
    M("AsevenTwice", f"{2 * a7.T_star.mean():.4f}"); log(f"BH: T*={dc.T_star.mean():.5f} |L*|={dc.L_star.abs().mean():.5f} (n={len(dc)}); closure at T/2: {min(half):.2f}-{max(half):.2f}; A7: T*={a7.T_star.mean():.5f} |L*|={a7.L_star.abs().mean():.5f}")
M("LagRatMin", f"{min(float(N['GURatMin']), float(N['GNRatMin'])):.1f}")
M("LagLeLo", f"{min(float(N['GULeLo']), float(N['GNLeLo'])):.2f}"); M("LagLeHi", f"{max(float(N['GULeHi']), float(N['GNLeHi'])):.2f}")
a6 = ST["BH"][ST["BH"].id == "A6"]; M("BHAsix", len(a6)); M("BHAsixOpp", int((a6.L_star < 0).sum())); M("BHAsixLo", p1(a6.refine.min())); M("BHAsixHi", p1(a6.refine.max()))
log(f"BH: data orbit A6 kept for {len(a6)} seeds (refine {100 * a6.refine.min():.1f}-{100 * a6.refine.max():.1f}%), opposite sense of rotation in {(a6.L_star < 0).sum()}")
d = ST["GU"]; g6 = d[d.id == "A6"]; M("GUAsix", len(g6)); M("GUAsixRef", p1(g6.refine.min()) if len(g6) else "---"); M("GUAsixRefMax", p1(g6.refine.max()) if len(g6) else "---")
n6 = ST["GN"][ST["GN"].id == "A6"]; l6 = pd.concat([g6.assign(ens="GU"), n6.assign(ens="GN")]); M("GNAsix", len(n6)); M("LagAsix", len(l6)); M("LagAsixLo", p1(l6.refine.min())); M("LagAsixHi", p1(l6.refine.max()))
log("Lagrange data: A6 kept for " + ", ".join(f"{r.ens}:{int(r.seed)} ({100 * r.refine:.1f}%)" for r in l6.itertuples()))
r66 = ST["GN"][ST["GN"].seed == 66].iloc[0]
M("SixSixOrig", str(r66.orig_rel).replace("%", "").strip()); M("SixSixId", r66.id); M("SixSixRef", p1(r66.refine)); M("SixSixOrigTs", f"{r66.orig_Ts:.6f}")
st66 = ri.table("GN", REPO); s66 = st66[st66.seed == 66].iloc[0]
zp66 = bp.from_notebook_order(json.loads(s66.ic_pinn_com)); zf66 = bp.com_centre(bp.from_notebook_order(json.loads(s66.ic_refined))); n66 = symdist.nearest_point(zf66, float(s66.T_refined), zp66)
M("SixSixFe", p1(n66["dist"])); M("SixSixFeScale", f"{n66['lam']:.2f}"); assert abs(100 * np.linalg.norm(zf66 - zp66) / np.linalg.norm(zp66) - float(N["SixSixOrig"])) < 0.01
M("SixSixSolver", p1(r66.refine_solver) if r66.source == "shooting" else "---")
E66, L66 = bp.energy_L(zf66); Ts66 = float(s66.T_refined) * abs(E66) ** 1.5; CAT = {c[0]: c for c in co.CATALOGUE}; TsA, TsB = CAT[EIGHT_A][1], CAT[EIGHT_B][1]
M("SixSixTsEight", f"{Ts66:.8f}"); M("EightATs", f"{TsA:.8f}"); M("EightBTs", f"{TsB:.8f}"); M("SixSixDiffB", sci_up(abs(Ts66 - TsB))); M("SixSixDiffA", sci(abs(Ts66 - TsA)))
M("SixSixDefect", f"{100 * ce.defect(zf66, float(s66.T_refined)):.0f}"); M("SixSixAtlasId", co.catalogue_id(Ts66, L66 * abs(E66) ** .5))
zA, TA, _ = ce.converge(ce.collinear(0.3471128135672417, 0.532726851767674), 6.3250); EA, LA = bp.energy_L(zA); dA = ce.defect(zA, TA)          # the choreography, from the initial conditions of Suvakov (check_eights.py, step 1)
assert abs(TA * abs(EA) ** 1.5 - TsA) < 1e-8 and dA < 1e-8, (TA * abs(EA) ** 1.5, dA)
log(f"GN seed 66, refined orbit of the submission: T* = {Ts66:.10f}, L* = {L66 * abs(E66) ** .5:+.1e}: entry {N['SixSixAtlasId']} of the catalogue (T* - {EIGHT_B} = {Ts66 - TsB:+.1e}; T* - {EIGHT_A} = {Ts66 - TsA:+.1e}); "
    f"choreography defect {100 * ce.defect(zf66, float(s66.T_refined)):.2f}% of the norm (the choreography re-converged from published initial conditions: T* = {TA * abs(EA) ** 1.5:.10f}, defect {dA:.1e})")
log(f"GN seed 66: figure-eight of the submission T*={r66.orig_Ts:.7f}: {r66.orig_rel} to the initial condition returned by the solver, {100 * n66['dist']:.2f}% to the orbit (scale {n66['lam']:.3f}); "
    f"protocol keeps {r66.id} at {100 * r66.refine:.1f}% (to its returned initial condition: {N['SixSixSolver']}%)")
# GN seed 17: trained on 27 Nov 2026 (repository_inputs.py); in the released table its row repeats that of seed 16
r17 = ST["GN"][ST["GN"].seed == 17].iloc[0]; rel17 = ri.released("GN", REPO).set_index("seed"); assert r17.closed == 1 and rel17.loc[17].ic_pinn_com == rel17.loc[16].ic_pinn_com
M("SeventeenFam", {"Broucke": "BHH-like"}.get(r17.family, r17.family)); M("SeventeenRef", p1(r17.refine)); M("SeventeenLoss", f"{r17.train_loss:.3f}")
log(f"GN seed 17 (network trained on 27 Nov 2026; the released row repeats seed 16): train loss {r17.train_loss:.3f}; protocol keeps {r17.id} at {100 * r17.refine:.2f}%; shooting alone: {r17.id_shooting} at {100 * r17.refine_shooting:.2f}%")
# seeds trained further in the submission: those listed after seed 100 in the released full tables (answer of N. Kollias, 27 Nov 2026)
FURTHER = {}
for key in ("GU", "GN", "BH"):
    fu = ri.full(key, REPO); i100 = int(np.flatnonzero(fu.seed.values == 100)[0]); FURTHER[key] = sorted(set(int(x) for x in fu.seed.iloc[i100 + 1:]))
    d = ST[key]; a = d[d.seed.isin(FURTHER[key])]; b = d[~d.seed.isin(FURTHER[key])]; w = lambda x: int(((x.closed == 1) & (x.refine < .10)).sum())
    M(key + "Further", len(a)); M(key + "FurtherWTen", w(a)); M(key + "FurtherNC", int((a.closed != 1).sum())); M(key + "RestN", len(b)); M(key + "RestWTen", w(b))
    log(f"{key}: {len(a)} seeds listed after seed 100 in the released full table {FURTHER[key]}: orbit kept within 10% for {w(a)} (not closed {N[key + 'FurtherNC']}); the other {len(b)} seeds: {w(b)}")
# seeds named by the referee (M3)
for key, sd in (("GU", 3), ("GN", 47), ("GN", 44)):
    r = ST[key][ST[key].seed == sd].iloc[0]; log(f"   {key} seed {sd}: original T*={r.orig_Ts:.4f} ({r.orig_rel}); protocol: {r.family} {r.id if r.closed else ''} {100 * r.refine if r.closed else np.nan:.1f}%")
r = ST["GU"][ST["GU"].seed == 3].iloc[0]; assert r.closed == 1; M("DcGUThreeId", r.id); M("DcGUThreeRef", p1(r.refine)); M("DcGUThreeOrigTs", f"{r.orig_Ts:.3f}")
for sd, tag in ((47, "DcGNa"), (44, "DcGNb")):     # the letter states what happens to these two states
    r = ST["GN"][ST["GN"].seed == sd].iloc[0]; M(tag + "ShClosed", int(r.closed_shooting)); M(tag + "Closed", int(r.closed)); M(tag + "Id", r.id if r.closed else "---"); M(tag + "Ref", p1(r.refine) if r.closed else "---")
    assert r.closed_shooting == 0
# Figure 6(f) of the submission (M4): the three refinement rows of BHH seed 50 in the released full table
fb = ri.full("BHH", REPO); r50 = fb[fb.seed == 50].reset_index(drop=True); assert len(r50) == 3
for tag, k in (("Lab", 0), ("Pic", 1)):
    zz = bp.com_centre(bp.from_notebook_order(json.loads(r50.ic_refined[k]))); TT = float(r50.T_refined[k]); EE, LL = bp.energy_L(zz)
    M("SixF" + tag + "T", f"{TT:.5f}"); M("SixF" + tag + "Ts", f"{TT * abs(EE) ** 1.5:.5f}"); M("SixF" + tag + "Ls", f"{abs(LL) * abs(EE) ** .5:.5f}"); M("SixF" + tag + "Rel", str(r50.rel_norm[k]).replace("%", ""))
    log(f"   BHH seed 50, refinement row {k} of the released full table: T={TT:.5f} T*={TT * abs(EE) ** 1.5:.5f} |L*|={abs(LL) * abs(EE) ** .5:.5f} rel={r50.rel_norm[k]}")
r7 = ri.table("BHH", REPO); r7 = r7[r7.seed == 7].iloc[0]; M("SixBT", f"{float(r7.T_refined):.5f}"); M("SixBTs", f"{float(r7.T_star):.5f}"); log(f"   BHH seed 7 (statistics): T={float(r7.T_refined):.5f} T*={float(r7.T_star):.5f} rel={r7.rel_norm}")

# ------------------------------------------------------------------ 3. tests of independence
log("=" * 100); log("3. TESTS")
def cat4(s): return s.map(lambda f: f if f in ("Lagrange", "Euler", "Broucke") else "rest")
def chi(a, b, tag):
    cats = ["Lagrange", "Euler", "Broucke", "rest"]; A = cat4(ST[a].set_index("seed").family); B = cat4(ST[b].set_index("seed").family)
    x = np.array([[int((A == c).sum()) for c in cats], [int((B == c).sum()) for c in cats]]); c2, p, dof, ex = chi2_contingency(x); V = np.sqrt(c2 / x.sum())
    same = int((A == B.loc[A.index]).sum()); pa = A.value_counts(normalize=True); pb = B.value_counts(normalize=True); expd = sum(pa.get(c, 0) * pb.get(c, 0) for c in cats)
    out_ = int(((A == "Lagrange") & (B.loc[A.index] != "Lagrange")).sum()); in_ = int(((A != "Lagrange") & (B.loc[A.index] == "Lagrange")).sum()); pm = binomtest(out_, out_ + in_).pvalue
    for nm, v in (("Chi", f"{c2:.2f}"), ("P", pval(p)), ("V", f"{V:.3f}"), ("MinExp", f"{ex.min():.1f}"), ("Same", same), ("SameExp", f"{100 * expd:.0f}"), ("Lout", out_), ("Lin", in_), ("McN", pval(pm))): M(tag + nm, v)
    log(f"chi2 {a} vs {b}: {x.tolist()} chi2={c2:.3f} dof={dof} p={p:.3g} V={V:.3f} min expected {ex.min():.1f}; paired: same {same}/100 (expected {100 * expd:.0f}%), L->other {out_}, other->L {in_}, McNemar p={pm:.3g}")
    with open(os.path.join(OUT, "gen", f"tab_chi_{tag.lower()}.tex"), "w") as fh:
        nm = {"GU": "Glorot Uniform", "GN": "Glorot Normal", "BH": "BHH data"} if tag == "TInit" else {"GU": "Lagrange data", "BH": "BHH data"}
        fh.write("\\begin{tabular}{lcccc}\n\\toprule\n& \\textbf{Lagrange} & \\textbf{Euler} & \\textbf{Broucke} & \\textbf{Rest} \\\\\n\\midrule\n\\emph{Observed counts} \\\\\n")
        for k_, row in ((a, x[0]), (b, x[1])): fh.write(f"\\quad {nm[k_]} & " + " & ".join(str(v) for v in row) + " \\\\\n")
        fh.write("\\midrule\n\\emph{Expected counts} \\\\\n\\quad (under $H_0$) & " + " & ".join(f"{v:.1f}" for v in ex[0]) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\n\\smallskip\n\\begin{minipage}{0.8\\textwidth}\\small\n")
        fh.write(f"$\\chi^2(3) = {c2:.2f}$, \\quad $p = {pval(p)}$, \\quad Cram\\'{{e}}r's $V = {V:.3f}$; minimum expected frequency ${ex.min():.1f}$ ($> 5$).\\\\\n")
        fh.write(f"Paired by seed: same family in ${same}$ of $100$; Lagrange$\\to$other ${out_}$, other$\\to$Lagrange ${in_}$ (McNemar exact $p = {pval(pm)}$).\n\\end{{minipage}}\n")
os.makedirs(os.path.join(OUT, "gen"), exist_ok=True)
chi("GU", "GN", "TInit"); chi("GU", "BH", "TData")
# robustness (not used in the text): the same two tests when a family is counted only if the kept orbit is within 20% / 10% of its state
for thr in (0.20, 0.10):
    for a, b in (("GU", "GN"), ("GU", "BH")):
        cats = ["Lagrange", "Euler", "Broucke", "rest"]
        A, B = [cat4(ST[k].family.where((ST[k].closed == 1) & (ST[k].refine < thr), "rest")) for k in (a, b)]
        x = np.array([[int((A == c).sum()) for c in cats], [int((B == c).sum()) for c in cats]]); c2, p_, dof, ex = chi2_contingency(x[:, x.sum(0) > 0])
        log(f"   robustness, families counted only within {int(100 * thr)}%: {a} vs {b}: {x.tolist()} chi2={c2:.2f} p={p_:.3g} (min expected {ex.min():.1f})")

# ------------------------------------------------------------------ 4. baseline
log("=" * 100); log("4. BASELINE (protocol applied to control states)")
for key in SETS:
    d = D[key]
    if d is None: log(f"{key}: MISSING results/orbits_{SETS[key]}.csv"); continue
    c = d[d.closed == 1]; sh = d[d.closed_shooting == 1]
    if key not in ("GU", "GN", "BH"):
        M(key + "Closed", len(c)); M(key + "WFive", int((c.refine < .05).sum())); M(key + "WTen", int((c.refine < .10).sum())); M(key + "RefAll", p1(c.refine.median()) if len(c) else "---")
        for fam in FAMS: M(key + "F" + FK[fam], int((c.family == fam).sum()))
        M(key + "ShClosed", len(sh)); M(key + "ShWFive", int((sh.refine_shooting < .05).sum())); M(key + "ShWTen", int((sh.refine_shooting < .10).sum())); M(key + "ShRefAll", p1(sh.refine_shooting.median()) if len(sh) else "---")
        for fam in FAMS: M(key + "ShF" + FK[fam], int((sh.family_shooting == fam).sum()))
    for fam in ("Lagrange", "Euler"): M(key + "Ten" + FK[fam] + "x", int(((c.family == fam) & (c.refine < .10)).sum()))     # within 10% of an Euler / Lagrange orbit (closed form)
    # what the shooting solver returns: Broucke-family and figure-eight closures (columns *_shooting)
    b = sh[sh.family_shooting == "Broucke"].assign(id=lambda x: x.id_shooting, T_star=lambda x: x.T_star_shooting, refine=lambda x: x.refine_shooting)
    M(key + "Bro", ids(b)); M(key + "BroLo", p1(b.refine.min()) if len(b) else "---"); M(key + "BroHi", p1(b.refine.max()) if len(b) else "---")
    M(key + "BroTen", int((b.refine < .10).sum())); M(key + "BroTwenty", int((b.refine < .20).sum()))
    f8 = sh[sh.family_shooting == "figure-eight"]; M(key + "FeightList", ", ".join(f"{100 * r:.1f}\\%" for r in sorted(f8.refine_shooting)) or "---")
    M(key + "ShFVa", int((f8.id_shooting == EIGHT_A).sum())); M(key + "ShFVb", int((f8.id_shooting == EIGHT_B).sum())); assert int(N[key + "ShFVa"]) + int(N[key + "ShFVb"]) == len(f8)
    M(key + "FeightAnd", " and ".join(f"{100 * r:.1f}\\%" for r in sorted(f8.refine_shooting)) if len(f8) == 2 else "---")
    for idn in ("A6", "A7", "A5"):
        s_ = sh[sh.id_shooting == idn]; M(key + "Id" + {"A6": "Asix", "A7": "Aseven", "A5": "Afive"}[idn], len(s_))
    s6 = sh[sh.id_shooting == "A6"]; M(key + "AsixTen", int((s6.refine_shooting < .10).sum())); M(key + "AsixFive", int((s6.refine_shooting < .05).sum())); M(key + "AsixMin", p1(s6.refine_shooting.min()) if len(s6) else "---")
    log(f"{key:4s} {SETS[key]:16s} SHOOTING closed {len(sh):3d} | L/E/Broucke/fig8/other {'/'.join(str(int((sh.family_shooting == f).sum())) for f in FAMS)} | median {100 * sh.refine_shooting.median() if len(sh) else np.nan:6.1f}% | "
        f"<5%: {(sh.refine_shooting < .05).sum():3d} <10%: {(sh.refine_shooting < .10).sum():3d} || NEAREST ORBIT with an orbit {len(c):3d} | {'/'.join(str(int((c.family == f).sum())) for f in FAMS)} | median {100 * c.refine.median() if len(c) else np.nan:6.1f}% | "
        f"<5%: {(c.refine < .05).sum():3d} <10%: {(c.refine < .10).sum():3d} (Lagrange {N[key + 'TenLx']}, Euler {N[key + 'TenEx']}) | Broucke by shooting: {ids(b)} [{N[key + 'BroLo']}-{N[key + 'BroHi']}%] | fig8 at {N[key + 'FeightList']} | A6: {len(s6)}")
def fish(a, b): return fisher_exact([[a, 100 - a], [b, 100 - b]])[1]
ps = [fish(int(N[a + "WTen"]), int(N[b + "WTen"])) for a in ("GU", "GN", "BH") for b in ("Bq", "Bc")]; M("FisherRandMax", sci_up(max(ps))); log(f"Fisher (<10%) network vs random: largest p {max(ps):.3e}")
for a in ("GU", "GN"):
    M(a + "BroVsBc", pval(fish(int(N[a + "ShFB"]), int(N["BcShFB"])))); M(a + "BroTwentyVsBc", pval(fish(int(N[a + "BroTwenty"]), int(N["BcBroTwenty"]))))
    log(f"Broucke closures by shooting {a} vs B': {N[a + 'ShFB']} vs {N['BcShFB']} (Fisher p={N[a + 'BroVsBc']}); with refine <20%: {N[a + 'BroTwenty']} vs {N['BcBroTwenty']} (p={N[a + 'BroTwentyVsBc']}); <10%: {N[a + 'BroTen']} vs {N['BcBroTen']}")
if D["BBa"] is not None:
    for b in ("BBa", "BBb", "BBc"): M("BHvs" + b, pval(fish(int(N["BHShWTen"]), int(N[b + "ShWTen"])))); log(f"Fisher (shooting alone, <10%) BH {N['BHShWTen']} vs {b} {N[b + 'ShWTen']}: p={N['BHvs' + b]}")
    M("BBNearEL", sum(int(N[k + "TenLx"]) + int(N[k + "TenEx"]) for k in SETS if k.startswith("BB") and D[k] is not None))
ctrl = [k for k in SETS if k not in ("GU", "GN", "BH") and D[k] is not None]
M("CtrlStates", 100 * len(ctrl)); M("CtrlNonLag", 100 * len([k for k in ctrl if not k.startswith("LL")]))
def shbro(keys): return pd.concat([D[k][D[k].family_shooting == "Broucke"] for k in keys]).refine_shooting
ff = [k for k in ctrl if k.startswith("FF")]; allb = shbro(ff)
M("FFBroAll", len(allb)); M("FFBroMin", p1(allb.min())); M("FFStates", 100 * len(ff)); log(f"perturbed figure-eight orbit ({100 * len(ff)} states): Broucke closures by shooting {len(allb)}, smallest refinement distance {100 * allb.min():.1f}%")
ll = [k for k in ctrl if k.startswith("LL")]; lb = shbro(ll)
M("LLBroAll", len(lb)); M("LLBroMin", p1(lb.min())); M("LLStates", 100 * len(ll)); log(f"perturbed Lagrange orbit ({100 * len(ll)} states): Broucke closures by shooting {len(lb)}, smallest refinement distance {100 * lb.min():.1f}%")
M("CtrlEuler", sum(int(N[k + "ShFE"]) for k in ctrl)); M("CtrlLagNonLag", sum(int(N[k + "ShFL"]) for k in ctrl if not k.startswith("LL")))
nonlag = [k for k in ctrl if not k.startswith("LL")]
M("CtrlEulerTen", sum(int(N[k + "TenEx"]) for k in ctrl)); M("CtrlLagNonLagTen", sum(int(N[k + "TenLx"]) for k in nonlag))
allc = pd.concat([D[k] for k in ctrl]); M("CtrlEulerMin", p1(allc.d_euler.min())); M("CtrlEulerFar", int((allc.family == "Euler").sum()))
log(f"control states {100 * len(ctrl)}: Euler returned by the solver {N['CtrlEuler']}; Lagrange returned by the solver from non-Lagrange controls {N['CtrlLagNonLag']}; "
    f"within 10% of an Euler orbit (closed form) {N['CtrlEulerTen']} (smallest Euler distance of any control state {N['CtrlEulerMin']}%; nearest orbit is Euler for {N['CtrlEulerFar']}); "
    f"non-Lagrange controls within 10% of a Lagrange orbit {N['CtrlLagNonLagTen']}")
fe = load("A_fig8data")
if fe is not None:
    # the run reported in the paper: the released notebook (06-Cross-family, network seed 22), state as printed there (full precision), moved to the centre of mass
    fe = fe.set_index("label"); f = fe.loc["fig8data:nb"]; g = fe.loc["fig8data:table9"]
    zst = {r["label"]: np.array(ast.literal_eval(r["z0"]), float) for r in csv.DictReader(open(spath("A_fig8data")))}
    assert np.array_equal(zst["fig8data:nb"], bp.com_centre(ri.figure_eight_state(REPO))), "states/A_fig8data.csv does not hold the state printed in the notebook: run repository_inputs.py"
    M("FeId", f.id); M("FeRef", p1(f.refine)); M("FeTs", f"{f.T_star:.6f}"); M("FeLs", f"{f.L_star:+.4f}"); M("FeLsAbs", f"{abs(f.L_star):.4f}"); M("FeClos", sci(f.closure_ref)); M("FeT", f"{f['T']:.4f}"); M("FeE", f"{f.E:.4f}")
    M("FeSubId", g.id); M("FeSubRef", p1(g.refine)); M("FeSubTs", f"{g.T_star:.6f}")
    # the refinement made in the notebook itself (one least-squares run from T = 1.5): the orbit of its second figure
    zn, Tn = ri.figure_eight_refined(REPO); En, Ln = bp.energy_L(bp.com_centre(zn)); dn, idn = co.nearest_entry(Tn * abs(En) ** 1.5, Ln * abs(En) ** .5)
    M("FeLoss", f"{ri.figure_eight_loss(REPO):.2f}"); M("FeNbT", f"{Tn:.4f}"); M("FeNbId", idn if dn < co.TOL_ID else "unmatched"); M("FeNbSolver", p1(np.linalg.norm(bp.com_centre(zn) - zst["fig8data:nb"]) / np.linalg.norm(zst["fig8data:nb"])))
    log(f"figure-eight-data network state of the released notebook (06-Cross-family, seed 22; full precision): protocol keeps {f.id} at {100 * f.refine:.2f}%, T={f['T']:.6f} (k={int(f.k)}), T*={f.T_star:.6f}, L*={f.L_star:+.4f}, E={f.E:.4f}; "
        f"to the initial condition returned by the solver {100 * f.refine_solver:.2f}%")
    log(f"   refinement made in the notebook (one run, T_guess 1.5): T={Tn:.6f}, T*={Tn * abs(En) ** 1.5:.9f}, |L*|={abs(Ln) * abs(En) ** .5:.6f}: nearest catalogue entry {idn} at {dn:.1e}; its initial condition is {N['FeNbSolver']}% from the centred state")
    log(f"figure-eight-data network state printed in Table 9 of the submission (4 decimals, centred; another run, seed not recorded): protocol keeps {g.id} at {100 * g.refine:.2f}%, T={g['T']:.6f} (k={int(g.k)}), T*={g.T_star:.6f}, L*={g.L_star:+.4f}")
    rnd = shbro(("Bq", "Bc")); M("RandBroMin", p1(rnd.min()))
    log(f"smallest refinement distance of a Broucke-family orbit closed by shooting from random states (B, B'): {100 * rnd.min():.1f}%")

# ------------------------------------------------------------------ 5. epoch sweeps
log("=" * 100); log("5. EPOCH SWEEPS (protocol family per checkpoint)")
EPS = [20000, 40000, 60000, 80000, 160000]; SWF = ("Lagrange", "Euler", "Broucke", "other", "not closed")
for tag, name in (("SwL", "sweep_GN"), ("SwB", "sweep_BHH")):
    d = load(name); d["seed"] = d.label.str.split(":").str[1].astype(int); d["ep"] = d.label.str.split(":").str[2].astype(int)
    d["f"] = d.family.replace({"figure-eight": "other"}); M(tag + "Seeds", d.seed.nunique())
    tab = pd.crosstab(d.ep, d.f).reindex(columns=list(SWF), fill_value=0); piv = d.pivot(index="seed", columns="ep", values="f")
    log(name); log(tab.to_string()); log("   40k -> 160k:"); log(pd.crosstab(piv[40000], piv[160000]).to_string())
    for ep, nm in zip(EPS, "ABCDE"):
        for f_ in SWF: M(tag + nm + FK[f_], int(tab.loc[ep, f_]))
        cc = d[(d.ep == ep) & (d.closed == 1)]; M(tag + "Ref" + nm, p1(cc.refine.median()))
    for a in SWF:
        for b in SWF: M(tag + "Tr" + FK[a] + "to" + FK[b], int(((piv[40000] == a) & (piv[160000] == b)).sum()))
    for f_ in ("Lagrange", "Euler", "Broucke"):
        M(tag + FK[f_] + "min", int(tab[f_].min())); M(tag + FK[f_] + "max", int(tab[f_].max()))
        M(tag + FK[f_] + "range", str(int(tab[f_].min())) if tab[f_].min() == tab[f_].max() else f"{int(tab[f_].min())}--{int(tab[f_].max())}")
        late = tab.loc[EPS[1]:, f_]          # from the budget of the ensembles (4e4 epochs) on
        M(tag + FK[f_] + "late", str(int(late.min())) if late.min() == late.max() else f"{int(late.min())}--{int(late.max())}"); M(tag + FK[f_] + "lateSpan", int(late.max() - late.min()))
    med_ = [float(N[tag + "Ref" + nm]) for nm in "ABCDE"]; M(tag + "RefMin", f"{min(med_):.1f}"); M(tag + "RefMax", f"{max(med_):.1f}")
    M(tag + "BCross", int(tab.loc[40000, "Euler"] + tab.loc[40000, "Broucke"])); M(tag + "ECross", int(tab.loc[160000, "Euler"] + tab.loc[160000, "Broucke"]))
    leave = [s for s in piv.index if any(piv.loc[s, EPS[i]] == "Lagrange" and piv.loc[s, EPS[j]] != "Lagrange" for i in range(5) for j in range(i + 1, 5))]
    M(tag + "LLeave", len(leave)); M(tag + "Same", int((piv.nunique(axis=1) == 1).sum()))
    f8 = d[d.family == "figure-eight"]; M(tag + "Feight", len(f8)); M(tag + "FeightSeeds", f8.seed.nunique()); M(tag + "FeightVb", int((f8.id == EIGHT_B).sum())); M(tag + "FeightLo", p1(f8.refine.min()) if len(f8) else "---"); M(tag + "FeightHi", p1(f8.refine.max()) if len(f8) else "---"); log(f"   seeds leaving the Lagrange family at a later checkpoint: {leave}; same family at all checkpoints: {(piv.nunique(axis=1) == 1).sum()}/{len(piv)}; "
        f"figure-eight kept for {len(f8)} checkpoint states {[(l, round(100 * r, 1)) for l, r in zip(f8.label, f8.refine)]}")
    with open(os.path.join(OUT, "gen", f"tab_sweep_{'lag' if tag == 'SwL' else 'bhh'}.tex"), "w") as fh:
        fh.write("\\begin{tabular}{rcccccc}\n\\toprule\n\\textbf{Epochs} & \\textbf{Lagrange} & \\textbf{Euler} & \\textbf{Broucke} & \\textbf{Other} & \\textbf{Not closed} & \\textbf{Median refine.} \\\\\n\\midrule\n")
        for ep, nm in zip(EPS, "ABCDE"): fh.write(f"${ep // 10000}\\times10^4$ & " + " & ".join(str(int(tab.loc[ep, f_])) for f_ in SWF) + f" & {N[tag + 'Ref' + nm]}\\% \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    if tag == "SwL":
        ens = ST["GN"].set_index("seed"); ef = ens.loc[piv.index].family.replace({"figure-eight": "other"}).value_counts().to_dict()
        for f_ in SWF: M("SwLEns" + FK[f_], int(ef.get(f_, 0)))
        M("SwLEnsRest", int(ef.get("other", 0)) + int(ef.get("not closed", 0)))
        log(f"   ensemble families of the sweep seeds: {ef}")
        sw = pd.read_csv(SWEEP_GN); sw["rmse"] = np.sqrt(sw.Raw_Data_loss / 6); pr = sw.pivot(index="Seed", columns="Epochs", values="rmse")
        M("SwLRmseB", f"{pr[40000].median():.3f}"); M("SwLRmseE", f"{pr[160000].median():.3f}"); M("SwLRmseFloor", f"{pr[160000].min():.3f}")
        M("SwLRatFloor", f"{np.floor(10 * pr[160000].min() / OBS['Lag']['noise']) / 10:.1f}"); M("SwLRmseDecr", int((pr[160000] < pr[40000]).sum()))
        log(f"   RMSE median per checkpoint {pr.median().round(4).to_dict()}; min at 160k {pr[160000].min():.4f} = {pr[160000].min() / OBS['Lag']['noise']:.2f} x noise; decreasing 40k->160k for {(pr[160000] < pr[40000]).sum()}/{len(pr)}")
        zs = {r["label"]: np.array(ast.literal_eval(r["z0"]), float) for r in csv.DictReader(open(spath("A_sweep_GN")))}
        ze = {r["label"]: np.array(ast.literal_eval(r["z0"]), float) for r in csv.DictReader(open(spath("A_GN")))}
        df = np.array([np.linalg.norm(zs[f"sweepGN:{s}:40000"] - ze[f"GN:{s}"]) / np.linalg.norm(ze[f"GN:{s}"]) for s in piv.index])
        M("SwLReproMed", sci(np.median(df))); M("SwLReproBig", int((df > .01).sum())); log(f"   sweep 40k state vs ensemble state: median rel. diff {np.median(df):.1e}, >1% for {(df > .01).sum()} seeds, max {df.max():.3f}")

# the seeds of the two sweeps, against the family labels of the submission (released tables) and the seeds trained further
labGN = ri.released("GN", REPO).set_index("seed").family; sl = sorted(load("sweep_GN").label.str.split(":").str[1].astype(int).unique())
labBH = ri.released("BHH", REPO).set_index("seed").family; sb = sorted(load("sweep_BHH").label.str.split(":").str[1].astype(int).unique())
first = lambda lab, fam, n, skip=(): [s_ for s_ in sorted(lab[lab == fam].index) if s_ not in skip][:n]
for nm, fam in (("B", "B"), ("E", "E"), ("L", "L")): M("SwLN" + nm, sum(labGN[s_] == fam for s_ in sl)); M("SwBN" + nm, sum(labBH[s_] == fam for s_ in sb)); M("SwLAll" + nm, int((labGN == fam).sum())); M("SwBAll" + nm, int((labBH == fam).sum()))
SWEEP_RULE_L = sl == sorted(first(labGN, "B", 999) + first(labGN, "E", 999) + first(labGN, "L", int(N["SwLNL"])))
SWEEP_RULE_B = sb == sorted(first(labBH, "B", int(N["SwBNB"]), FURTHER["BH"]) + first(labBH, "L", int(N["SwBNL"]), FURTHER["BH"]) + first(labBH, "E", int(N["SwBNE"]), FURTHER["BH"]))
log(f"Lagrange sweep seeds = all {N['SwLAllB']} seeds labelled BHH and all {N['SwLAllE']} labelled Euler in the submission, and the first {N['SwLNL']} labelled Lagrange: {SWEEP_RULE_L}")
log(f"BHH sweep seeds = the first {N['SwBNB']} labelled BHH (of {N['SwBAllB']}), the first {N['SwBNL']} labelled Lagrange and the first {N['SwBNE']} labelled Euler, among the seeds not trained further: {SWEEP_RULE_B}")

# ------------------------------------------------------------------ 6. checks
log("=" * 100); log("6. CHECKS")
def monodromy(z, T, h=1e-6):
    Mm = np.empty((12, 12))
    for j in range(12):
        e = np.zeros(12); e[j] = h
        Mm[:, j] = (fast_flow.flow(z + e, T, 1e-13, 1e-15)[0] - fast_flow.flow(z - e, T, 1e-13, 1e-15)[0]) / (2 * h)
    return Mm
z = bp.training_orbit("lagrange"); ev = np.abs(np.linalg.eigvals(monodromy(z, (6 * np.pi / 2 ** 1.5) / abs(bp.energy_L(z)[0]) ** 1.5))).max(); M("FloqLag", f"{ev:.0f}")
ev2 = np.abs(np.linalg.eigvals(monodromy(bp.training_orbit("bhh"), 1.0))).max(); M("FloqBhh", f"{ev2:.2f}")
log(f"largest |Floquet multiplier|: Lagrange training orbit {ev:.1f}; BHH training orbit {ev2:.3f}")
allo = pd.concat([d for d in D.values() if d is not None] + [load("sweep_GN"), load("sweep_BHH")]); cl = allo[allo.closed == 1]
M("ClosRefMax", sci(cl.closure_ref.max())); M("CoverK", int((cl.k > 1).sum()))
shk = cl[cl.source == "shooting"]          # kept shooting orbits: every nearest point was re-converged, satisfies the conditions of the protocol and closes
assert (shk.polished == 1).all() and (shk.d_min > bp.D_MIN).all() and cl.closure_ref.max() < 1e-8, (int((shk.polished != 1).sum()), shk.d_min.min(), cl.closure_ref.max())
M("PolishShiftMax", sci(shk.polish_shift.max()))
zk_ = np.array([json.loads(z_) for z_ in cl.z_orbit]); com_ = max(np.abs(zk_[:, 0:6:2].mean(1)).max(), np.abs(zk_[:, 1:6:2].mean(1)).max(), np.abs(zk_[:, 6:12:2].mean(1)).max(), np.abs(zk_[:, 7:12:2].mean(1)).max())
assert com_ < 1e-12, com_          # every kept orbit is stored with its centre of mass at rest at the origin
log(f"largest centre-of-mass offset (position or velocity) of a kept orbit: {com_:.1e}")
log(f"kept shooting orbits: {len(shk)}; the re-convergence of the nearest point at 1e-13/1e-15 moved it by at most {shk.polish_shift.max():.1e} of its norm (median {shk.polish_shift.median():.1e}); "
    f"smallest two-body distance along a kept shooting orbit: {shk.d_min.min():.4f}")
# closed-form projections that are not admitted (period outside [0.3, 5] or approach <= 0.01) are not replaced by another member of the family:
# none of them lies within 10% of its state, so no Euler or Lagrange orbit within 10% is lost by this rule
hmin = []
for hf in sorted(glob.glob(os.path.join(RES, "homographic_*.csv"))):
    h = pd.read_csv(hf)
    for fam, fac in (("euler", 1.0), ("lagrange", 3 ** 0.5)):
        okp = (h[f"bound_{fam}"] == 1) & (h[f"T_{fam}"] >= bp.T_LO) & (h[f"T_{fam}"] <= bp.T_HI) & (fac * h[f"a_{fam}"] * (1 - h[f"e_{fam}"]) > bp.D_MIN)
        hmin += h[f"d_{fam}"][~okp].tolist()
assert min(hmin) >= 0.10, min(hmin)
M("ProjNotAdmitted", len(hmin)); M("ProjNotAdmittedMin", f"{100 * min(hmin):.1f}")
log(f"closed-form projections not admitted: {len(hmin)} (all sets, both families); nearest of them to its state: {100 * min(hmin):.2f}% (none within 10%)")
# identical network states
for k_ in ("A_GU", "A_GN", "A_BHH"):
    zz = pd.read_csv(spath(k_)); dup = zz[zz.z0.duplicated(keep=False)].label.tolist()
    log(f"{k_}: identical network states: {dup if dup else 'none'}"); assert not dup, dup
# sense of rotation: sign of the angular momentum of the network state against that of the data orbit
for k_, key_, orb_ in (("A_GU", "GU", "lagrange"), ("A_GN", "GN", "lagrange"), ("A_BHH", "BH", "bhh")):
    Ld = bp.energy_L(bp.training_orbit(orb_))[1]; zz = pd.read_csv(spath(k_)); Ln = np.array([bp.energy_L(np.array(json.loads(z_), float))[1] for z_ in zz.z0])
    M(key_ + "OppRot", int((np.sign(Ln) == -np.sign(Ld)).sum())); assert (np.abs(Ln) > 1e-3).all()
    log(f"{k_}: angular momentum of the data orbit {Ld:+.3f}; network states with the opposite sign: {N[key_ + 'OppRot']} of {len(zz)} (smallest |L_z| of a network state {np.abs(Ln).min():.3f})")
log(f"all kept orbits: {len(cl)}; largest closure error at 1e-13/1e-15: {cl.closure_ref.max():.1e}; multiple covers found (k>1): {(cl.k > 1).sum()} "
    f"{cl[cl.k > 1][['label', 'k']].values.tolist()}")
# second machine: the shooting protocol for the GU ensemble on arm64. Only the accepted solution with the smallest solver distance was stored there,
# so the comparison is made on that solution on both machines. "Same orbit" = same T* and same |L*| (1e-6): within the Euler and Lagrange
# families T* alone is the same for every member.
fm = os.path.join(RES, "protocol_mac_GU.csv"); TS_L, TS_E = 6 * np.pi / 2 ** 1.5, 5 * np.pi / 2
if os.path.exists(fm) and os.path.exists(os.path.join(RES, "shooting_mac_GU.csv")):
    pm = pd.read_csv(fm).set_index("label"); ph = pd.read_csv(os.path.join(RES, "protocol_A_GU.csv")).set_index("label").loc[pm.index]
    sm = pd.read_csv(os.path.join(RES, "shooting_mac_GU.csv")).set_index("label").loc[pm.index]; sh_ = pd.read_csv(os.path.join(RES, "shooting_A_GU.csv")).set_index("label").loc[pm.index]
    both = (pm.closed == 1) & (ph.closed == 1); only = pm.index[(pm.closed == 1) ^ (ph.closed == 1)].tolist()
    homog = both & (((ph.T_star - TS_L).abs() < 1e-2) | ((ph.T_star - TS_E).abs() < 1e-2)); fam_same = both & ((pm.T_star - ph.T_star).abs() < 1e-6)
    same = fam_same & ((pm.L_star.abs() - ph.L_star.abs()).abs() < 1e-6); dsolv = (pm.rel_norm - ph.rel_norm).abs()[same]; dorb = (sm.refine_of_min - sh_.refine_of_min).abs()[same]
    assert fam_same.sum() == both.sum() and (same | homog)[both].all()          # same T* everywhere; every solution that is not an Euler or Lagrange orbit is the same orbit on both machines
    M("MacBoth", int(both.sum())); M("MacOnly", len(only)); M("MacOther", int((both & ~homog).sum())); M("MacHomog", int(homog.sum())); M("MacHomogSame", int((homog & same).sum()))
    M("MacHomogLsDiff", f"{(pm.L_star.abs() - ph.L_star.abs()).abs()[homog].max():.2f}"); M("MacSame", int(same.sum()))
    M("MacSolverDiff", p1(dsolv.max())); M("MacOrbitDiff", sci(100 * dorb.max())); M("MacSolverBig", int((dsolv >= 1e-3).sum()))
    log(f"second machine (arm64), GU ensemble, accepted solution with the smallest solver distance: closed on both {both.sum()}; closed on one machine only: {only}; same T* for all {fam_same.sum()}; "
        f"not an Euler or Lagrange orbit: {N['MacOther']}, the same orbit (T*, |L*| to 1e-6) on both machines for all of them; Euler or Lagrange orbit: {N['MacHomog']}, the same member for {N['MacHomogSame']} "
        f"(|L*| differs by up to {N['MacHomogLsDiff']}); for the {N['MacSame']} states with the same orbit: distance to the returned initial condition differs by up to {100 * dsolv.max():.2f} points "
        f"(by 0.1 point or more for {N['MacSolverBig']}), distance to the orbit by at most {100 * dorb.max():.1e} points")
# the distance to the initial condition returned by the solver (the refinement distance of the submission) against the distance to the orbit
netk = pd.concat([ST[k] for k in ST] + [load("sweep_GN"), load("sweep_BHH"), load("A_fig8data")]); ks = netk[(netk.closed == 1) & (netk.source == "shooting")]
rat = ks.refine_solver / ks.refine; M("SolverRatioMed", f"{rat.median():.1f}"); M("SolverRatioMax", f"{rat.max():.0f}"); M("SolverRatioN", len(ks))
sall = pd.concat([pd.read_csv(os.path.join(RES, f"shooting_{n}.csv")) for n in ("A_GU", "A_GN", "A_BHH")]); sall = sall[sall.closed == 1]
M("SolverOtherOrbit", int((sall.same_as_raw == 0).sum())); M("SolverStates", len(sall))
log(f"network states whose kept orbit is a shooting solution: {len(ks)}; distance to the returned initial condition / distance to the orbit: median {rat.median():.2f}, largest {rat.max():.1f}; "
    f"ensembles: the nearest accepted orbit is not the accepted solution with the smallest solver distance for {N['SolverOtherOrbit']} of {len(sall)} states with a shooting solution")
# the catalogue: how close the matches are, over every orbit kept and every shooting solution of every run (Euler and Lagrange orbits aside)
M("AtlasEntries", f"{len(co.CATALOGUE) // 1000}\\,{len(co.CATALOGUE) % 1000:03d}"); M("AtlasTol", sci(co.TOL_ID).replace("1.0\\times", ""))
mk = []
for run, folder in (("0.01", RES), ("1e-4", os.path.join(HERE, "collision_limit_0.0001", "results")), ("last bit", os.path.join(HERE, "last_bit", "results"))):
    for of in sorted(glob.glob(os.path.join(folder, "orbits_*.csv"))):
        o_ = pd.read_csv(of); o_ = o_[(o_.closed == 1) & ~o_.family.isin(["Lagrange", "Euler"])]
        for r_ in o_.itertuples(): d_, n_ = co.nearest_entry(r_.T_star, r_.L_star); mk.append((run, os.path.basename(of)[7:-4], r_.label, r_.id, d_, n_))
mk = pd.DataFrame(mk, columns=["run", "set", "label", "id", "d", "entry"]); hit = mk[mk.id != "unmatched"]; miss = mk[mk.id == "unmatched"]
assert (hit.d < co.TOL_ID).all() and (hit.id == hit.entry).all() and (miss.d >= co.TOL_ID).all()
M("MatchN", len(hit)); M("MatchEntries", hit.id.nunique()); M("MatchDiffMax", sci_up(hit.d.max())); M("UnmatchedN", len(miss)); M("UnmatchedDiffMin", sci(np.floor(miss.d.min() * 1e4) / 1e4))
mm = miss.loc[miss.d.idxmin()]; mn = mk[(mk.run == "0.01") & (mk.id == "unmatched")]
log(f"catalogue ({len(co.CATALOGUE)} entries; nearest entry within {co.TOL_ID:g} in T* and |L*|), orbits kept in all runs that are not Euler or Lagrange orbits: {len(hit)} match an entry ({hit.id.nunique()} entries: {', '.join(sorted(hit.id.unique()))}), "
    f"largest difference {hit.d.max():.1e}; {len(miss)} match none, smallest difference {miss.d.min():.1e} ({mm.label}, run {mm.run}, nearest entry {mm.entry}); in the run with 0.01: {mn.d.min():.1e}")
# the attempts of the 300 ensemble states: outcomes, reasons, displacement of the centre of mass of the accepted solutions (README, "WHAT THE PROTOCOL CAN MISS")
att_ = pd.concat([pd.read_csv(os.path.join(RES, f"attempts_{n_}.csv.gz")) for n_ in ("A_GU", "A_GN", "A_BHH")]); acc_ = att_[att_.outcome == "accepted"]; rej_ = att_[att_.outcome != "accepted"]
za_ = np.array([json.loads(z_) for z_ in acc_.z]); cm_ = np.linalg.norm(za_ - np.array([symdist.centre(z_) for z_ in za_]), axis=1) / np.linalg.norm(za_, axis=1)
log(f"attempts of the 300 ensemble states: {len(att_)}; accepted {len(acc_)}; not accepted {len(rej_)}: " + ", ".join(f"{k_} {100 * v_ / len(rej_):.0f}%" for k_, v_ in rej_.reason.value_counts().items())
    + f"; centre of mass of the accepted solutions displaced by a median of {100 * np.median(cm_):.1f}% of the norm of the solution (90th percentile {100 * np.percentile(cm_, 90):.0f}%, largest {100 * cm_.max():.0f}%)")
gj = os.path.join(HERE, "tests", "guards_summary.json")
if os.path.exists(gj):          # the shooting protocol without its early-abandonment rules (test_guards.py, analyze_guards.py)
    g = json.load(open(gj))["ensembles"]; M("GuardFarStates", g["states"]); M("GuardNC", g["not_closed"]); M("GuardNCClosed", g["not_closed_closed_without_rules"])
    M("GuardNCLo", f"{g['not_closed_lo']:.0f}"); M("GuardNCHi", f"{g['not_closed_hi']:.0f}"); M("GuardFarOther", g["others"]); M("GuardFarOtherNearer", g["others_nearer_without_rules"]); M("GuardFarNewTen", g["new_within_10"])
    log("limits test (ensembles):", g)
    far_now = sum(int(((ST[k].closed == 0) | (ST[k].refine >= .10)).sum()) for k in ST); assert g["states"] == far_now, (g, far_now)   # every such state was tested
sj = os.path.join(RES, "shape_check.json")
if os.path.exists(sj):
    sh = json.load(open(sj)); M("ShapeOrbits", sh["orbits"]); M("ShapeWithin", sci(sh["within_max"])); M("ShapeBetween", f"{sh['between_min']:.2f}"); log("shape check:", sh)

# ------------------------------------------------------------------ 6b. robustness of the baseline
log("=" * 100); log("6b. ROBUSTNESS OF THE BASELINE")
ENSK = (("GU", "A_GU"), ("GN", "A_GN"), ("BH", "A_BHH")); FIVE = ENSK + (("Bq", "B"), ("Bc", "B_clean"))
# (a) without any solver: states with an admitted Euler or Lagrange projection within 10% (homographic.py; classify_orbits.closed_form)
def proj_ten(name):
    e = l = b = 0
    for dE, dL, cand in co.closed_form(name).values():
        fe = any(c[1] == "Euler" and c[0] < .10 for c in cand); fl = any(c[1] == "Lagrange" and c[0] < .10 for c in cand); e += fe; l += fl; b += fe or fl
    return e, l, b
PT = {k: proj_ten(SETS[k]) for k in SETS if D[k] is not None}
for k, _ in FIVE: M(k + "ProjTenE", PT[k][0]); M(k + "ProjTenL", PT[k][1]); M(k + "ProjTen", PT[k][2])
M("NetProjTen", sum(PT[k][2] for k, _ in ENSK)); M("NetProjTenE", sum(PT[k][0] for k, _ in ENSK)); M("NetProjTenL", sum(PT[k][1] for k, _ in ENSK))
M("RandProjTen", PT["Bq"][2] + PT["Bc"][2]); M("RandStates", 200)
M("CtrlProjTenE", sum(PT[k][0] for k in ctrl)); M("CtrlNonLagProjTenL", sum(PT[k][1] for k in nonlag)); M("BBProjTen", sum(PT[k][2] for k in ctrl if k.startswith("BB")))
log(f"no solver, admitted Euler or Lagrange projection within 10%: " + ", ".join(f"{k} {PT[k][2]} (Euler {PT[k][0]}, Lagrange {PT[k][1]})" for k, _ in FIVE)
    + f"; network states {N['NetProjTen']} of 300 (Euler {N['NetProjTenE']}, Lagrange {N['NetProjTenL']}); random states {N['RandProjTen']} of 200; "
    f"all {100 * len(ctrl)} control states: Euler projection within 10% for {N['CtrlProjTenE']}; the {100 * len(nonlag)} control states that are not perturbed Lagrange orbits: Lagrange projection within 10% for {N['CtrlNonLagProjTenL']}")
log("   per control set (Euler, Lagrange, either): " + "; ".join(f"{k} {PT[k]}" for k in ctrl))
# (b) the condition that defines B' (random_draws.py)
rd = json.load(open(os.path.join(RES, "random_draws.json")))
# the checksum is that of the file with CRLF line endings (those written by Python's csv module), whatever the line endings of
# the copy read here: git may store or check out the same file with LF
crlf_ = lambda b_: b_.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
for n_, h_ in rd["sha256"].items(): assert hashlib.sha256(crlf_(open(spath(n_), "rb").read())).hexdigest() == h_, f"results/random_draws.json was computed from another states/{n_}.csv: run random_draws.py"
assert rd["B_random"]["reproduced"] and rd["B_random_clean"]["reproduced"] and rd["B_random_clean"]["states"] == 100 and rd["B_random"]["states"] == 100
M("BcBoundDraws", rd["B_random_clean"]["bound"]); M("BcDraws", rd["B_random_clean"]["draws"]); M("NetRegular", rd["network_states_satisfy"]); M("BqRegular", rd["condition"]["B_random"]["satisfy"])
for k, n_ in ENSK: M(k + "Regular", rd["condition"][n_]["satisfy"])
log(f"B': 100 of {N['BcBoundDraws']} bound draws satisfy its condition ({N['BcDraws']} draws); the condition holds for {N['GURegular']}, {N['GNRegular']}, {N['BHRegular']} of the 100 network states "
    f"({N['NetRegular']} of 300) and for {N['BqRegular']} of the 100 states of B")
# (c) the collision limit: the whole chain with D_MIN = 1e-4 (collision_limit.py -> collision_limit_0.0001/per_state.csv). B and B' are run
#     in full; of the ensembles, the states without an orbit within 10%, without a shooting solution, or with a BHH-like shooting solution.
#     The other ensemble states keep their orbit within 10% (lowering the limit only adds orbits), so the counts used here are exact.
lim = pd.read_csv(os.path.join(HERE, "collision_limit_0.0001", "per_state.csv")); LIM = {}
for k, n_ in FIVE:
    q = lim[lim.set == n_].set_index("label"); o_ = D[k].set_index("label").loc[q.index]; assert len(q) == 100
    need = ~((o_.closed == 1) & (o_.refine < .10)) | (o_.closed_shooting != 1) | (o_.family_shooting == "Broucke") if k in ("GU", "GN", "BH") else pd.Series(True, index=q.index)
    assert (q.run[need] == 1).all(), f"collision_limit_0.0001: states of {n_} are missing"
    assert ((q.kept_old == 1) == (o_.closed == 1)).all() and np.allclose(q.refine_old[q.kept_old == 1], o_.refine[q.kept_old == 1], rtol=0, atol=1e-12), f"collision_limit_0.0001: {n_} was compared with other results"
    assert (q.kept_new >= q.kept_old).all() and (q.refine_new[q.kept_old == 1] <= q.refine_old[q.kept_old == 1] + 5e-4).all()          # lowering the limit only adds orbits
    M(k + "LimShClosed", int((q.shooting_new == 1).sum())); M(k + "LimClosed", int((q.kept_new == 1).sum()))
    M(k + "LimWTen", int(((q.kept_new == 1) & (q.refine_new < .10)).sum())); M(k + "LimRun", int(q.run.sum())); LIM[k] = q
    if q.run.min() == 1: M(k + "LimWFive", int(((q.kept_new == 1) & (q.refine_new < .05)).sum()))          # within 5%: only for a set run in full
    log(f"collision limit 1e-4, {n_} ({N[k + 'LimRun']} states run): shooting closes {N[k + 'ShClosed']} -> {N[k + 'LimShClosed']}; orbit kept within 10%: {N[k + 'WTen']} -> {N[k + 'LimWTen']}"
        + (f"; within 5%: {N[k + 'WFive']} -> {N[k + 'LimWFive']}" if q.run.min() == 1 else ""))
psl = [fish(int(N[a + "LimWTen"]), int(N[b + "LimWTen"])) for a, _ in ENSK for b in ("Bq", "Bc")]; M("FisherRandMaxLim", sci_up(max(psl)))
rw = [int(N[k]) for k in ("BqWTen", "BcWTen", "BqLimWTen", "BcLimWTen")]; M("RandWTenLo", min(rw)); M("RandWTenHi", max(rw))
rbl = pd.concat([LIM[k][(LIM[k].shooting_new == 1) & (LIM[k].family_shooting_new == "Broucke")] for k in ("Bq", "Bc")]).refine_shooting_new; M("RandBroMinLim", p1(rbl.min()))
log(f"Fisher (<10%) network vs random with the limit 1e-4: largest p {max(psl):.3e}; random states with an orbit within 10%, over the two sets and the two limits: {min(rw)} to {max(rw)} of 100")
for k in ("GU", "GN"):          # BHH-like shooting solutions of the Lagrange-data ensembles: what the other limit does to them
    q = LIM[k]; b = q[(q.shooting_old == 1) & (q.family_shooting_old == "Broucke")]; lost = b[b.family_shooting_new != "Broucke"]; assert len(b) == int(N[k + "ShFB"])
    M(k + "BroLimLost", len(lost)); M(k + "BroLimLostUnm", int((lost.id_shooting_new == "unmatched").sum())); M(k + "BroLimLostTen", int((lost.refine_shooting_old < .10).sum()))
    assert (lost.refine_shooting_new < lost.refine_shooting_old).all()
    assert (b.run == 1).all()
    log(f"collision limit 1e-4, {k}: of the {len(b)} BHH-like shooting solutions, {len(lost)} are replaced by a nearer orbit of another family ({N[k + 'BroLimLostUnm']} unmatched): "
        + ", ".join(f"{l} {100 * r.refine_shooting_old:.1f}% -> {r.family_shooting_new} {r.id_shooting_new} {100 * r.refine_shooting_new:.1f}%" for l, r in lost.iterrows()))
# (d) the distance measure: distance to the initial condition returned by the solver instead of the distance to the orbit (distance_measures.py)
dm = pd.read_csv(os.path.join(RES, "distance_measures.csv"))
for k, n_ in FIVE:
    q = dm[dm.set == n_].set_index("label"); sh_ = pd.read_csv(os.path.join(RES, f"shooting_{n_}.csv")).set_index("label").loc[q.index]; assert len(q) == 100
    assert np.array_equal(np.isfinite(q["all"]), sh_.closed == 1) and np.allclose(q["all"][sh_.closed == 1], sh_.refine[sh_.closed == 1], rtol=0, atol=1e-12), f"results/distance_measures.csv does not belong to results/shooting_{n_}.csv: run distance_measures.py"
    assert int((np.minimum(q["all"], q.projection) < .10).sum()) == int(N[k + "WTen"])          # column "all" with the closed form is the rule of the paper
    M(k + "RawWTen", int((np.minimum(q.raw, q.projection) < .10).sum())); M(k + "RawShWTen", int((q.raw < .10).sum())); M(k + "ContWTen", int((np.minimum(q.continuous, q.projection) < .10).sum()))
log("orbit within 10% with the distance to the initial condition returned by the solver (closed-form orbits as in the paper): " + ", ".join(f"{k} {N[k + 'RawWTen']}" for k, _ in FIVE)
    + "; shooting alone: " + ", ".join(f"{k} {N[k + 'RawShWTen']}" for k, _ in FIVE) + "; continuous symmetries only: " + ", ".join(f"{k} {N[k + 'ContWTen']}" for k, _ in FIVE))
# (e) rounding: every ensemble state with x1 changed in its last bit, same machine (check_other_machine.py lastbit -> last_bit/compare.json)
lb = json.load(open(os.path.join(HERE, "last_bit", "compare.json"))); tb = lb["total"]; assert tb["states"] == 300 and tb["exact"] == 3 and tb["undetermined"] == 0 and tb["same"] + tb["differs"] == 300
shmax = 0
for k, n_ in ENSK:
    sb = lb["sets"][n_]; assert sb["w10_here"] == int(N[k + "WTen"]) == sb["w10_there_low"] == sb["w10_there_high"], f"last bit, {n_}: the count within 10% changes"
    ob_ = pd.read_csv(os.path.join(HERE, "last_bit", "results", f"orbits_{n_}.csv")); cnt = lambda o: (int((o.closed_shooting == 1).sum()), int(((o.closed_shooting == 1) & (o.refine_shooting < .05)).sum()), int(((o.closed_shooting == 1) & (o.refine_shooting < .10)).sum()))
    shmax = max(shmax, max(abs(x - y) for x, y in zip(cnt(D[k]), cnt(ob_))))
    log(f"last bit, {n_}: orbit kept within 10%: {sb['w10_here']} and {sb['w10_there_low']}; within 5%: {sb['w5_here']} and {sb['w5_there_low']}; shooting alone (closed, <5%, <10%): {cnt(D[k])} and {cnt(ob_)}")
ndif = tb["accepted_here_only"] + tb["accepted_there_only"]
M("LastBitAttempts", f"{tb['attempts'] // 1000}\\,{tb['attempts'] % 1000:03d}"); M("LastBitAttPct", f"{100 * ndif / tb['attempts']:.1f}"); M("LastBitDiffers", tb["differs"]); M("LastBitShMax", shmax)
M("LastBitFiveMax", max(abs(lb["sets"][n_]["w5_here"] - lb["sets"][n_]["w5_there_low"]) for _, n_ in ENSK))
log(f"last bit: {tb['attempts']} attempts, accepted in both runs {tb['accepted_both']}, in one only {ndif} ({N['LastBitAttPct']}%); the orbit kept differs for {tb['differs']} of 300 states; "
    f"counts of the shooting solver alone change by at most {shmax}; orbit kept within 5% by at most {N['LastBitFiveMax']}")
# (f) the BHH-like orbit that the solver reaches most often from the random states without near-collisions
vb = D["Bc"][(D["Bc"].closed_shooting == 1) & (D["Bc"].family_shooting == "Broucke")].id_shooting.value_counts()
M("BcBroTopId", vb.index[0]); M("BcBroTopN", int(vb.iloc[0])); M("NetKeptTop", int(sum((ST[k].id == vb.index[0]).sum() for k in ST))); M("NetShTop", int(sum(((ST[k].closed_shooting == 1) & (ST[k].id_shooting == vb.index[0])).sum() for k in ST)))
log(f"most frequent BHH-like shooting solution of B': {vb.index[0]} ({vb.iloc[0]} states; next {vb.iloc[1]}); it is the orbit kept for {N['NetKeptTop']} of the 300 network states and the shooting solution of {N['NetShTop']}")
llb = [int(N[k + "BroTen"]) for k in ll]; M("LLBroTenLo", min(llb)); M("LLBroTenHi", max(llb)); log(f"perturbed Lagrange orbit, BHH-like shooting solutions within 10% per level: {llb}")


# ------------------------------------------------------------------ 7. tables
with open(os.path.join(OUT, "gen", "tab_datafit.tex"), "w") as fh:
    fh.write("\\begin{tabular}{llrcccc}\n\\toprule\n\\textbf{Data / init.} & \\textbf{Family} & $n$ & \\textbf{Mean RMSE} & \\textbf{Min--max} & \\textbf{Noise RMS} & \\textbf{Ratio} \\\\\n\\midrule\n")
    for i, (key, nm, ok) in enumerate((("GU", "Lagrange / GU", "Lag"), ("GN", "Lagrange / GN", "Lag"), ("BH", "BHH / GU", "Bhh"))):
        first = True
        for fam, lab in (("Lagrange", "Lagrange"), ("Euler", "Euler"), ("Broucke", "Broucke"), ("other", "Other"), ("not closed", "Not closed")):
            k = FK[fam]
            if N[key + "F" + k] == "0": continue
            fh.write(f"{nm if first else ''} & {lab} & {N[key + 'F' + k]} & {N[key + 'Rmse' + k]} & {N[key + 'RmseRange' + k]} & {N[ok + 'Noise']} & {N[key + 'Rat' + k]} \\\\\n"); first = False
        fh.write("\\midrule\n" if i < 2 else "\\bottomrule\n")
    fh.write("\\end{tabular}\n")
for key, fn in (("GU", "tab_ens_gu"), ("GN", "tab_ens_gn"), ("BH", "tab_ens_bhh")):
    with open(os.path.join(OUT, "gen", fn + ".tex"), "w") as fh:
        fh.write("\\begin{tabular}{lrccp{6.0cm}c}\n\\toprule\n\\textbf{Family} & \\textbf{Count} & \\textbf{Mean loss} & \\textbf{RMSE/noise} & \\textbf{Orbits reached} & \\textbf{Refine.\\ (\\%)} \\\\\n\\midrule\n")
        fh.write(f"Lagrange & {N[key + 'FL']} & {N[key + 'LossL']} & {N[key + 'RatL']} & $T^* = 6.664$; $|L^*| = {N[key + 'LLsLo']}$--${N[key + 'LLsHi']}$ & {N[key + 'RefL']} \\\\\n")
        fh.write(f"Euler & {N[key + 'FE']} & {N[key + 'LossE']} & {N[key + 'RatE']} & $T^* = 7.854$; $|L^*| = {N[key + 'ELsLo']}$--${N[key + 'ELsHi']}$ & {N[key + 'RefE']} \\\\\n")
        fh.write(f"Broucke & {N[key + 'FB']} & {N[key + 'LossB']} & {N[key + 'RatB']} & {N[key + 'Bids']} & {N[key + 'RefB']} \\\\\n")
        d = ST[key]; O = d[d.family.isin(["other", "figure-eight"])]
        fh.write(f"Other & {len(O)} & {O.train_loss.mean():.3f} & {O.rmse.mean() / OBS['Bhh' if key == 'BH' else 'Lag']['noise']:.1f} & {N[key + 'Oids']} & {med_iqr(O.refine)} \\\\\n")
        fh.write(f"Not closed & {N[key + 'FN']} & {N[key + 'LossN']} & {N[key + 'RatN']} & --- & --- \\\\\n\\bottomrule\n\\end{{tabular}}\n")
with open(os.path.join(OUT, "gen", "tab_baseline.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{5}{c}{\\textbf{Shooting solver alone}} & \\textbf{Orbit kept} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-7}\n"
             "\\textbf{Starting states} & \\textbf{Closed} & \\textbf{L / E / Broucke / fig.-8 / other} & \\textbf{Median refine.} & $<5\\%$ & $<10\\%$ & $<10\\%$ \\\\\n\\midrule\n")
    groups = [("GU", "GN", "BH"), ("Bq", "Bc"), tuple("LL" + s_ for s_ in "abcdef"), tuple("BB" + s_ for s_ in "abcdef"), tuple("FF" + s_ for s_ in "abcdef")]
    for gi, grp in enumerate(groups):
        for key in grp:
            if D[key] is None: continue
            fh.write(f"{ROW[key]} & {N[key + 'ShClosed']} & " + " / ".join(N[key + "ShF" + FK[f]] for f in FAMS) + f" & {N[key + 'ShRefAll']}\\% & {N[key + 'ShWFive']} & {N[key + 'ShWTen']} & {N[key + 'WTen']} \\\\\n")
        fh.write("\\midrule\n" if gi < len(groups) - 1 else "\\bottomrule\n")
    fh.write("\\end{tabular}\n")
# identified orbits (M4): our invariants per catalogue identifier, number of states per ensemble
netall = pd.concat([ST[k].assign(ens=k) for k in ("GU", "GN", "BH")]); nb = netall[(netall.closed == 1) & ~netall.family.isin(["Lagrange", "Euler"]) & (netall.id != "unmatched")]
with open(os.path.join(OUT, "gen", "tab_matched.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{2}{c}{\\textbf{Catalogue entry}} & \\textbf{Largest} & \\multicolumn{3}{c}{\\textbf{Seeds}} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){5-7}\n"
             "\\textbf{Orbit} & $T^*$ & $|L^*|$ & \\textbf{difference} & \\textbf{GU} & \\textbf{GN} & \\textbf{BHH data} \\\\\n\\midrule\n")
    for idn, g in sorted(nb.groupby("id"), key=lambda kv: kv[1].T_star.mean()):
        _, tc, lc, _ = CAT[idn]; df_ = max(np.abs(g.T_star - tc).max(), np.abs(g.L_star.abs() - lc).max())
        fh.write(f"{idn.replace('two-ovals', 'two ovals')} & {tc:.8f} & {lc:.8f} & ${sci_up(df_)}$ & " + " & ".join(str(int((g.ens == k).sum())) for k in ("GU", "GN", "BH")) + " \\\\\n")
        log(f"identified {idn}: catalogue T*={tc:.10f} |L*|={lc:.10f}; largest difference of the {len(g)} orbits kept {df_:.1e}")
    fh.write("\\bottomrule\n\\end{tabular}\n")
M("MatchedIds", ", ".join(i.replace("two-ovals", "two ovals") for i, _ in sorted(nb.groupby("id"), key=lambda kv: kv[1].T_star.mean())))
# initial conditions (Appendix B)
def ic_rows(z, fmt):
    z = np.asarray(z, float); return "".join(f"Body {b + 1} & " + " & ".join(f"${fmt(v)}$" for v in (z[2 * b], z[2 * b + 1], z[6 + 2 * b], z[7 + 2 * b])) + " \\\\\n" for b in range(3))
f15 = lambda v: f"{v:+.15f}".replace("+", "\\phantom{-}"); f8 = lambda v: f"{v:+.8f}".replace("+", "\\phantom{-}"); f6 = lambda v: f"{v:+.6f}".replace("+", "\\phantom{-}")
with open(os.path.join(OUT, "gen", "tab_ics.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcccc}\n\\toprule\n & $x_i(0)$ & $y_i(0)$ & $\\dot{x}_i(0)$ & $\\dot{y}_i(0)$ \\\\\n\\midrule\n")
    fh.write("\\multicolumn{5}{l}{\\emph{BHH training orbit (Broucke A6), $T = 1$}} \\\\\n" + ic_rows(bp.training_orbit("bhh"), f15))
    if fe is not None:
        zraw = zst["fig8data:nb"]; f = fe.loc["fig8data:nb"]
        fh.write("\\midrule\n\\multicolumn{5}{l}{\\emph{Figure-eight data: network state of the released notebook (seed 22), centred}} \\\\\n" + ic_rows(zraw, f15))
        fh.write(f"\\midrule\n\\multicolumn{{5}}{{l}}{{\\emph{{Figure-eight data: Broucke A6 kept by the protocol, $T = {f['T']:.12f}$}}}} \\\\\n" + ic_rows(json.loads(f.z_orbit), f15))
    st = ri.table("GN", REPO); r = st[st.seed == 66].iloc[0]; raw66 = json.loads(r.ic_refined)
    zr = bp.com_centre(bp.from_notebook_order(raw66))      # ic_refined is in notebook order
    cl66 = np.linalg.norm(bp.SHOOT_REF(np.r_[zr, float(r.T_refined)])); assert cl66 < 1e-6, cl66
    M("SixSixClos", sci(cl66)); M("SixSixT", f"{float(r.T_refined):.6f}"); M("SixSixE", f"{bp.energy_L(zr)[0]:.6f}")
    fh.write(f"\\midrule\n\\multicolumn{{5}}{{l}}{{\\emph{{GN seed 66: Sim\\'o's figure-eight closed by the solver, $T = {float(r.T_refined):.12f}$}}}} \\\\\n" + ic_rows(zr, f15))
    fh.write("\\bottomrule\n\\end{tabular}\n"); log(f"GN seed 66 figure-eight (statistics.csv ic_refined, centred): T={float(r.T_refined):.9f}, E={bp.energy_L(zr)[0]:.6f}, closure at 1e-13/1e-15: {cl66:.1e}")
# ------------------------------------------------------------------ 8. tables in the layout of the original submission
log("=" * 100); log("8. TABLES IN THE LAYOUT OF THE SUBMISSION (family 'BHH-like' = orbit matched to a Broucke-family entry of the catalogue)")
TL_, TE_ = 6 * np.pi / 2 ** 1.5, 5 * np.pi / 2
def tlist(g):
    """'7.327 (A7, 5), 9.651 (A6, 1)' : distinct T* values with catalogue identifier and number of seeds, sorted by T*."""
    out = []
    for (ts, idn), n in sorted(g.assign(tr=g.T_star.round(3)).groupby(["tr", "id"]).size().items()):
        nm = idn.replace("two-ovals", "two ovals")
        out.append(f"{ts:.3f}" + (f" ({nm}, {n})" if idn != "unmatched" else (f" ({n})" if n > 1 else "")))
    return ",\\; ".join(out) if out else "---"
devL = devE = geoL = geoE = 0.0; geoRest_eq = geoRest_col = np.inf
for key, fn in (("GU", "tab_o_ens_gu"), ("GN", "tab_o_ens_gn"), ("BH", "tab_o_ens_bhh")):
    d = ST[key]; c = d[d.closed == 1]; noise = OBS["Bhh" if key == "BH" else "Lag"]["noise"]
    L = c[c.family == "Lagrange"]; Eu = c[c.family == "Euler"]; B = c[c.family == "Broucke"]; O = c[c.family.isin(["other", "figure-eight"])]; Nc = d[d.closed == 0]
    devL = max(devL, np.abs(L.T_star - TL_).max()); devE = max(devE, np.abs(Eu.T_star - TE_).max()); geoL = max(geoL, L["eq"].max()); geoE = max(geoE, Eu["col"].max())
    rest = c[~c.family.isin(["Lagrange", "Euler"])]; geoRest_eq = min(geoRest_eq, rest["eq"].min()); geoRest_col = min(geoRest_col, rest["col"].min())
    assert L["eq"].max() < 1e-9 and Eu["col"].max() < 1e-12 and c[c.family != "Lagrange"]["eq"].min() > 1e-2 and c[c.family != "Euler"]["col"].min() > 1e-3   # the geometric criteria of the paper give the same families
    for k, g in (("L", L), ("E", Eu), ("B", B), ("O", O)): M(key + "RefMean" + k, f"{100 * g.refine.mean():.2f}" if len(g) else "---")
    M(key + "RefMeanAll", f"{100 * c.refine.mean():.2f}"); M(key + "CrossFam", int(len(c) - len(L) - len(O)) if key != "BH" else int(len(L) + len(Eu)))
    M(key + "LossO", f"{O.train_loss.mean():.3f}" if len(O) else "---") if (key + "LossO") not in N else None
    with open(os.path.join(OUT, "gen", fn + ".tex"), "w") as fh:
        fh.write("\\begin{tabular}{lrrccp{5.0cm}r}\n\\toprule\n\\textbf{Family} & \\textbf{Count} & \\textbf{\\%} & \\textbf{Mean loss} & \\textbf{RMSE/noise}\n"
                 "& \\textbf{Distinct $T^*$ values} & \\textbf{Refine.\\ (\\%)} \\\\\n\\midrule\n")
        for lab, g, ts in (("Lagrange", L, "6.664"), ("Euler", Eu, "7.854"), ("BHH-like", B, None), ("Other", O, None)):
            if len(g): fh.write(f"{lab} & {len(g)} & {len(g)} & {g.train_loss.mean():.3f} & {g.rmse.mean() / noise:.1f} & {ts or tlist(g)} & {100 * g.refine.mean():.2f} \\\\\n")
            else: fh.write(f"{lab} & 0 & 0 & --- & --- & --- & --- \\\\\n")
        if len(Nc): fh.write(f"Not closed & {len(Nc)} & {len(Nc)} & {Nc.train_loss.mean():.3f} & {Nc.rmse.mean() / noise:.1f} & --- & --- \\\\\n\\bottomrule\n\\end{{tabular}}\n")
        else: fh.write("Not closed & 0 & 0 & --- & --- & --- & --- \\\\\n\\bottomrule\n\\end{tabular}\n")
    log(f"{key}: mean refine (%) Lagrange {N[key + 'RefMeanL']}, Euler {N[key + 'RefMeanE']}, BHH-like {N[key + 'RefMeanB']}, other {N[key + 'RefMeanO']}; BHH-like T*: {tlist(B)}; other T*: {tlist(O)}")
for nm, k_ in (("Bro", "B"), ("Other", "O")):
    v = [float(N[e + "RefMean" + k_]) for e in ("GU", "GN", "BH") if N[e + "RefMean" + k_] != "---"]; M(nm + "RefMeanLo", f"{min(v):.2f}"); M(nm + "RefMeanHi", f"{max(v):.2f}")
M("TsDevMax", sci(max(devL, devE))); M("GeoLMax", sci(geoL)); M("GeoEMax", sci(max(geoE, 1e-16))); M("GeoRestEqMin", f"{np.floor(100 * geoRest_eq) / 100:.2f}"); M("GeoRestColMin", f"{np.floor(100 * geoRest_col) / 100:.2f}")
log(f"Lagrange/Euler orbits of the three ensembles: |T* - exact| <= {max(devL, devE):.1e}; equilateral measure <= {geoL:.1e}; collinearity measure <= {geoE:.1e}; all other kept orbits: equilateral >= {geoRest_eq:.2f}, collinearity >= {geoRest_col:.2f}")
def chi_o(a, b, tag, names):
    cats = ["Broucke", "Euler", "Lagrange", "rest"]; A = cat4(ST[a].set_index("seed").family); B_ = cat4(ST[b].set_index("seed").family)
    x = np.array([[int((A == c_).sum()) for c_ in cats], [int((B_ == c_).sum()) for c_ in cats]]); c2, p_, dof, ex = chi2_contingency(x); V = np.sqrt(c2 / x.sum()); res = (x - ex) / np.sqrt(ex)
    M(tag + "ResMax", f"{np.abs(res).max():.2f}"); M(tag + "ResMaxCat", ["BHH-like", "Euler", "Lagrange", "``other''"][int(np.abs(res).max(axis=0).argmax())])
    M(tag + "ResL", f"{np.abs(res[:, 2]).max():.2f}"); M(tag + "ResB", f"{np.abs(res[:, 0]).max():.2f}"); M(tag + "ResO", f"{np.abs(res[:, 3]).max():.2f}"); M(tag + "ChiThree", f"{c2:.3f}")
    M(tag + "ResE", f"{np.abs(res[:, 1]).max():.2f}")
    with open(os.path.join(OUT, "gen", f"tab_o_chi_{tag.lower()}.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lcccc}\n\\toprule\n& \\textbf{BHH-like} & \\textbf{Euler} & \\textbf{Lagrange} & \\textbf{Other} \\\\\n\\midrule\n\\emph{Observed counts} \\\\\n")
        for nm, row in zip(names, x): fh.write(f"\\quad {nm} & " + " & ".join(str(v) for v in row) + " \\\\\n")
        fh.write("\\midrule\n\\emph{Expected counts} \\\\\n\\quad (under $H_0$) & " + " & ".join(f"{v:.1f}" for v in ex[0]) + " \\\\\n\\midrule\n")
        fh.write(f"\\multicolumn{{5}}{{l}}{{$\\chi^2(3) = {c2:.3f}$, \\quad $p = {pval(p_)}$, \\quad Cram\\'{{e}}r's $V = {V:.3f}$}} \\\\\n")
        fh.write(f"\\multicolumn{{5}}{{l}}{{Minimum expected frequency $= {ex.min():.1f}$ \\quad ($> 5$; assumptions satisfied)}} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
    log(f"chi2 {a} vs {b} (order BHH-like, Euler, Lagrange, other): {x.tolist()} standardized residuals max {np.abs(res).max():.3f} in {N[tag + 'ResMaxCat']}; |r| Lagrange {N[tag + 'ResL']}, BHH-like {N[tag + 'ResB']}, other {N[tag + 'ResO']}")
chi_o("GU", "GN", "TInit", ("Glorot Uniform", "Glorot Normal")); chi_o("GU", "BH", "TData", ("Lagrange data", "BHH data"))
# initial conditions in two tables, as in the submission (Appendix B)
with open(os.path.join(OUT, "gen", "tab_o_ics_bhh.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcccc}\n\\toprule\n & $x_i(0)$ & $y_i(0)$ & $\\dot{x}_i(0)$ & $\\dot{y}_i(0)$ \\\\\n\\midrule\n")
    fh.write("\\multicolumn{5}{l}{\\emph{PINN-inferred (translated to the centre of mass)}} \\\\\n" + ic_rows(zraw, f15))
    fh.write(f"\\midrule\n\\multicolumn{{5}}{{l}}{{\\emph{{Refined (protocol): Broucke A6, $T = {f['T']:.12f}$, closure error ${N['FeClos']}$}}}} \\\\\n" + ic_rows(json.loads(f.z_orbit), f15))
    fh.write(f"\\midrule\n\\multicolumn{{5}}{{l}}{{\\emph{{BHH training orbit of Section~\\ref{{subsec:training_data_effect}} (Broucke A6), $T = 1$, closure error ${N['BhhClos']}$}}}} \\\\\n" + ic_rows(bp.training_orbit("bhh"), f15))
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open(os.path.join(OUT, "gen", "tab_o_ics_fe.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcccc}\n\\toprule\n & $x_i(0)$ & $y_i(0)$ & $\\dot{x}_i(0)$ & $\\dot{y}_i(0)$ \\\\\n\\midrule\n" + ic_rows(zr, f15) + "\\bottomrule\n\\end{tabular}\n")
M("SixSixTfull", f"{float(r.T_refined):.12f}")
for key in ("GU", "GN", "BH"):
    d_ = ST[key]; O_ = d_[(d_.closed == 1) & d_.family.isin(["other", "figure-eight"])]; B_ = d_[d_.family == "Broucke"]
    M(key + "OtherDistinct", int(O_.T_star.round(3).nunique())); M(key + "BDistinct", int(B_.id.nunique()))
for src, dst in (("tab_baseline", "tab_o_baseline"), ("tab_sweep_lag", "tab_o_sweep_lag"), ("tab_sweep_bhh", "tab_o_sweep_bhh")):
    t_ = open(os.path.join(OUT, "gen", src + ".tex")).read().replace("\\textbf{Broucke}", "\\textbf{BHH-like}").replace("L / E / Broucke / fig.-8 / other", "L / E / BHH-like / fig.-8 / other")
    open(os.path.join(OUT, "gen", dst + ".tex"), "w").write(t_)

# ------------------------------------------------------------------ 9. the wording of the text relies on these facts
I = lambda k: int(N[k]); Fl = lambda k: float(N[k])
for nm_, suf_ in (("LagCross", "CrossFam"), ("LagFL", "FL"), ("LagWTen", "WTen")):          # ranges over the two Lagrange-data ensembles, in increasing order
    M(nm_ + "Lo", min(I("GU" + suf_), I("GN" + suf_))); M(nm_ + "Hi", max(I("GU" + suf_), I("GN" + suf_)))
CHECKS = {
    "GU 'other' has the highest mean training loss among the families of the GU ensemble": Fl("GULossO") == max(Fl("GULoss" + k) for k in "LEBO"),
    "GU 'other' is farther on average than the Lagrange and Euler outcomes": Fl("GURefMeanO") > max(Fl("GURefMeanL"), Fl("GURefMeanE")),
    "every Euler state missed by shooting has another shooting solution": I("EulerMissShNone") == 0,
    "all GU Euler outcomes have body 2 in the middle": I("GUEMidTwo") == I("GUFE"),
    "all Euler outcomes within 10% have body 2 in the middle": I("EulerTenMidTwo") == I("EulerTenAll"),
    "Lagrange data: the data orbit of the BHH ensemble (A6) is kept for three seeds (GU 2, GN 1), all farther than the nearest BHH-like closure from random states":
        I("GUAsix") == 2 and I("GNAsix") == 1 and I("LagAsix") == 3 and Fl("LagAsixLo") > Fl("RandBroMin"),
    "three ensembles: every closed orbit in the 'other' rows matches no catalogue entry": all(set(ST[k][(ST[k].closed == 1) & (ST[k].family == "other")].id) == {"unmatched"} for k in ("GU", "GN", "BH")),
    "BHH sweep: all BHH-like outcomes at 4e4 persist": I("SwBTrBtoB") == I("SwBBB"),
    "BHH sweep: from 4e4 epochs on the counts of the Lagrange, Euler and BHH-like outcomes change by at most 2, and the cross-family outcomes do not decrease as under Lagrange data":
        all(I("SwB" + k + "lateSpan") <= 2 for k in "LEB") and (I("SwBBL") + I("SwBBE")) - (I("SwBEL") + I("SwBEE")) <= 2 and I("SwLBCross") - I("SwLECross") > 5,
    "one control state within 10% of an Euler orbit": I("CtrlEulerTen") == 1,
    "one non-Lagrange control state within 10% of a Lagrange orbit": I("CtrlLagNonLagTen") == 1,
    "no perturbed BHH state within 10% of an Euler or Lagrange orbit (orbit kept; projection)": I("BBNearEL") == 0 and I("BBProjTen") == 0,
    "random states without near-collisions: the solver closes a Lagrange orbit once and an Euler orbit never": I("BcShFL") == 1 and I("BcShFE") == 0,
    "all Lagrange+2% states have an orbit within 10%": I("LLaWTen") == 100,
    "Lagrange+2%: the solver returns an orbit within 10% for fewer than half of the states": I("LLaShWTen") < 50,
    "Lagrange+10..60%: the solver returns an orbit within 10% for fewer than 10 states": all(I(k + "ShWTen") < 10 for k in ("LLc", "LLd", "LLe", "LLf")),
    "data test: residuals ordered Lagrange > Euler > other, BHH-like": Fl("TDataResL") > Fl("TDataResE") > max(Fl("TDataResB"), Fl("TDataResO")),
    "init test: largest residual in 'other'": N["TInitResMaxCat"] == "``other''",
    "BHH data: lowest misfit for the Lagrange seeds": Fl("BHRatL") == min(Fl("BHRat" + k) for k in "LEBO" if N["BHRat" + k] != "---"),
    "BHH-like more than double under BHH data": I("BHFB") > 2 * I("GUFB"),
    "BHH data: all BHH-like outcomes are within 10%": I("BHTenB") == I("BHFB"),
    "BHH data: more Euler, BHH-like and other outcomes than under Lagrange data": I("BHFE") > I("GUFE") and I("BHFB") > I("GUFB") and I("BHRest") > I("GURest"),
    "BHH data: Lagrange orbits within 10% at |L*| = 2.12": N["BHLLsLo"] == N["BHLLsHi"] == "2.12",
    "GU vs GN: largest difference in the not-closed row": abs(I("GUFN") - I("GNFN")) > max(abs(I("GU" + k) - I("GN" + k)) for k in ("FL", "FE", "FB", "FO")),
    "Lagrange sweep: Lagrange outcomes at 4e4 stay Lagrange": I("SwLTrLtoL") == I("SwLBL"),
    "BHH sweep: most Lagrange, BHH-like and Euler outcomes at 4e4 persist": all(2 * I("SwBTr" + a) > I("SwBB" + b) for a, b in (("LtoL", "L"), ("BtoB", "B"), ("EtoE", "E"))),
    "Lagrange data: BHH-like outcomes are farther on average than Lagrange outcomes": Fl("GURefMeanB") > 3 * Fl("GURefMeanL") and Fl("GNRefMeanB") > 3 * Fl("GNRefMeanL"),
    "BHH sweep: no Lagrange or Euler seed moves to the BHH-like family": I("SwBTrLtoB") == 0 and I("SwBTrEtoB") == 0,
    "BHH sweep: all Euler outcomes at 4e4 persist": I("SwBTrEtoE") == I("SwBBE"),
    "Lagrange sweep: the median refinement distance falls at every checkpoint; BHH sweep: it does not (last value above the smallest)":
        all(Fl("SwLRef" + a) > Fl("SwLRef" + b) for a, b in zip("ABCD", "BCDE")) and Fl("SwBRefE") > Fl("SwBRefMin"),
    "Lagrange sweep: most BHH-like outcomes move to Lagrange, most Euler outcomes persist": 2 * I("SwLTrBtoL") > I("SwLBB") and 2 * I("SwLTrEtoE") > I("SwLBE"),
    "Lagrange sweep: cross-family outcomes become rarer": I("SwLECross") < I("SwLBCross"),
    "random states: B' has at least as many orbits within 10% as B": I("BcWTen") >= I("BqWTen"),
    "highlights.txt: 81-94 of 100 network states, 1 to 28 of 100 random states": I("AllWTenLo") == 81 and I("AllWTenHi") == 94 and I("RandWTenLo") == 1 and I("RandWTenHi") == 28,
    "no solver: 1 of the 200 random states within 10% of an Euler or a Lagrange orbit": I("RandProjTen") == 1,
    "no solver: no network state within 10% of both an Euler and a Lagrange orbit (the counts per family add up)": all(I(k + "ProjTenE") + I(k + "ProjTenL") == I(k + "ProjTen") for k in ("GU", "GN", "BH")),
    "no solver: 1 control state within 10% of an Euler orbit, and 1 of those that are not perturbed Lagrange orbits within 10% of a Lagrange orbit": I("CtrlProjTenE") == 1 and I("CtrlNonLagProjTenL") == 1,
    "collision limit: closures and orbits within 10% increase more for each set of random states than for any ensemble":
        min(I(k + "LimWTen") - I(k + "WTen") for k in ("Bq", "Bc")) > max(I(k + "LimWTen") - I(k + "WTen") for k in ("GU", "GN", "BH"))
        and min(I(k + "LimShClosed") - I(k + "ShClosed") for k in ("Bq", "Bc")) > max(I(k + "LimShClosed") - I(k + "ShClosed") for k in ("GU", "GN", "BH")),
    "distance of the submission: fewer or as many states within 10% in every set, and every ensemble far above both sets of random states":
        all(I(k + "RawWTen") <= I(k + "WTen") for k in ("GU", "GN", "BH", "Bq", "Bc")) and max(fish(I(a + "RawWTen"), I(b + "RawWTen")) for a in ("GU", "GN", "BH") for b in ("Bq", "Bc")) < 1e-15,
    "A1 is the most frequent BHH-like closure from random states without near-collisions and is kept for no network state": N["BcBroTopId"] == "A1" and I("NetKeptTop") == 0 and vb.iloc[0] > vb.iloc[1],
    "perturbed Lagrange orbit: 0 or 1 BHH-like closure within 10% at each level": I("LLBroTenLo") == 0 and I("LLBroTenHi") == 1,
    "limit 1e-4, GU: some BHH-like outcomes are replaced, each by a nearer orbit that matches no catalogue entry": I("GUBroLimLost") > 0 and I("GUBroLimLostUnm") == I("GUBroLimLost"),
    "last bit: the counts of the shooting solver alone change, by at most 2": 0 < I("LastBitShMax") <= 2,
    "the nearest BHH-like closure from the 200 random states, with either collision limit, is farther than the BHH orbit of the figure-eight-data run": min(Fl("RandBroMinLim"), Fl("RandBroMin")) > 2 * Fl("FeRef"),
    "GN seed 47 is not closed; for GN seed 44 the orbit kept is an Euler orbit (letter, comment 3)": N["DcGNaClosed"] == "0" and N["DcGNbId"] == "Euler",
    "limits test: all not-closed ensemble states close without the rules": I("GuardNCClosed") == I("GuardNC"),
    "Lagrange data: no Lagrange orbit within 10% is more eccentric than the data": I("GULeAboveData") == 0 and I("GNLeAboveData") == 0,
    "seed 66: the kept orbit (BHH-like) is nearer than the figure-eight of the submission": ST["GN"][ST["GN"].seed == 66].iloc[0].family == "Broucke" and Fl("SixSixRef") < Fl("SixSixFe"),
    "BHH-like outcomes of the Lagrange-data ensembles are exactly the BHH-like shooting solutions": all(I(k + "FB") == I(k + "ShFB") for k in ("GU", "GN")),
    "the solver reaches Simo's figure-eight from two random states without near-collisions, both nearer than the one of seed 66":
        N["BcFeightAnd"] != "---" and I("BcShFVb") == I("BcShFF") == 2 and 100 * D["Bc"][D["Bc"].family_shooting == "figure-eight"].refine_shooting.max() < Fl("SixSixFe"),
    "seed 66: the refined orbit of the submission is Simo's figure-eight (entry V.1.B of the catalogue), and its three bodies do not share one curve": N["SixSixAtlasId"] == EIGHT_B and I("SixSixDefect") >= 1,
    "seed 66 is one of the GN seeds trained further": 66 in FURTHER["GN"],
    "the orbit kept for no network state of the three ensembles is an eight-shaped orbit": all(I(k + "FF") == 0 for k in ("GU", "GN", "BH")),
    "Lagrange sweep: every eight-shaped orbit kept at a checkpoint is Simo's figure-eight": I("SwLFeightVb") == I("SwLFeight") > 0,
    "perturbed figure-eight choreography, 2%: the solver returns both eight-shaped orbits, Simo's more often": I("FFaShFVb") > I("FFaShFVa") > 0,
    "the BHH training orbit is the refined solution of GU seed 15 of the released table": BHH_FROM_GU15,
    "the seeds of the two sweeps follow the stated rules": SWEEP_RULE_L and SWEEP_RULE_B,
    "the seeds trained further have an orbit within 10% less often than the other seeds, in every ensemble": all(I(k + "FurtherWTen") * I(k + "RestN") < I(k + "RestWTen") * I(k + "Further") for k in ("GU", "GN", "BH")),
    "GN seed 17 (network trained for the revision): a Lagrange orbit within 10%": N["SeventeenFam"] == "Lagrange" and Fl("SeventeenRef") < 10,
    "figure-eight data: the protocol, the refinement of the notebook and the run of the submission all give the orbit A6": N["FeId"] == N["FeNbId"] == N["FeSubId"] == "A6",
    "catalogued BHH-like orbits: A5, A6, A7, S4 (GU); A5, A6, A7, A9 (BHH data); A5, A6, A7, A9, S4 (three ensembles)":
        set(ST["GU"][ST["GU"].family == "Broucke"].id) == {"A5", "A6", "A7", "S4"} and set(ST["BH"][ST["BH"].family == "Broucke"].id) == {"A5", "A6", "A7", "A9"}
        and set(pd.concat([ST[k][ST[k].family == "Broucke"] for k in ST]).id) == {"A5", "A6", "A7", "A9", "S4"},
    "BHH data: the BHH-like orbits kept lie at T* 7.3-17.1 and |L*| 0.78-1.08 (caption of the invariant map)":
        ST["BH"][ST["BH"].family == "Broucke"].T_star.between(7.3, 17.1).all() and ST["BH"][ST["BH"].family == "Broucke"].L_star.abs().between(0.78, 1.08).all(),
}
bad = [k for k, v in CHECKS.items() if not v]
log("=" * 100); log(f"9. WORDING CHECKS: {len(CHECKS) - len(bad)} of {len(CHECKS)} hold" + ("" if not bad else "; FAILED: " + "; ".join(bad)))
assert not bad, bad

with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
    fh.write("% generated by make_paper_numbers.py -- do not edit by hand\n")
    for k in sorted(N): fh.write(f"\\newcommand{{\\N{k}}}{{{N[k]}}}\n")
with open(os.path.join(RES, "paper_numbers.txt"), "w") as fh: fh.write("\n".join(LOG) + "\n")
print(len(N), "macros ->", os.path.join(OUT, "numbers.tex"))
