"""How much do the results depend on the collision limit of the protocol (D_MIN = 0.01)?

The limit enters in three places, all through the constant D_MIN of baseline_protocol.py and symdist.py:
  1. an attempt is abandoned when two bodies are closer than D_MIN at a step of the integrator;
  2. a finished attempt is accepted only if no two bodies come closer than D_MIN along the orbit;
  3. a copy of an accepted orbit, or a closed-form Euler / Lagrange orbit, is admitted only if it respects D_MIN.
This script repeats the whole chain (protocol -> closed-form orbits -> shooting solution -> orbit kept) with another
value of D_MIN, in a copy of the code (folder collision_limit_<value>/; nothing else in this folder is changed), and
compares the result with results/ of this folder, state by state. It is run for
  B and B'            all 100 states;
  A_GU, A_GN, A_BHH   the states on which a statement of the paper could change: those for which the protocol keeps
                      no orbit within 10%, those without a shooting solution, and those whose shooting solution is
                      BHH-like (option "full": all 100 states; about 5 h on 2 cores for the three ensembles).
Lowering the limit can only add orbits: an attempt that never meets the limit runs identically with a lower one, so
every solution accepted with 0.01 is accepted, unchanged, with the lower limit, and more copies and closed-form orbits
become admissible. The distance of the orbit kept can therefore only decrease, and the ensemble states that are not
run keep their orbit within 10% and their shooting solution (which may be replaced by a nearer orbit; counts within
5% and families are therefore given only for the sets run in full). Both parts are tested here for every state that
is run: the distance (tolerance 5e-4, the accuracy of the search for the nearest point), and, for the ensembles, every
single attempt against results/attempts_<set>.csv.gz (an attempt that does not end with a collision under 0.01 must
end identically under the other limit, and an accepted solution must be identical in every stored digit).
For B the summary also gives the states whose three bodies are initially at least 0.1 apart, and the attempts that end
with a collision at the first integration (the test of N. Kollias, 21 Nov 2026).

Output: collision_limit_<value>/summary.txt (also printed) and collision_limit_<value>/per_state.csv.
Usage (inside the baseline folder):   python3 collision_limit.py [value] [nproc] [trial] [full] [sets=A_GU,A_GN,A_BHH,B,B_clean]
        defaults: value 1e-4, nproc 2, all five sets.  "trial": three states of B only (two minutes).  Resumable.
        With 1e-4 on 2 cores: the ensemble states 15 minutes, B 20 minutes, B' 65 minutes (three of its states take
        more than ten minutes each: without the limit of 0.01 the solver follows tight binaries).
"""
import os, sys, csv, json, gzip, shutil, subprocess
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]; TRIAL = "trial" in args; FULL = "full" in args; ONLY = [a[5:].split(",") for a in args if a.startswith("sets=")]
args = [a for a in args if a not in ("trial", "full") and not a.startswith("sets=")]
VALUE = float(args[0]) if args else 1e-4; NPROC = int(args[1]) if len(args) > 1 else 2
W = os.path.join(HERE, f"collision_limit_{VALUE:g}" + ("_trial" if TRIAL else ""))
CODE = ["baseline_protocol.py", "fast_flow.py", "symdist.py", "symmetric_solutions.py", "homographic.py", "classify_orbits.py"]
STATES = {"A_GU": "A_GU", "A_GN": "A_GN", "A_BHH": "A_BHH", "B": "B_random", "B_clean": "B_random_clean"}          # set -> states file
if ONLY: STATES = {k: v for k, v in STATES.items() if k in ONLY[0]}
TOL = 5e-4

def patch(path, old, new):
    s = open(path).read()
    if new in s: return
    assert s.count(old) == 1, (path, old)
    open(path, "w").write(s.replace(old, new))

def sh(*cmd):
    print("   $", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=W, check=True, stdout=subprocess.DEVNULL)

def labels_to_run(name):
    old = pd.read_csv(os.path.join(HERE, "results", f"orbits_{name}.csv"))
    if TRIAL: return ["rand:3", "rand:4", "rand:17"] if name == "B" else []
    if name.startswith("A_") and not FULL:
        return old[~((old.closed == 1) & (old.refine < 0.10)) | (old.closed_shooting != 1) | (old.family_shooting == "Broucke")].label.tolist()
    return old.label.tolist()

# ---------------------------------------------------------------- 1. the copy of the code with the other limit
os.makedirs(os.path.join(W, "states"), exist_ok=True); os.makedirs(os.path.join(W, "results"), exist_ok=True)
for f in CODE: shutil.copy(os.path.join(HERE, f), os.path.join(W, f))          # always the current code
patch(os.path.join(W, "baseline_protocol.py"), "CLOS_TOL, D_MIN, REL_MAX = 1e-8, 0.01, 2.0", f"CLOS_TOL, D_MIN, REL_MAX = 1e-8, {VALUE!r}, 2.0")
patch(os.path.join(W, "symdist.py"), "T_LO, T_HI, D_MIN = 0.3, 5.0, 0.01", f"T_LO, T_HI, D_MIN = 0.3, 5.0, {VALUE!r}")

# ---------------------------------------------------------------- 2. the chain, for the states to run
todo = {}
for name, sfile in STATES.items():
    lab = labels_to_run(name)
    if not lab: continue
    todo[name] = lab
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "states", sfile + ".csv"))) if r["label"] in set(lab)]
    with open(os.path.join(W, "states", sfile + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "z0"]); w.writeheader(); w.writerows(rows)
    gz = os.path.join(W, "results", f"attempts_{name}.csv.gz")
    if not os.path.exists(gz):
        print(f"{name}: {len(lab)} states with D_MIN = {VALUE:g}", flush=True)
        sh("baseline_protocol.py", "run", f"states/{sfile}.csv", f"results/protocol_{name}.csv", "all", str(NPROC), f"results/attempts_{name}.csv")
        with open(os.path.join(W, "results", f"attempts_{name}.csv"), "rb") as fi, gzip.open(gz, "wb") as fo: shutil.copyfileobj(fi, fo)
        os.remove(os.path.join(W, "results", f"attempts_{name}.csv"))
orb = lambda n: os.path.join(W, "results", f"orbits_{n}.csv"); pro = lambda n: os.path.join(W, "results", f"protocol_{n}.csv")
if any(not os.path.exists(orb(n)) or os.path.getmtime(orb(n)) < os.path.getmtime(pro(n)) for n in todo):
    sh("homographic.py"); sh("symmetric_solutions.py", str(NPROC)); sh("classify_orbits.py", str(NPROC))

# ---------------------------------------------------------------- 3. comparison with the results of this folder (D_MIN = 0.01)
out = []; per_state = []; attempts_note = []
def say(s=""): out.append(s); print(s, flush=True)
say(f"Collision limit D_MIN = {VALUE:g} instead of 0.01 (guard, acceptance, admissible copies and closed-form orbits)")
say(f"{'':8s} {'states':>6s} {'run':>4s} | {'shooting solver closes':>24s} | {'orbit kept within 10%':>23s} | {'within 20%':>13s} | largest increase of a distance")
say(f"{'set':8s} {'':6s} {'':4s} | {'0.01':>11s} {VALUE:>12g} | {'0.01':>10s} {VALUE:>12g} | {'0.01':>5s} {VALUE:>7g} |")
for name in todo:
    old = pd.read_csv(os.path.join(HERE, "results", f"orbits_{name}.csv")).set_index("label")
    new = pd.read_csv(os.path.join(W, "results", f"orbits_{name}.csv")).set_index("label")
    assert set(new.index) == set(todo[name]), name
    worst = 0.0
    for lab, o in old.iterrows():
        n = new.loc[lab] if lab in new.index else o
        if lab in new.index:          # lowering the limit can only add
            assert n.closed_shooting >= o.closed_shooting and n.closed >= o.closed, (lab, "an orbit was lost")
            if o.closed == 1: worst = max(worst, n.refine - o.refine)
            if o.closed_shooting == 1: worst = max(worst, n.refine_shooting - o.refine_shooting)
        per_state.append(dict(set=name, label=lab, run=int(lab in new.index),
                              shooting_old=o.closed_shooting, shooting_new=n.closed_shooting, family_shooting_old=o.family_shooting, family_shooting_new=n.family_shooting,
                              id_shooting_new=n.id_shooting, refine_shooting_old=o.refine_shooting, refine_shooting_new=n.refine_shooting,
                              kept_old=o.closed, kept_new=n.closed, family_old=o.family, family_new=n.family, id_new=n.id, refine_old=o.refine, refine_new=n.refine,
                              source_new=n.source, d_min_new=n.d_min, closure_ref_new=n.closure_ref))
    assert worst < TOL, (name, worst)
    fa = os.path.join(HERE, "results", f"attempts_{name}.csv.gz")
    if os.path.exists(fa):          # every single attempt, against the attempts of this folder
        a0 = pd.read_csv(fa); a1 = pd.read_csv(os.path.join(W, "results", f"attempts_{name}.csv.gz")); a0 = a0[a0.label.isin(set(a1.label))]
        m = a0.merge(a1, on=["label", "T_guess"], suffixes=("_old", "_new")); assert len(m) == len(a1) == 151 * len(new), (name, len(m), len(a1))
        acc = m.outcome_old == "accepted"; col = m.reason_old.fillna("") == "collision"
        same = all(((m.loc[acc, c + "_old"].astype(str) == m.loc[acc, c + "_new"].astype(str)) | (m.loc[acc, c + "_old"].isna() & m.loc[acc, c + "_new"].isna())).all()
                   for c in a0.columns if c not in ("label", "T_guess"))
        assert same, (name, "an accepted solution changed")
        assert ((m.outcome_old == m.outcome_new) & (m.reason_old.fillna("") == m.reason_new.fillna("")))[~col].all(), (name, "an attempt without collision ended differently")
        attempts_note.append(f"{name:8s} {len(m):6d} attempts: {int(acc.sum())} accepted with 0.01, all accepted and identical with {VALUE:g}; {int((~col).sum())} do not end with a collision "
                             f"with 0.01, all end identically; of the {int(col.sum())} that do, {int((m.outcome_new == 'accepted')[col].sum())} are accepted with {VALUE:g}")
    p = pd.DataFrame([r for r in per_state if r["set"] == name])
    w = lambda col, x: int(((p[f"kept_{col}"] == 1) & (p[f"refine_{col}"] < x)).sum())
    say(f"{name:8s} {len(p):6d} {len(new):4d} | {int(p.shooting_old.sum()):11d} {int(p.shooting_new.sum()):12d} | {w('old', .10):10d} {w('new', .10):12d} | {w('old', .20):5d} {w('new', .20):7d} | {worst:+.1e}")
p = pd.DataFrame(per_state); p.to_csv(os.path.join(W, "per_state.csv"), index=False)
if attempts_note:
    say(); say("Attempt by attempt, for the ensemble states that were run (151 attempts per state)")
    for l in attempts_note: say(l)
say()
say("Sets run in full: families of the shooting solutions (L / E / BHH-like / figure-eight / other), median of their distance")
for name in todo:
    q = p[p.set == name]
    if q.run.min() == 0: continue
    for tag, col in (("0.01", "old"), (f"{VALUE:g}", "new")):
        c = q[q[f"shooting_{col}"] == 1]; f = c[f"family_shooting_{col}"].value_counts()
        say(f"{name:8s} {tag:>6s}: {int(f.get('Lagrange', 0))} / {int(f.get('Euler', 0))} / {int(f.get('Broucke', 0))} / {int(f.get('figure-eight', 0))} / {int(f.get('other', 0))}"
            f"   median {100 * c[f'refine_shooting_{col}'].median():.1f}%   within 10%: {int((c[f'refine_shooting_{col}'] < .10).sum())}")
    b = q[(q.shooting_new == 1) & (q.family_shooting_new == "Broucke")]
    say(f"{'':8s} BHH-like shooting solutions with D_MIN = {VALUE:g}: {b.id_shooting_new.value_counts().to_dict()}, smallest distance {100 * b.refine_shooting_new.min():.1f}%")
say()
say("Smallest initial separation of two bodies, and states in which every pair is at least 0.1 apart")
for name, sfile in STATES.items():
    r = np.array([json.loads(x["z0"]) for x in csv.DictReader(open(os.path.join(HERE, "states", sfile + ".csv")))])[:, :6].reshape(-1, 3, 2)
    m = np.min([np.linalg.norm(r[:, i] - r[:, j], axis=1) for i, j in ((0, 1), (0, 2), (1, 2))], axis=0)
    say(f"{name:8s} smallest {m.min():.4f}   median {np.median(m):.4f}   at least 0.1: {int((m >= 0.1).sum())} of {len(m)}")
say()
if "B" in todo:          # the random states whose three bodies are initially at least 0.1 apart
    st = {r["label"]: np.array(json.loads(r["z0"]))[:6].reshape(3, 2) for r in csv.DictReader(open(os.path.join(HERE, "states", "B_random.csv")))}
    sep = {l: min(np.linalg.norm(r[i] - r[j]) for i, j in ((0, 1), (0, 2), (1, 2))) for l, r in st.items()}
    q = p[p.set == "B"]; q = q[q.label.map(lambda l: sep[l] >= 0.1)]; a = pd.read_csv(os.path.join(W, "results", "attempts_B.csv.gz"))
    c = a[a.label.isin(set(q.label)) & (a.reason == "collision") & (a.outcome == "abandon_first")]
    say(f"B, initial separation of every pair >= 0.1: {len(q)} of {len(sep)} states (all run: {bool(q.run.min())}); the shooting solver closes {int(q.shooting_old.sum())} with 0.01 and {int(q.shooting_new.sum())} with {VALUE:g}; "
        f"orbit kept within 10%: {int(((q.kept_old == 1) & (q.refine_old < .10)).sum())} and {int(((q.kept_new == 1) & (q.refine_new < .10)).sum())}")
    if len(c): say(f"   with {VALUE:g}, attempts of these states that end with a collision at the first integration: {len(c)}, from {c.label.nunique()} states "
                   f"(initial separation {min(sep[l] for l in c.label.unique()):.6f} to {max(sep[l] for l in c.label.unique()):.6f})")
    say()
k = p[(p.run == 1) & (p.kept_new == 1) & (p.source_new == "shooting")]
say(f"Kept shooting orbits of the states that were run: {len(k)}; closest approach of two bodies below 0.01 for {int((k.d_min_new < 0.01).sum())} of them "
    f"(smallest {k.d_min_new.min():.5f}); largest closure error at 1e-13/1e-15: {k.closure_ref_new.max():.1e}")
g = p[(p.run == 1) & (p.kept_new == 1) & (p.refine_new < .10) & ~((p.kept_old == 1) & (p.refine_old < .10))]
say(f"States that gain an orbit within 10%: {len(g)}" + ("" if g.empty else ": " + ", ".join(
    f"{r.label} ({r.id_new}, {100 * r.refine_new:.1f}%" + (f", closest approach {r.d_min_new:.4f})" if r.source_new == "shooting" else ")") for r in g.itertuples())))
open(os.path.join(W, "summary.txt"), "w").write("\n".join(out) + "\n")
