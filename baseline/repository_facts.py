"""Facts read from the public repository (github.com/nkollias/pinns-three-body-problem, commit 260a0ab of 2026-08-19)
on which statements of the revised paper and of the response letter rest. No training is run.

    python3 -I repository_facts.py REPOSITORY [SUBMISSION_FIGURES]          (output of the package: tests/repository_facts.txt)

REPOSITORY            a clone of the repository
SUBMISSION_FIGURES    folder with the figures of the submitted version that are compared with the repository (default: the
                      folder submission_figures beside this script): fig_orbit_glorot_uniform.png, fig_orbit_glorot_normal.png
                      (Figure 1), fig_bhh_pinn_solution.png, fig_bhh_extrapolated_ics.png (Figure 7) and
                      fig_bhh_orbits_gallery_submission.png (Figure 6, taken from the submitted PDF with pdfimages)

1. Section 4.1: Table 2 of the submission is the printed result of the two notebooks of folder 05; their settings; the panels
   of Figure 1 of the submission are not the figures stored in these notebooks.
2. Section 3.3 and supplement: the value of the trainable parameter C at the end of the run.
3. Section 4.4: the figure-eight-data run of the released notebook (folder 06, network seed 22) and the fifteen further runs.
4. Ensembles: versions, seeds, and what the notebooks say about the additional training.
5. Figure 6(f) of the submission: which image of the repository it is.
6. Figure 7 of the submission against the figures of the released notebook.
The notebooks are only read (JSON); nothing in them is executed. Needs numpy, scipy, pillow.
"""
import json, re, sys, os, io, base64, glob
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
if len(sys.argv) < 2: raise SystemExit(__doc__)
REPO = sys.argv[1]; FIGS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "submission_figures")
FIG6 = os.path.join(FIGS, "fig_bhh_orbits_gallery_submission.png")
def nb(rel): return json.load(open(os.path.join(REPO, rel), encoding="utf-8"))
def text(c): return "\n".join("".join(o["text"]) for o in c.get("outputs", []) or [] if "text" in o)
def alltext(n): return "\n".join(text(c) for c in n["cells"] if c["cell_type"] == "code")
def allsrc(n): return "\n".join("".join(c["source"]) for c in n["cells"] if c["cell_type"] == "code")
def pngs(n):
    out = []
    for i, c in enumerate(n["cells"]):
        k = 0
        for o in c.get("outputs", []) or []:
            b = o.get("data", {}).get("image/png")
            if b: out.append((i, k, base64.b64decode("".join(b) if isinstance(b, list) else b))); k += 1
    return out
def val(t, label): return re.search(re.escape(label) + r"\s*:\s*([-+0-9.eE]+)", t).group(1)
def line(src, pat):
    return [l.strip() for l in src.splitlines() if re.search(pat, l) and not l.strip().startswith("#")]
def rgb(b_or_path):
    im = Image.open(io.BytesIO(b_or_path)) if isinstance(b_or_path, bytes) else Image.open(b_or_path)
    return np.asarray(im.convert("RGB")).astype(int)
ok = []
def check(name, cond): ok.append((name, bool(cond))); print(f"   [{'ok' if cond else 'FAIL'}] {name}")

print("=" * 100); print("1. Section 4.1: Table 2 of the submission against the two notebooks of 05-Orbit_discovery_metrics"); print("=" * 100)
T2 = {"GU": dict(total="2.19e-01", data="2.14e-01", pde="4.50e-03", col="1.16e-04", eq=None, d12=0.345, d13=0.678, d23=0.334),
      "GN": dict(total="1.25e-01", data="1.22e-01", pde="3.54e-03", col=None, eq="1.03e-02", d12=0.498, d13=0.491, d23=0.500)}
N05 = {"GU": "05-Orbit_discovery_metrics/1 Glorot_Uniform/git_Glorot_uniform_from_Lagrange_to_Euler.ipynb",
       "GN": "05-Orbit_discovery_metrics/2 Glorot_Normal/git_Glorot_Normal_from_Lagrange_to_Lagrange.ipynb"}
IMG = {}
for k, rel in N05.items():
    n = nb(rel); t = alltext(n); s = allsrc(n); same = 0; tot = 0
    got = dict(total=val(t, "Final Training Loss"), data=val(t, "Data Loss"), pde=val(t, "PDE Residual Loss"), col=val(t, "Collinearity Measure"),
               eq=val(t, "Equilateral Measure"), d12=float(val(t, "d12")), d13=float(val(t, "d13")), d23=float(val(t, "d23")))
    print(f"{k}: {rel}")
    for key, a in T2[k].items():
        if a is None: continue
        b = got[key]; same_here = (abs(a - b) < 5e-4) if isinstance(a, float) else (a == b); tot += 1; same += same_here
        print(f"      {key:6s} submission {a}   notebook {b}   {'same' if same_here else 'DIFFERENT'}")
    check(f"{k}: all {tot} numerical entries of Table 2 are the printed results of the notebook", same == tot)
    print("      settings in the notebook:"); [print("         ", l) for l in line(s, r"^\s*(seed|scale|endTime|activation|initializer|iterations|learning_rate|loss_weights|optimizer|eps|num_obs|noise_level)\s*=|np\.array\(\[-0\.2")]
    im = [b for i, j, b in pngs(n) if Image.open(io.BytesIO(b)).size == (702, 547)][0]; IMG[k] = im
    a = rgb(os.path.join(FIGS, {"GU": "fig_orbit_glorot_uniform.png", "GN": "fig_orbit_glorot_normal.png"}[k])); b = rgb(im)
    if a.shape == b.shape: print(f"      panel of Figure 1 in the submission against the figure stored in the notebook: mean |pixel difference| {np.abs(a - b).mean():.2f} (0 = same image)")
    else: print(f"      panel of Figure 1 in the submission {a.shape[1]}x{a.shape[0]} px, figure stored in the notebook {b.shape[1]}x{b.shape[0]} px: not the same image")
    check(f"{k}: the panel of Figure 1 of the submission is NOT the figure stored in this notebook (another execution)", a.shape != b.shape or np.abs(a - b).mean() > 1)

print(); print("=" * 100); print("2. Trainable C (Section 3.3, supplement): value at the end of the run"); print("=" * 100)
n = nb("04-noisy_data/3 pinn_no_ICs_and_trainable_variable/Trainable_variable_no_ICs/git_noisy_data_no_ICs_trainable_variable.ipynb"); t = alltext(n); s = allsrc(n)
[print("   ", l) for l in line(s, r"dde\.Variable|^\s*(iterations|learning_rate|loss_weights|seed|scale|activation|initializer)\s*=")]
C = float(re.search(r"final value of trainable variable C:.*numpy=([0-9.]+)", t).group(1)); tl = re.search(r"train loss:\s*([0-9.e+-]+)", t).group(1)
print(f"    printed: final value of trainable variable C = {C!r};  C^4 = {C ** 4:.3e};  train loss {tl} (the supplement reports 4.47e-03)")
check("C at the end of the 150,000 iterations is 16.89 and the train loss is the one of the supplement", abs(C - 16.892432950369663) < 1e-12 and tl == "4.47e-03")

print(); print("=" * 100); print("3. Section 4.4: the figure-eight-data run of the released notebook (seed 22) and the other released runs"); print("=" * 100)
rel = "06-Cross-family orbit discovery/git_Cross_family_orbit_discovery.ipynb"; n = nb(rel); t = alltext(n); s = allsrc(n)
[print("   ", l) for l in line(s, r"^\s*(seed|Init_net_seed|Global_seed|scale|endTime|layer_size|activation|initializer|iterations|learning_rate|wr|wd|optimizer|eps|num_obs|noise_level|T_guess)\s*=|t_test = ")]
st = re.findall(r"body_[123]\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", t); print("    network state at t = 0 (x, y, vx, vy per body):"); [print("       ", r) for r in st]
for lab in ("Refined period:", "Error norm:"): print("   ", [l.strip() for l in t.splitlines() if lab in l][0])
for lab in ("Invariant Period T*", "Angular Momentum Lz", "Energy  "): print("   ", [l.strip() for l in t.splitlines() if lab in l][0])
print("   ", [l.strip() for l in t.splitlines() if "Relative correction norm" in l][0])
E = float(re.search(r"Energy\s+:\s*([-0-9.]+)", t).group(1)); Lz = float(re.search(r"Angular Momentum Lz\s*:\s*([-0-9.e+]+)", t).group(1))
print(f"    |L*| = |Lz| |E|^(1/2) = {abs(Lz) * abs(E) ** 0.5:.4f}   (Broucke A6: T* = 9.651190, |L*| = 0.9415)")
P = [(i, j, b) for i, j, b in pngs(n) if Image.open(io.BytesIO(b)).size == (702, 547)]
for tag, (i, j, b) in zip(("network output and data (Figure 7a of the revision)", "refined orbit (Figure 7b of the revision)"), P): print(f"    figure stored with cell {i}: {tag}")
check("the notebook holds the network state to full precision, its settings and both figures", len(st) == 3 and len(P) == 2)
print("    other figure-eight-data runs in the repository (07-Periodic-orbit-discovery/01-From_Figure-8-to-BHH):")
rows = []
for p in sorted(glob.glob(os.path.join(REPO, "07-Periodic-orbit-discovery", "01-From_Figure-8-to-BHH", "*.ipynb"))):
    m = json.load(open(p, encoding="utf-8")); ss = allsrc(m); tt = alltext(m)
    seed = re.search(r"^\s*seed\s*=\s*(\d+)", ss, re.M).group(1); it = re.search(r"^\s*iterations\s*=\s*(\d+)", ss, re.M).group(1)
    opt = "adam" if line(ss, r'model\.compile\("adam"') else "AdamW"; Tr = re.search(r"Refined period:\s*([0-9.]+)", tt).group(1)
    rows.append((os.path.basename(p), seed, it, opt, Tr)); print(f"       {os.path.basename(p):58s} seed {seed:>3s}  iterations {it:>5s}  {opt:5s}  refined period {float(Tr):.4f}")
check("fifteen further figure-eight-data runs are released, with their seeds and budgets", len(rows) == 15)

print(); print("=" * 100); print("4. Ensembles: versions, seeds, additional training (notes and code of the three ensemble notebooks)"); print("=" * 100)
for p in sorted(glob.glob(os.path.join(REPO, "08-Seed_ensemble_experiments", "0[123]-*", "*.ipynb"))):   # the three ensembles; folder 04 holds the epoch sweeps
    m = json.load(open(p, encoding="utf-8")); print("  ", os.path.relpath(p, REPO))
    pip = "\n".join(text(c) for c in m["cells"][:5]); v = sorted(set(re.findall(r"Downloading ((?:deepxde|tensorflow|tf_keras)-[0-9.]+)", pip)))
    if v: print("      installed in the notebook:", ", ".join(v))
    src = "".join(m["cells"][8]["source"]); L = src.splitlines()
    [print("      ", l) for l in line(src, r"^\s*(sd|Global_seed|noise_seed|initializer|iterations|learning_rate|num_domain|num_boundary)\s*=")]
    i = [k for k, l in enumerate(L) if "model.train(iterations=iterations)" in l][0]; print("       lines after the training call (commented out in the released notebook):"); [print("          ", l) for l in L[i + 2:i + 9] if l.strip()]
    o = text(m["cells"][8]); [print("       printed:", l.strip()) for l in o.splitlines() if re.match(r"^(sum|norm) =", l)]
    md = "".join(m["cells"][0]["source"]); j = md.find("NOTES")
    if j > 0: print("       notes of the notebook:"); [print("          ", l) for l in md[j:md.find("***Observation", j)].splitlines() if l.strip()]
import csv
f = os.path.join(REPO, "08-Seed_ensemble_experiments", "02-Lagrange_Glorot_Uniform_100seeds", "robustness_Lagrange-GlorotUniform_full.csv")
lb = [(r["seed"], r["family"]) for r in csv.DictReader(open(f, encoding="utf-8-sig")) if "bfgs" in r["family"].lower()]; print("   rows of the GU table with a label containing 'bfgs':", lb)

print(); print("=" * 100); print("5. Figure 6(f) of the submission against the images of seed 50 in the repository (BHH-data ensemble)"); print("=" * 100)
def frame(a):
    g = a.sum(2) / 3 < 60; rows_ = np.where(g.sum(1) > 0.55 * a.shape[1])[0]; cols = np.where(g.sum(0) > 0.55 * a.shape[0])[0]
    return a[rows_.min():rows_.max() + 1, cols.min():cols.max() + 1]
g = rgb(FIG6); H, W = g.shape[:2]; pf = frame(g[int(H * 0.495):int(H * 0.905), int(W * 0.665):W]); res = {}
for nm in ("seed_0050_B_refined.png", "seed_0050_B2_refined.png", "seed_0050_B3_refined.png"):
    c = frame(rgb(os.path.join(REPO, "08-Seed_ensemble_experiments", "03-BHH_Glorot_Uniform_100seeds", "images", nm)))
    c = np.asarray(Image.fromarray(c.astype(np.uint8)).resize((pf.shape[1], pf.shape[0]), Image.LANCZOS)).astype(int)
    mA = (pf.max(2) - pf.min(2)) > 90; mB = (c.max(2) - c.min(2)) > 90; res[nm] = np.abs(pf - c).mean()
    print(f"    panel (f) against {nm:26s}: mean |pixel difference| {res[nm]:6.2f}; curves of the panel covered {100 * (mA & binary_dilation(mB, iterations=3)).sum() / mA.sum():5.1f}%")
r50 = [r for r in csv.DictReader(open(os.path.join(REPO, "08-Seed_ensemble_experiments", "03-BHH_Glorot_Uniform_100seeds", "robustness_BHH_GlorotUniform_full.csv"), encoding="utf-8-sig")) if r["seed"] == "50"]
for r in r50: print(f"    full table, seed 50: family {r['family']:3s} T = {float(r['T_refined']):.5f}  T* = {float(r['T_star']):.5f}  rel_norm {r['rel_norm']}")
print("    label under panel (f) in the submission: T = 2.10211, T* = 7.32742, |L*| = 0.78378, Delta IC = 10.4%")
check("panel (f) is the image of the second refinement of seed 50 (seed_0050_B2_refined.png), under the values of the first", res["seed_0050_B2_refined.png"] < 0.01 and min(res["seed_0050_B_refined.png"], res["seed_0050_B3_refined.png"]) > 5 and abs(float(r50[0]["T_refined"]) - 2.10211) < 1e-5)

print(); print("=" * 100); print("6. Figure 7 of the submission against the figures of the released notebook (seed 22)"); print("=" * 100)
for fn, (i, j, b) in zip(("fig_bhh_pinn_solution.png", "fig_bhh_extrapolated_ics.png"), P):
    a = rgb(os.path.join(FIGS, fn)); c = rgb(b)
    print(f"    {fn}: {a.shape[1]}x{a.shape[0]} px; notebook figure {c.shape[1]}x{c.shape[0]} px; " + (f"mean |pixel difference| {np.abs(a - c).mean():.2f}" if a.shape == c.shape else "different size"))
print("    (the submission's panels are another run: its seed is not recorded; panel (b) carries the title 'Numerical with pinn ICs')")
print(); print("SUMMARY:", sum(v for _, v in ok), "of", len(ok), "checks passed"); sys.exit(0 if all(v for _, v in ok) else 1)
