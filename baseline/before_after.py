"""Before / after table of the numbers of the paper (17 Nov 2026).
Before = the package of the morning: shooting only, distance to the initial condition that the solver returned.
After  = the final rule: nearest of the shooting solution and the closed-form Euler and Lagrange orbits, distance to
         the orbit itself.
Usage: python3 before_after.py numbers_before.tex numbers_after.tex > ALLAGES_prin_meta.txt"""
import re, sys
def load(f): return dict(re.findall(r"\\newcommand\{\\N([A-Za-z]+)\}\{(.*)\}", open(f).read()))
A, B = load(sys.argv[1]), load(sys.argv[2])
def clean(v): return v.replace("\\times10^{", "e").replace("}", "").replace("\\%", "%").replace("---", "-").replace("--", "-")
def row(lab, keys, keys_after=None, w=46):
    a = " / ".join(clean(A.get(k, "?")) for k in keys); b = " / ".join(clean(B.get(k, "?")) for k in (keys_after or keys))
    print(f"  {lab:{w}s} {a:>26s}   ->  {b:<26s}" + ("" if a != b else "   (ίδιο)"))
E3 = ("GU", "GN", "BH")
print("ΤΙ ΑΛΛΑΞΕ ΣΤΟΥΣ ΑΡΙΘΜΟΥΣ ΣΕ ΣΧΕΣΗ ΜΕ ΤΟ ΠΑΚΕΤΟ ΤΟΥ ΠΡΩΙΟΥ (17 Νοεμβρίου 2026)")
print("Πριν = πακέτο του πρωιού: μόνο shooting, απόσταση από τις αρχικές συνθήκες που επέστρεψε ο solver.")
print("Μετά = τελικός κανόνας: κοντινότερη τροχιά από λύση shooting, προβολή Euler, προβολή Lagrange·")
print("       η απόσταση μετριέται από την ίδια την τροχιά (κοντινότερο σημείο της).")
print("Όπου υπάρχουν τρεις τιμές: GU / GN / δεδομένα BHH.  Οι αριθμοί βγαίνουν από τα δύο numbers.tex.\n")
print("1. ΤΑ ΤΡΙΑ ENSEMBLES (Πίνακες 3, 5 και 11)")
for lab, suf in (("Lagrange", "FL"), ("Euler", "FE"), ("BHH-like", "FB"), ("Other", "FO"), ("Not closed", "FN"), ("Κατάσταση με τροχιά (από 100)", "Closed"),
                 ("Τροχιά εντός 5%", "WFive"), ("Τροχιά εντός 10%", "WTen"), ("Διάμεση απόσταση (%)", "RefAll"),
                 ("Μέση απόσταση Lagrange (%)", "RefMeanL"), ("Μέση απόσταση Euler (%)", "RefMeanE"), ("Μέση απόσταση BHH-like (%)", "RefMeanB"), ("Μέση απόσταση other (%)", "RefMeanO"),
                 ("Cross-family (%)", "CrossFam")):
    row(lab, [k + suf for k in E3])
print("\n2. ΟΙ ΔΥΟ ΕΛΕΓΧΟΙ chi^2 (Πίνακες 4 και 6)")
for t, nm in (("TInit", "GU - GN"), ("TData", "Lagrange - BHH data")):
    row(f"{nm}: chi^2(3)", [t + "ChiThree"]); row(f"{nm}: p", [t + "P"]); row(f"{nm}: Cramer V", [t + "V"]); row(f"{nm}: ίδια οικογένεια (από 100 seeds)", [t + "Same"])
    row(f"{nm}: L->άλλο / άλλο->L", [t + "Lout", t + "Lin"]); row(f"{nm}: McNemar p", [t + "McN"])
print("\n3. BASELINE (Πίνακας 9)")
print("  Στήλες 2-6 του πίνακα = ο shooting solver μόνος του: κλείνει / διάμεση απόσταση % / εντός 5% / εντός 10%.")
print("  Τελευταία στήλη (νέα) = τροχιά που κρατάμε, εντός 10%.")
SETS = [("GU", "Δίκτυα GU"), ("GN", "Δίκτυα GN"), ("BH", "Δίκτυα, δεδομένα BHH"), ("Bq", "Τυχαίες B"), ("Bc", "Τυχαίες B'")]
for o, nm in (("LL", "Lagrange"), ("BB", "BHH"), ("FF", "fig-8")):
    SETS += [(o + c, f"{nm} +{p}%") for c, p in zip("abcdef", (2, 5, 10, 20, 40, 60))]
for k, nm in SETS:
    row(f"{nm}: solver μόνος", [k + "Closed", k + "RefAll", k + "WFive", k + "WTen"], [k + "ShClosed", k + "ShRefAll", k + "ShWFive", k + "ShWTen"], 30)
print("  Τελευταία στήλη (τροχιά που κρατάμε, εντός 10%). Πριν: δεν υπήρχε (ίδια με τον solver).")
for o, nm in (("LL", "Lagrange + διαταραχή"), ("BB", "BHH + διαταραχή"), ("FF", "figure-eight + διαταραχή")):
    row(f"{nm} 2/5/10/20/40/60%", [o + c + "WTen" for c in "abcdef"], w=30)
row("Τυχαίες καταστάσεις B / B'", ["BqWTen", "BcWTen"], w=30); row("Fisher δίκτυα - τυχαίες: μέγιστο p", ["FisherRandMax"], w=36)
print("  Χωρίς solver: καταστάσεις ελέγχου εντός 10% από τροχιά Euler: " + B.get("CtrlEulerTen", "?") + " από " + B.get("CtrlStates", "?") +
      f"· δίκτυα: {B.get('GUTenE')} / {B.get('GNTenE')} / {B.get('BHTenE')} από 100.")
print("\n4. EPOCH SWEEP, ΔΕΔΟΜΕΝΑ LAGRANGE (Πίνακας 7): Lagrange / Euler / BHH-like / other / not closed")
for nm, ep in zip("ABCDE", ("2e4", "4e4", "6e4", "8e4", "16e4")): row(f"{ep} εποχές", ["SwL" + nm + f for f in "LEBON"])
row("Διάμεση απόσταση 4e4 / 16e4 (%)", ["SwLRefB", "SwLRefE"]); row("BHH-like(4e4) -> Lagrange(16e4)", ["SwLTrBtoL"]); row("Euler(4e4) -> Euler(16e4)", ["SwLTrEtoE"]); row("Euler(4e4) -> other(16e4)", ["SwLTrEtoO"])
print("\n5. EPOCH SWEEP, ΔΕΔΟΜΕΝΑ BHH (Πίνακας 8): Lagrange / Euler / BHH-like / other / not closed")
for nm, ep in zip("ABCDE", ("2e4", "4e4", "6e4", "8e4", "16e4")): row(f"{ep} εποχές", ["SwB" + nm + f for f in "LEBON"])
row("Lagrange(4e4) -> Lagrange(16e4)", ["SwBTrLtoL"]); row("BHH-like(4e4) -> BHH-like(16e4)", ["SwBTrBtoB"]); row("Euler(4e4) -> Euler(16e4)", ["SwBTrEtoE"])
print("\n6. ΟΙ ΔΥΟ ΜΕΜΟΝΩΜΕΝΕΣ ΠΕΡΙΠΤΩΣΕΙΣ ΚΑΙ ΑΛΛΑ")
row("fig-8 data -> A6, % (Πίν. 9 / notebook)", ["FeRef", "FeNbRef"]); row("seed 66 (GN): τροχιά που κρατάμε, απόσταση %", ["SixSixId", "SixSixRef"])
print(f"  {'seed 66 (GN): figure-eight, απόσταση %':46s} {clean(A.get('SixSixOrig', '?')) + ' (από αρχικές συνθήκες solver)':>26s}   ->  {clean(B.get('SixSixFe', '?'))} (από την τροχιά)")
if "LagBroRefLo" not in A:          # the morning version had the range per ensemble only
    A["LagBroRefLo"] = f"{min(float(A['GURefLoB']), float(A['GNRefLoB'])):.1f}"; A["LagBroRefHi"] = f"{max(float(A['GURefHiB']), float(A['GNRefHiB'])):.1f}"
row("BHH-like από δεδομένα Lagrange: απόσταση %", ["LagBroRefLo", "LagBroRefHi"]); row("BHH-like από τυχαίες B': πλήθος / ελάχιστη %", ["BcFB", "RandBroMin"], ["BcShFB", "RandBroMin"])
row("Τροχιές στον έλεγχο σχήματος", ["ShapeOrbits"]); row("  ίδιο ζεύγος (T*,|L*|): μέγιστη απόσταση", ["ShapeWithin"]); row("  διαφορετικό ζεύγος: ελάχιστη απόσταση", ["ShapeBetween"])
row("Euler με μεσαίο το σώμα 2 / όλες οι Euler", ["EulerMidTwo", "EulerAll"])
row("Μέγιστο σφάλμα κλεισίματος (1e-13/1e-15)", ["ClosRefMax"])
print("\n7. ΣΤΟ ABSTRACT")
print(f"  «εντός 10% για {A.get('GNWTen')}-{A.get('GUWTen')} από 100 seeds, έναντι το πολύ {A.get('BcWTen')} από 100 τυχαίες»   ->   «{B.get('AllWTenLo')}-{B.get('AllWTenHi')} από 100, έναντι το πολύ {B.get('BcWTen')}»")
print(f"  p (δεδομένα) {clean(A.get('TDataP'))} -> {clean(B.get('TDataP'))}, V {A.get('TDataV')} -> {B.get('TDataV')}·  p (Glorot) {A.get('TInitP')} -> {B.get('TInitP')}, V {A.get('TInitV')} -> {B.get('TInitV')}")
