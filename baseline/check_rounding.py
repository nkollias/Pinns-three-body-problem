"""Does a change in the last bit of the starting state change what the shooting protocol does?

One network state and its 151 attempts (initial periods 0.50, 0.52, ..., 3.50), three times:
    A   the state as it is
    B   the state as it is, once more        -> must be identical to A: on one machine the protocol is deterministic
    C   the state with ONE coordinate (x1) moved by one unit in the last place: a relative change of about 1e-17
The script prints how many of the 151 attempts end differently in C (accepted in A and not in C, or the reverse) and
the orbits (T*) found. Nothing else differs between A and C: same machine, same code, same libraries, float64 throughout.
On another computer the numbers will not be the same as here; the effect is.
Usage (inside the baseline folder):  python3 check_rounding.py [label ...]      default GU:1 GU:2 GU:3; about 10 s per state
"""
import os, sys, csv, json
import numpy as np
BASE = os.environ.get("BASELINE_DIR") or os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, BASE)
import baseline_protocol as bp

def attempts(label, z):
    res = bp.run_state((label, z, True))
    return [(a["T_guess"], a["outcome"], a["reason"], a.get("T", ""), a.get("z", "")) for a in res["attempts"]], res["all_T_star"]

if __name__ == "__main__":
    for label in sys.argv[1:] or ["GU:1", "GU:2", "GU:3"]:
        f = os.path.join(BASE, "states", "A_" + label.split(":")[0] + ".csv")
        z0 = np.array(json.loads(next(r for r in csv.DictReader(open(f)) if r["label"] == label)["z0"]))
        z1 = z0.copy(); z1[0] = np.nextafter(z1[0], np.inf)
        A, orbA = attempts(label, z0); B, _ = attempts(label, z0); C, orbC = attempts(label, z1)
        accA = [a[1] == "accepted" for a in A]; accC = [c[1] == "accepted" for c in C]
        flips = [A[i][0] for i in range(len(A)) if accA[i] != accC[i]]
        print(f"{label}:  x1 = {float(z0[0])!r} -> {float(z1[0])!r}   (change / |state| = {abs(z1[0] - z0[0]) / np.linalg.norm(z0):.1e})")
        print(f"   A and B identical in every attempt (outcome, period, refined state): {A == B}")
        print(f"   accepted attempts: A {sum(accA)}, C {sum(accC)};  attempts that end differently: {len(flips)} of {len(A)}, at initial periods {flips}")
        print(f"   orbits found (T*): A {orbA}")
        print(f"                      C {orbC}")
