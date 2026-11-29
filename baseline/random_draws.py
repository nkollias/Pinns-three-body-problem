"""The two sets of random states: how many draws they took, and the condition of B' on the other states.

Set B  : 100 random bound states at the scale of the network states (baseline_protocol.random_states).
Set B' : the same rule with one more condition: the state's own trajectory has no two bodies closer than 0.01 at
         t = 0 nor up to t = 3.5 (baseline_protocol.has_near_collision).
1. The two sets are drawn again (same seed, same order of the random numbers) and must reproduce states/B_random.csv
   and states/B_random_clean.csv exactly; the number of draws and of bound draws (E < 0) is recorded.
2. The condition of B' is applied, with the same function, to the 300 network states of the three ensembles and to
   the states of B.
Output: results/random_draws.json (read by make_paper_numbers.py; it records the checksums of the state files it was
computed from, which do not depend on the line endings of the files) and the lines printed here (tests/random_draws.txt
of the package).
Usage (inside the baseline folder):  python3 random_draws.py          a few minutes (1,562 integrations at 1e-12/1e-14)
"""
import os, sys, csv, json, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import baseline_protocol as bp
ST = lambda n: os.path.join(HERE, "states", n + ".csv")
load = lambda n: [(r["label"], np.array(json.loads(r["z0"]))) for r in csv.DictReader(open(ST(n)))]
ENS = ("A_GU", "A_GN", "A_BHH")

if __name__ == "__main__":
    out = {}
    print("1. The draws (seed 2026)")
    for clean, name in ((False, "B_random"), (True, "B_random_clean")):
        rows, draws, bound = bp.random_states([ST(n) for n in ENS], clean=clean)
        stored = load(name); same = len(stored) == len(rows) and all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(rows, stored))
        assert same, f"states/{name}.csv is not reproduced"
        out[name] = dict(states=len(rows), draws=draws, bound=bound, unbound=draws - bound, reproduced=bool(same))
        print(f"   {name:15s} {draws} draws, {bound} bound (E < 0), {draws - bound} unbound; kept {len(rows)}; the stored file is reproduced exactly: {same}", flush=True)
    print("2. The condition of B' (no two bodies closer than 0.01 at t = 0 nor up to t = 3.5) on the other states")
    out["condition"] = {}
    for n in ENS + ("B_random",):
        S = load(n); ok = [l for l, z in S if not bp.has_near_collision(z)]
        out["condition"][n] = dict(states=len(S), satisfy=len(ok), fail=sorted(set(l for l, _ in S) - set(ok), key=lambda l: int(l.split(":")[1])))
        print(f"   {n:9s} {len(ok)} of {len(S)} states satisfy it", flush=True)
    out["network_states_satisfy"] = sum(out["condition"][n]["satisfy"] for n in ENS)
    print(f"   network states: {out['network_states_satisfy']} of {sum(out['condition'][n]['states'] for n in ENS)}")
    # checksum of each file with CRLF line endings (those written by Python's csv module), whatever the line endings of the
    # copy read here: git may store or check out the same file with LF
    crlf = lambda b: b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    out["sha256"] = {n: hashlib.sha256(crlf(open(ST(n), "rb").read())).hexdigest() for n in ENS + ("B_random", "B_random_clean")}
    json.dump(out, open(os.path.join(HERE, "results", "random_draws.json"), "w"), indent=1)
    print("-> results/random_draws.json")
