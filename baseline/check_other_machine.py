"""The three ensembles once more: the whole pipeline, and the exact comparison with the results of this folder.

Two uses.
  Another machine     python3 check_other_machine.py [nproc] [trial]
                      the same states on another computer; written to other_machine/
  The last bit        python3 check_other_machine.py [nproc] [trial] lastbit
                      on any computer, every state with ONE coordinate (x1) moved by one unit in the last place, a
                      relative change of about 1e-17; written to last_bit/. Run on the machine that produced
                      results/, this isolates the effect of rounding: same code, same libraries, same processor.
                      last_bit/ of the package holds this run (compare.txt, compare.csv, compare.json and the
                      protocol_ and orbits_ files); the sentence on rounding in Section 4 of the paper is taken
                      from last_bit/compare.json.
        nproc   number of processes (default 2)
        trial   only the first 5 states of each ensemble (a few minutes), written to other_machine_trial/ or last_bit_trial/
Run it inside the baseline folder of the package (the folder with baseline_protocol.py, states/ and results/).
Nothing else in this folder is changed. Everything is written to other_machine/ (or last_bit/):
    1. the shooting protocol for A_GU, A_GN, A_BHH with every attempt recorded (151 attempts per state);
    2. the closed-form Euler and Lagrange projections (homographic.py);
    3. the accepted orbit nearest to every state (symmetric_solutions.py);
    4. the orbit kept for every state (classify_orbits.py);
    5. the comparison with results/ of this folder, state by state (compare_machines.py, exact) -> other_machine/compare.txt;
    6. other_machine_results.zip (or last_bit_results.zip), in this folder: the one file to send back.
On the machine that produced the results of the paper, step 1 takes about 55 minutes with 2 processes and steps 3-4
about 10 minutes. Resumable: finished steps are not repeated, an ensemble interrupted in step 1 starts again.
To start from scratch, delete the folder other_machine (or last_bit).
"""
import os, sys, csv, gzip, json, shutil, subprocess, time, zipfile, platform
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = ["baseline_protocol.py", "fast_flow.py", "homographic.py", "symdist.py", "symmetric_solutions.py", "classify_orbits.py"]
SETS = ["A_GU", "A_GN", "A_BHH"]

def run(cmd, cwd, log, keep=None):
    """runs one step, shows its output and appends it to the log; keep = a file that also receives the output"""
    print(">>> " + " ".join(os.path.basename(c) if os.path.isabs(c) else c for c in cmd[1:]), flush=True); out = []
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("\n>>> " + " ".join(cmd) + "\n"); fh.flush()
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            fh.write(line); out.append(line)
            if line.strip(): print("    " + line.rstrip(), flush=True)
        p.wait()
    if keep: open(keep, "w", encoding="utf-8").write("".join(out))
    if p.returncode != 0: raise RuntimeError(f"a step failed (exit code {p.returncode}): {' '.join(cmd[1:])}")

def versions():
    v = [f"platform   {platform.platform()}", f"machine    {platform.machine()}", f"processor  {platform.processor()}", f"cpu count  {os.cpu_count()}", f"python     {sys.version.split()[0]}"]
    for m in ("numpy", "scipy", "numba", "pandas"):
        try: v.append(f"{m:10s} {__import__(m).__version__}")
        except Exception as e: v.append(f"{m:10s} NOT AVAILABLE ({e})")
    return "\n".join(v) + "\n"

if __name__ == "__main__":
    args = sys.argv[1:]; trial = "trial" in args; lastbit = "lastbit" in args; args = [a for a in args if a not in ("trial", "lastbit")]; nproc = int(args[0]) if args else 2
    name = ("last_bit" if lastbit else "other_machine") + ("_trial" if trial else ""); D = os.path.join(HERE, name); R = os.path.join(D, "results"); log = os.path.join(D, "log.txt")
    for f in CODE + ["compare_machines.py"]:
        if not os.path.exists(os.path.join(HERE, f)): raise SystemExit(f"{f} is not here: put check_other_machine.py and compare_machines.py inside the baseline folder of the package and run it there")
    os.makedirs(R, exist_ok=True); os.makedirs(os.path.join(D, "states"), exist_ok=True)
    for f in CODE: shutil.copy(os.path.join(HERE, f), D)
    for s in SETS:
        if not lastbit: shutil.copy(os.path.join(HERE, "states", s + ".csv"), os.path.join(D, "states")); continue
        import numpy as np          # the last bit of x1: the next floating-point number above it
        with open(os.path.join(D, "states", s + ".csv"), "w", newline="") as fo:
            w = csv.writer(fo); w.writerow(["label", "z0"])
            for r in csv.DictReader(open(os.path.join(HERE, "states", s + ".csv"))):
                z = [float(x) for x in json.loads(r["z0"])]; z[0] = float(np.nextafter(z[0], np.inf)); w.writerow([r["label"], json.dumps(z)])
    open(os.path.join(D, "machine.txt"), "w", encoding="utf-8").write(versions()); print(versions(), flush=True)
    t0 = time.time(); ok = True
    try:
        for s in SETS:          # 1. shooting protocol, every attempt recorded
            gz = os.path.join(R, f"attempts_{s}.csv.gz"); att = os.path.join(R, f"attempts_{s}.csv"); pro = os.path.join(R, f"protocol_{s}.csv")
            if os.path.exists(gz) and os.path.exists(pro): print(f"step 1, {s}: already done", flush=True); continue
            for f in (pro, att, gz):
                if os.path.exists(f): os.remove(f)
            for f in (os.path.join(R, f"shooting_{s}.csv"), os.path.join(R, f"orbits_{s}.csv")):          # results of a previous run of this ensemble are no longer valid
                if os.path.exists(f): os.remove(f)
            labels = "all" if not trial else ",".join(r["label"] for r in list(csv.DictReader(open(os.path.join(D, "states", s + ".csv"))))[:5])
            print(f"step 1, {s}: shooting protocol ({time.strftime('%H:%M')})", flush=True)
            run([sys.executable, "baseline_protocol.py", "run", f"states/{s}.csv", f"results/protocol_{s}.csv", labels, str(nproc), f"results/attempts_{s}.csv"], D, log)
            with open(att, "rb") as fi, gzip.open(gz + ".tmp", "wb") as fo: shutil.copyfileobj(fi, fo)
            os.replace(gz + ".tmp", gz); os.remove(att)
        print("step 2: closed-form Euler and Lagrange projections", flush=True); run([sys.executable, "homographic.py"], D, log)
        if not all(os.path.exists(os.path.join(R, f"shooting_{s}.csv")) for s in SETS):
            print(f"step 3: the accepted orbit nearest to every state ({time.strftime('%H:%M')})", flush=True); run([sys.executable, "symmetric_solutions.py", str(nproc)], D, log)
        if not all(os.path.exists(os.path.join(R, f"orbits_{s}.csv")) for s in SETS):
            print(f"step 4: the orbit kept for every state ({time.strftime('%H:%M')})", flush=True); run([sys.executable, "classify_orbits.py", str(nproc)], D, log)
        print("step 5: comparison with the results of this folder", flush=True)
        run([sys.executable, os.path.join(HERE, "compare_machines.py"), R, str(nproc), os.path.join(D, "compare")], HERE, log, keep=os.path.join(D, "compare.txt"))
    except Exception as e:
        ok = False; print(f"\nSTOPPED: {e}\nThe zip file is written anyway (it holds the log): send it as it is.", flush=True)
        open(log, "a", encoding="utf-8").write(f"\nSTOPPED: {e}\n")
    z = os.path.join(HERE, name + "_results.zip")          # 6. the file to send back
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(D):
            for f in sorted(files):
                if root == D and f.endswith(".py"): continue          # copies of the code
                if os.path.basename(root) in ("states", "__pycache__"): continue
                p = os.path.join(root, f); zf.write(p, os.path.join(name, os.path.relpath(p, D)))
    print(f"\n{'DONE' if ok else 'NOT FINISHED'} in {(time.time() - t0) / 60:.0f} minutes. File to send back: {z} ({os.path.getsize(z) / 1e6:.1f} MB)", flush=True)
