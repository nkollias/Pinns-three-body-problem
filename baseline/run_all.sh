#!/bin/bash
# Everything from scratch (resumable: steps whose output exists are skipped or continued).
# 2 cores: step 1 about 5 h, step 2 about 1 h, step 4 about 15 min, step 6 about 4 h, step 7 about 4 h, the rest minutes.
#   REPO=/path/to/pinns-three-body-problem  OUT=paper  NPROC=2  ./run_all.sh
cd "$(dirname "$0")"; mkdir -p results tests; NP=${NPROC:-2}
: "${REPO:?set REPO to the root of the pinns-three-body-problem repository}"
run() { echo "=== $1 $(date)"; python3 baseline_protocol.py run states/$1.csv results/$2.csv all $NP $3 2>&1 | grep -v "^$" | tail -1; }

# 0. the network states taken from the repository (the three ensembles, with the row of the retrained GN seed 17, and the
#    state of the released figure-eight-data notebook); the files of this folder are rewritten identically
python3 repository_inputs.py "$REPO"

# 1. the shooting protocol. Network states of the three ensembles: every attempt is recorded (reason codes, all accepted solutions).
for k in GU GN BHH; do
  [ -f results/attempts_A_$k.csv.gz ] || { rm -f results/protocol_A_$k.csv results/attempts_A_$k.csv; run A_$k protocol_A_$k results/attempts_A_$k.csv && gzip -f results/attempts_A_$k.csv; }
done
#    epoch sweeps, figure-eight-data runs, control states (B, B', C)
for pair in "A_sweep_GN protocol_sweep_GN" "A_sweep_BHH protocol_sweep_BHH" "A_fig8data protocol_A_fig8data" "B_random protocol_B" "B_random_clean protocol_B_clean"; do
  set -- $pair; run $1 $2
done
for orbit in lagrange bhh fig8; do for p in 0.02 0.05 0.10 0.20 0.40 0.60; do run C_${orbit}_$p protocol_C_${orbit}_$p; done; done

# 2. all accepted solutions of the sets that have no attempts file (reproduced from the accepted initial periods)
python3 recompute_accepted.py $NP
# 3. nearest Euler and Lagrange orbit of every state, in closed form (no solver; a second)
python3 homographic.py
# 4. the shooting solution of every state: the accepted orbit nearest to the state (distance to the orbit, symdist.py)
python3 symmetric_solutions.py $NP
# 5. the orbit kept for every state (nearest of the shooting solution and the two closed-form orbits):
#    minimal period, invariants, identification, closure at 1e-13/1e-15
python3 classify_orbits.py $NP

# 6. limits test: the shooting grid without early abandonment, on every ensemble state without a kept orbit within 10%
for k in GU GN BHH; do
  L=$(python3 -c "import pandas as pd; o = pd.read_csv('results/orbits_A_$k.csv'); print(','.join(o[~((o.closed == 1) & (o.refine < 0.10))].label))")
  python3 test_guards.py states/A_$k.csv "$L" tests/free_A_$k.csv $NP > /dev/null
done
python3 analyze_guards.py > tests/guards_summary.txt

# 7. robustness of the baseline (README, "ROBUSTNESS OF THE BASELINE"); make_paper_numbers.py reads these results
python3 random_draws.py > tests/random_draws.txt                 # the draws behind B and B'; the condition of B' on the network states
python3 distance_measures.py $NP > tests/distance_measures.txt   # the distance of the submission against the distance to the orbit
python3 collision_limit.py 1e-4 $NP > /dev/null                  # the whole chain with a collision limit of 1e-4 -> collision_limit_0.0001/
python3 check_other_machine.py $NP lastbit > /dev/null           # every ensemble state with one coordinate changed in its last bit -> last_bit/

# 8. checks, then numbers, tables and figures of Section 4
python3 shape_check.py > /dev/null                       # orbits with the same (T*, |L*|) coincide
python3 make_paper_numbers.py "${OUT:-paper}" "$REPO"    # asserts the facts on which the wording of the text relies
python3 make_figures.py "${OUT:-paper}/figures" "$REPO"
# 9. comparison with the hand-initialised refinement of the submission; results in the layout of statistics.csv
python3 compare_manual.py "$REPO" > results/compare_manual.txt
python3 export_for_notebooks.py "$REPO" > /dev/null
# 10. (optional) is the search for the nearest point converged? (40 min)   python3 check_nearest_point.py $NP A_GU A_GN A_BHH B B_clean
#     independent check of every kept orbit, numpy and scipy only (3 min)   python3 verify_independent.py all > tests/verify_independent.txt
#     the compiled integrator against scipy (5 min)                         python3 check_integrator.py > tests/check_integrator.txt
#     the two eight-shaped orbits, without the catalogue (10 s)             python3 check_eights.py "$REPO" > tests/check_eights.txt
#     facts read from the notebooks of the repository (20 s)                python3 -I repository_facts.py "$REPO" > tests/repository_facts.txt
#     residual points and initial weights (needs deepxde 1.15.0, tensorflow 2.21.0, tensorflow-probability; no training)
#                                                                           python3 check_setup.py > tests/check_setup.txt
echo "=== ALL DONE $(date): results/paper_numbers.txt, ${OUT:-paper}/numbers.tex, ${OUT:-paper}/gen/, ${OUT:-paper}/figures/"
