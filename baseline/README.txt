Analysis code for Section 4 of the revised manuscript NEWAST-D-26-00431                      (28 Nov 2026, fifth version)

FINAL CHECK OF 28 NOV 2026 (after the version described below)
  No result file changed and no number changed. make_paper_numbers.py writes 16 further numbers (the seeds for which
  the orbit A6 is kept in both Lagrange-data ensembles; the counts of the BHH-data sweep from 4e4 epochs on) and
  checks 62 statements of the text (59 before): every orbit in the "other" rows of the three ensembles matches no
  catalogue entry; all BHH-like outcomes of the BHH-data sweep at 4e4 epochs persist; from 4e4 epochs on the counts
  of that sweep change by at most 2.

WHAT CHANGED SINCE THE VERSION OF 23 NOV 2026
  The protocol, its limits and the rule are unchanged (baseline_protocol.py, fast_flow.py, symdist.py, homographic.py
  and symmetric_solutions.py are the files of 23 Nov). No distance changed for any state except the two below.
  1. GN seed 17. In the released table of the GN ensemble the row of seed 17 repeats the row of seed 16: that network
     had not been trained. N. Kollias trained it (27 Nov 2026); its row is seed_17_robustness_GlorotNormal_statistics.csv
     and replaces the released row wherever the baseline reads the table (repository_inputs.py). The orbit kept for the
     new state is a Lagrange orbit at 0.84% (old state: 27.7%). GN ensemble: orbit within 10% for 81 states (80 before),
     within 5% for 77 (76). The random sets B and B' do not change (their scale is the same to the last bit).
  2. The catalogue. Orbits are identified against every equal-mass orbit of the Three Body Orbits Atlas
     (atlas_invariants_equal_mass_results.csv, 2215 entries) instead of a list of 11, with tolerance 1e-6 instead of
     5e-4 (section CATALOGUE). 152 identifiers change and no number: 83 orbits named "figure-eight" are now V.1.A
     (the choreography, 13) or V.1.B (Simo's figure-eight, 70), and 69 "unmatched" orbits get a name, 42 of them a
     Broucke entry (BHH-like). In the three ensembles one orbit changes: BHH-data seed 50 is A9 (BHH-like 22, other 14).
  3. The figure-eight-data run. The run reported in the paper is the released notebook (folder 06 of the repository,
     network seed 22). Its state is taken from the notebook to full precision (it was printed to 8 decimals before):
     the orbit kept is A6 at 1.87%. The state of the submission (Table 9, 4 decimals) remains as a second state: A6 at 1.96%.
  4. New scripts: repository_inputs.py (everything the baseline takes from the repository), repository_facts.py and
     check_setup.py (facts of the paper that rest on the notebooks: settings, residual points, initial weights, the
     value of C, Figure 6(f) of the submission). make_figures.py also writes the four panels of Figures 1 and 7,
     exactly as they are stored in the notebooks. make_paper_numbers.py checks 59 statements of the text (47 before).
  5. Run again because of 1 and 2: GN:17 and the figure-eight-data states through the whole chain; classify_orbits.py
     for every set; the limits test, random_draws.py, distance_measures.py; collision_limit.py for A_GN and A_BHH (the
     states it selects changed: 20 and 29); the last-bit run from scratch (the 299 unchanged states reproduce the run
     of 23 Nov in every digit); verify_independent.py, check_integrator.py, check_nearest_point.py for A_GN.
  6. New folder other_machine/: the three ensembles on the computer of N. Kollias (REPRODUCIBILITY).

WHAT IT DOES
  For every starting state (the network states of the ensembles and of the epoch sweeps, A, and the control states of
  the refinement-only baseline, B, B', C) the protocol keeps ONE periodic orbit, the nearest of three candidates:
    1. the shooting solution. Single shooting from a grid of 151 initial periods (baseline_protocol.py; the rules are
       in its docstring) accepts a number of periodic orbits. An accepted solution is one point of an orbit, and the
       solver may return any copy of the orbit: translated (it does not keep the centre of mass at the origin),
       shifted in time, rotated, rescaled, reflected, time-reversed, or with the three equal bodies relabelled. The
       distance from the state to an accepted orbit is therefore taken at the NEAREST of these copies that satisfies
       the conditions of the protocol (symdist.py), and the shooting solution is the accepted orbit with the smallest
       such distance (symmetric_solutions.py);
    2. the nearest Euler orbit and
    3. the nearest Lagrange orbit, both in closed form: the states of these two families fill linear subspaces of the
       state space, so the nearest member is the orthogonal projection of the state (homographic.py; no solver, no
       integration). A projection is a candidate if it is a bound orbit with T in [0.3, 5] and no approach < 0.01.
  For the kept orbit the minimal period, the invariants T*, L* and the family are determined (classify_orbits.py).
  Every number, table and figure of Section 4 is generated from these result files (make_paper_numbers.py,
  make_figures.py). The rules are also written at the start of Section 4 of the paper, paragraph "State extraction and
  refinement".

  The REFINEMENT DISTANCE of a state is the distance to the orbit kept, at the nearest point of that orbit, relative
  to the norm of the state. It is not the distance to the initial condition that the solver returned (the quantity of
  the original submission; kept in the columns refine_solver / rel_norm; ROBUSTNESS, item 3, compares the two).

FILES
  baseline_protocol.py     the shooting protocol, and the construction of the control sets B, B', C
  fast_flow.py             compiled DOP853 (numba): the method and the tolerances of scipy's solve_ivp(method="DOP853");
                           the first step is chosen with another norm (its docstring; check_integrator.py)
  recompute_accepted.py    all accepted solutions of the sets without an attempts file, reproduced from the accepted
                           initial periods (checks that the stored solution is reproduced) -> results/accepted_<set>.csv.gz
  symdist.py               distance from a state to a periodic orbit (nearest admissible copy);  "python3 symdist.py" = self-test
  symmetric_solutions.py   the shooting solution of every state -> results/shooting_<set>.csv
  homographic.py           nearest Euler and Lagrange orbit of a state, in closed form;  "python3 homographic.py selftest"
  classify_orbits.py       the orbit kept for every state; number of covers, minimal period, T*, L*, family, catalogue
                           identifier, closure at 1e-13/1e-15 -> results/orbits_<set>.csv
  atlas_invariants_equal_mass_results.csv    the catalogue (section CATALOGUE); atlas_invariants_scraper_v9.py is the
                           script of N. Kollias that produced it (it is not run here)
  repository_inputs.py     what the baseline takes from the repository: the per-seed tables of the three ensembles (with
                           the row of GN seed 17 replaced), the state, the refined orbit and the loss of the released
                           figure-eight-data notebook, the final value of C, and the four figures stored in notebooks.
                           "python3 repository_inputs.py REPO_DIR" rewrites states/A_GU.csv, A_GN.csv, A_BHH.csv and
                           the row fig8data:nb of states/A_fig8data.csv
  seed_17_robustness_GlorotNormal_statistics.csv    the row of GN seed 17 (N. Kollias, 27 Nov 2026)
  shape_check.py           do orbits with the same (T*, |L*|) coincide?  -> results/shape_check.txt
  observations.py          the training observations, exactly as in the ensemble notebooks
  make_paper_numbers.py    every number and table of Section 4 -> results/paper_numbers.txt, numbers.tex, gen/tab_*.tex
                           (section 9 of its output: the facts on which the wording of the text relies, all asserted)
  make_figures.py          the seed heatmaps, invariant maps and orbit gallery of Section 4 and Appendix A
  compare_manual.py        protocol against the hand-initialised refinement of the submission, seed by seed
                           -> results/compare_manual_<GU|GN|BHH>.csv
  export_for_notebooks.py  the kept orbits in the layout (and variable order) of the statistics.csv files of the repository
                           -> results/statistics_protocol_<GU|GN|BHH>.csv
  test_guards.py, analyze_guards.py   the shooting grid without the early-abandonment rules -> tests/free_A_*.csv,
                           tests/guards_summary.csv / .json
  check_nearest_point.py   convergence of the search in symdist.py -> results/nearest_check.csv / .json
  verify_rerun.py          compares two runs of the protocol file by file
  compare_machines.py      two runs of the protocol (another machine, or the last-bit run) against each other, state
                           by state and attempt by attempt: exact if the other folder has orbits_<set>.csv, otherwise
                           an estimate from the protocol files
  check_other_machine.py   one command: the three ensembles through the whole pipeline once more, compared with this
                           folder. Without option: for another machine -> other_machine/, other_machine_results.zip.
                           With "lastbit": every state with one coordinate changed in its last bit -> last_bit/
  check_eights.py          the figure-eight choreography and Simo's figure-eight, without the catalogue: T* from
                           published initial conditions, choreography test, and the split of every orbit of family
                           "figure-eight" in results/ (it must agree with the identifiers V.1.A and V.1.B)
                           -> tests/check_eights.txt
  repository_facts.py      facts read from the notebooks of the repository (nothing is executed): Table 2 and the
                           settings of the two runs of Section 4.1, the value of C, the figure-eight-data runs, the
                           notes on additional training, Figure 6(f) of the submission -> tests/repository_facts.txt
                           (submission_figures/ holds the five figures of the submission it compares with)
  check_setup.py           the set-up of the ensemble notebooks built again with their library versions, without
                           training: residual points and initial weights -> tests/check_setup.txt
  collision_limit.py       the whole chain with another collision limit (default 1e-4 instead of 0.01), for every state
                           of the three ensembles and of B and B' -> collision_limit_<value>/summary.txt, per_state.csv
  distance_measures.py     four ways to measure the distance from a state to its accepted orbits, from the distance
                           of the submission to the rule of the paper -> results/distance_measures.csv
  random_draws.py          the draws behind B and B' and the condition of B' applied to the network states
                           -> results/random_draws.json
  check_integrator.py      fast_flow.py against scipy's DOP853, state by state -> tests/check_integrator.csv
  check_rounding.py        one state, its 151 attempts, with one coordinate changed in its last bit (10 s per state)
  verify_independent.py    independent check of every kept orbit: periodic, distance, invariants, admissible.
                           Uses numpy and scipy only, no other file of this folder
  run_all.sh               everything from scratch (resumable)
  checkpoint_sweep_results-GN-Lagrange.csv     losses and states of the Lagrange-data epoch sweep (N. Kollias)

  states/<set>.csv               label, z0
  results/protocol_<set>.csv     one row per state: outcome of the shooting protocol; z_ref, T, rel_norm describe the
                                 accepted solution with the smallest distance to the returned initial condition
  results/attempts_A_<set>.csv.gz  the three ensembles: one row per attempt (151 per state) with outcome, reason,
                                 number of evaluations, last T, and for finished attempts T, closure, E, T*, L*,
                                 rel_norm and the state in both orders
  results/accepted_<set>.csv.gz  the other sets: every accepted solution
  results/shooting_<set>.csv     one row per state: the shooting solution (as the solver returned it: z_solver,
                                 T_solver, d_solver; and the nearest point of its orbit: z_near, T_near, refine, scale, image)
  results/homographic_<set>.csv  one row per state: nearest Euler and Lagrange orbit (distance, period, eccentricity, state)
  results/orbits_<set>.csv       one row per state: the orbit KEPT (family, id, T, k, T*, L*, E, refine, source =
                                 "shooting" or "closed form", z_orbit, closure_ref) and, in the columns *_shooting, what
                                 the shooting solver alone returned; d_euler, d_lagrange = distances of the two projections
  results/paper_numbers.txt      human-readable record of the numbers used in the paper
  results/protocol_mac_GU.csv    the shooting protocol for the GU ensemble on a second machine (arm64 macOS)
  results/random_draws.json, results/distance_measures.csv      see ROBUSTNESS, items 4 and 3
  collision_limit_0.0001/        the chain with the collision limit 1e-4: summary.txt, per_state.csv (both limits side
                                 by side, one row per state) and results/ (same files as results/ of this folder)
  last_bit/                      the last-bit run: compare.txt, compare.csv, compare.json, machine.txt and
                                 results/ (protocol_, homographic_, shooting_ and orbits_<set>.csv of that run)
  other_machine/                 the three ensembles on a second computer (N. Kollias): 00_READ_ME.txt, machine.txt,
                                 compare.txt, compare.csv, compare.json, results/protocol_<set>.csv, results/orbits_<set>.csv
  tests/                         printed output of the checks: guards_summary.*, free_A_*.csv (limits test),
                                 random_draws.txt, distance_measures.txt, check_integrator.txt / .csv, verify_independent.txt,
                                 check_eights.txt, repository_facts.txt, check_setup.txt

ORDER OF THE 12 NUMBERS OF A STATE
  internal order (states/*.csv z0; results columns z_ref, z_solver, z_near, z_orbit):   x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3
  notebook order (statistics.csv ic_pinn_com, ic_refined; z_ref_nb):                    x1,y1,vx1,vy1,x2,y2,vx2,vy2,x3,y3,vx3,vy3
  baseline_protocol.from_notebook_order() / to_notebook_order() convert, without any test on the values.
  Everything is for three equal masses, G = m = 1, in the centre-of-mass frame.

STATE SETS (100 states each unless noted)
  A_GU, A_GN, A_BHH          network states of the three 100-seed ensembles (column ic_pinn_com of the statistics.csv files;
                             GN seed 17 from the row of 27 Nov 2026). Written by repository_inputs.py
  A_sweep_GN, A_sweep_BHH    checkpoint states of the two epoch sweeps (31 and 30 seeds, 5 checkpoints each). A_sweep_GN is
                             column ic_pinn_com of checkpoint_sweep_results-GN-Lagrange.csv; A_sweep_BHH holds the states
                             printed by the notebook of the BHH-data sweep (Sweep_tests_GU_BHH.ipynb, 13 significant digits)
  A_fig8data                 two network states trained on figure-eight data: "nb" is the state printed in the released
                             notebook (folder 06, network seed 22; full precision, moved to the centre of mass), the
                             run reported in the paper; "table9" is the state printed in Table 9 of the original
                             submission (4 decimals), another run whose seed was not recorded
  B_random                   B: random bound states of the scale of A (the paper: "random states")
  B_random_clean             B': the same rule with one more condition, that no two bodies are closer than 0.01 at t = 0
                             nor up to t = 3.5 along the state's own trajectory (the paper: "random states without
                             near-collisions"). The condition is selective: 100 of 1162 bound draws satisfy it
                             (ROBUSTNESS, item 4)
  C_<orbit>_<p>              data orbit (lagrange, bhh, fig8) + Gaussian perturbation of relative norm p (0.02 ... 0.60)
  The control sets are reproduced exactly by
      python3 baseline_protocol.py states-random       states/A_GU.csv states/A_GN.csv states/A_BHH.csv -- states/B_random.csv
      python3 baseline_protocol.py states-random-clean states/A_GU.csv states/A_GN.csv states/A_BHH.csv -- states/B_random_clean.csv
      python3 baseline_protocol.py states-perturbed <lagrange|bhh|fig8> <p> states/C_<orbit>_<p>.csv
  (random_draws.py repeats the first two and checks that the stored files are reproduced.)
  DATA NOTE: in robustness_GlorotNormal_statistics.csv of the repository the rows of seeds 16 and 17 are identical
  (same state, same losses): the network of seed 17 had not been trained. Its row here is the one of the network
  trained on 27 Nov 2026 (WHAT CHANGED, item 1). The released files of the repository are not changed.

NAMES
  The code calls the family of the matched Broucke orbits "Broucke"; the paper calls it "BHH-like".
  The tables in the layout of the paper are gen/tab_o_*.tex.

CATALOGUE
  atlas_invariants_equal_mass_results.csv: every orbit of three equal masses of the Three Body Orbits Atlas
  (threebodyorbits.com), 2215 entries, with T* and |L*| computed from the initial conditions of the Atlas by N. Kollias
  (atlas_invariants_scraper_v9.py; file received on 24 Nov 2026; sha256 97e64423...4b69). classify_orbits.py gives an
  orbit that is not an Euler or a Lagrange orbit the identifier of the NEAREST entry if T* and |L*| both agree with it
  within 1e-6, and "unmatched" otherwise. The identifier is the code of the entry in the Atlas (A6, S4, V.1.B, SN.6, ...;
  "Two ovals" is written two-ovals). Family "Broucke" (the paper: BHH-like) = an entry of the families brouckeA, brouckeR
  or brouckeS of the Atlas; family "figure-eight" = V.1.A or V.1.B; every other entry, and no entry, is family "other".
  How close the matches are (make_paper_numbers.py, section 6): over all runs of this folder, 631 kept orbits match an
  entry, to 5.1e-11 or better (23 entries); 239 match none, and the nearest of them to an entry is at 3.0e-4 (run with
  the collision limit 1e-4; in the main run 1.9e-3). Any tolerance between 1e-8 and 1e-4 gives the same identifiers.
  The two eight-shaped orbits: V.1.A (T* = 9.23768125) is the figure-eight choreography, V.1.B (T* = 9.23768275) is
  Simo's figure-eight, on which the three bodies move on three different curves. check_eights.py finds the same two
  values from the initial conditions of Suvakov (arXiv:1312.7002, Table 1) and the same split of the orbits of this
  folder, without the catalogue. The refined orbit of GN seed 66 of the submission is V.1.B.

HOW TO RUN
  pip install numpy scipy numba pandas matplotlib
  The results of this folder were computed with Python 3.13.17, numpy 2.5.3, scipy 1.18.1, numba 0.68.1, pandas 3.0.5
  on Linux x86-64 (last_bit/machine.txt). On another machine or with other versions the accepted orbits differ for
  some attempts (REPRODUCIBILITY).
  Numbers, tables and figures from the existing results (a minute):
      python3 make_paper_numbers.py OUT_DIR REPO_DIR ;  python3 make_figures.py OUT_DIR/figures REPO_DIR
      (REPO_DIR = root of the pinns-three-body-problem repository, commit 260a0ab of 19 Aug 2026;
       OUT_DIR/numbers.tex must equal manuscript_revised/numbers.tex)
  From the stored shooting results (about 25 minutes on 2 cores):
      python3 homographic.py ; python3 symmetric_solutions.py 2 ; python3 classify_orbits.py 2 ; python3 shape_check.py
  Everything from scratch:   REPO=/path/to/pinns-three-body-problem ./run_all.sh     (about 14 h on 2 cores)
  All attempts of one set, with the reason for every attempt that was not accepted:
      python3 baseline_protocol.py run states/A_GU.csv out.csv all 2 attempts.csv
  The checks of ROBUSTNESS:
      python3 collision_limit.py 1e-4 2 trial     (three states of B, two minutes; without "trial": about 2 hours on 2 cores)
      python3 distance_measures.py 2              (three minutes)
      python3 random_draws.py                     (three minutes)
      python3 check_integrator.py                 (five minutes)
      python3 verify_independent.py all           (three minutes)
      python3 check_rounding.py                   (half a minute)
      python3 check_other_machine.py 2 trial lastbit   (15 states, five minutes; without "trial": one hour)
      python3 check_eights.py REPO_DIR            (ten seconds)
      python3 -I repository_facts.py REPO_DIR     (twenty seconds; needs pillow)
      python3 check_setup.py                      (needs deepxde 1.15.0, tensorflow 2.21.0, tensorflow-probability; no training)
  On another machine, the three ensembles and the comparison with this folder (step 1 about 55 minutes on 2 processes
  on the machine of these results; nothing in this folder is changed):
      python3 check_other_machine.py 2 trial      (first 5 states of each ensemble, a few minutes)
      python3 check_other_machine.py 2            -> other_machine/compare.txt, other_machine_results.zip

WHAT THE PROTOCOL CAN MISS, AND WHAT WAS TESTED (17 Nov 2026; numbers of 28 Nov, from results/paper_numbers.txt, section 6)
  1. Euler and Lagrange orbits. Single shooting often fails to converge to a strongly unstable orbit. Handled exactly
     by the closed-form step. For 59 of the 300 ensemble states the orbit kept is an Euler orbit within 10%;
     shooting alone returns an Euler orbit for 39 of them and a more distant orbit (6.8-28.1%) for the other 20.
     For 162 states the orbit kept is a Lagrange orbit within 10%, and shooting alone returns a Lagrange orbit
     for 162 of them.
     A projection that is not admitted (period outside [0.3, 5] or approach <= 0.01) is not replaced by another member
     of the family. No such projection lies within 10% of its state in any set (nearest: 11.1%), so no Euler or
     Lagrange orbit within 10% is lost by this.
  2. The point of the orbit (this is now part of the rule; it was a caveat of the second version). Facts:
       - the 6,883 accepted solutions of the 300 ensemble states have their centre of mass displaced from the origin
         by a median of 0.5% of the norm of the solution (90th percentile 7%, largest 94%);
       - for the network states whose kept orbit is a shooting solution (187), the distance to the returned
         initial condition is 2.4 times the distance to the orbit (median; largest factor 48);
       - for 196 of the 285 ensemble states with a shooting solution, the accepted orbit nearest to the state is
         not the accepted solution with the smallest distance to its returned initial condition;
       - the search in symdist.py (grid over phase and scale, optimal rotation in closed form, 24 discrete images,
         local polish) is converged: with a three times finer search (check_nearest_point.py: 7,341 accepted
         solutions of 351 states of the ensembles and of the random sets) the distance of a shooting solution
         changes by at most 2e-9, and no state changes its status within 5% or 10%;
       - the nearest point of a kept shooting solution is re-converged by the same solver at 1e-13/1e-15 (it is a
         copy of the solver's point and inherits its closure error, amplified along an unstable orbit), and its
         centre of mass is put back at rest at the origin. This moves it by at most 5.0e-5 of its norm. Largest
         closure error of a kept orbit, integrated at 1e-13/1e-15 with scipy: 4.1e-9. Every kept orbit (z_orbit)
         has its centre of mass at the origin to 1e-12 (asserted in make_paper_numbers.py).
  3. The early-abandonment rules (rule 3 of baseline_protocol.py). They can only lose orbits: an attempt that is not
     abandoned is identical with and without them. Reasons recorded for the 45,300 attempts of the 300 ensemble
     states: accepted 6,883; not accepted 38,417 = T_low 51%, collision 35%, not_converged 9%, far 4%, T_high 2%.
     Test without the rules (test_guards.py, analyze_guards.py -> tests/guards_summary.csv) on ALL 39 ensemble states
     for which the protocol keeps no orbit within 10%:
       - all 11 states reported as not closed do close without the rules, at 9-42%;
       - a nearer orbit than the one kept is returned for 14 of the other 28 states;
       - 5 of the 39 states get an orbit within 10% (GU:32, GN:16, GN:27, GN:29, BHH:33). The numbers
         of states within 10% reported in the paper are therefore lower bounds in this respect, and the paper says so;
       - the attempt that succeeds without the rules had been abandoned by the protocol for: "collision" 22, "T_low" 3.
     Cost without the rules: 5 to 25 times the computing time. Not repeated on the control states; for the collision
     rule alone, on every state of the ensembles and of the two random sets, see ROBUSTNESS, item 2.
  4. Against the hand-initialised refinement of the submission (compare_manual.py), 300 seeds, both measured to the
     orbit: the protocol keeps a nearer orbit for 227, the same (within 0.05 points) for 57, no orbit for 11, and a
     more distant one for 4 (manual vs protocol, %: GU 99 (24.1 vs 43.1), GN 16 (21.5 vs 27.7), GN 44 (23.7 vs 34.7), BHH 99 (21.6 vs 30.6);
     none of them within 20%); 1 hand-initialised orbit does not satisfy the acceptance rules.
  5. The integrator. fast_flow.flow() integrates backwards for T < 0 (time-reversal symmetry); before 17 Nov it
     returned the input state for T <= 0. The protocol never asks for T < 0.3, so no result is affected
     (verify_rerun.py: the 300 ensemble states re-run with the current code give identical files).

ROBUSTNESS OF THE BASELINE (20-23 Nov 2026; numbers of 28 Nov, in section 6b of results/paper_numbers.txt)
  1. Without any solver. States with an admitted Euler or Lagrange projection within 10% (homographic.py alone):
     83, 80 and 68 of the 100 network states (GU, GN, BHH data; 231 of 300), 0 of the 100 states of B and 1
     of the 100 states of B'. Of all 2000 control states, 1 lies within 10% of an Euler orbit; of the 1400 that
     are not perturbed Lagrange orbits, 1 lies within 10% of a Lagrange orbit; of the 100 network states of each
     ensemble, 13, 14, 33 (Euler) and 70, 66, 35 (Lagrange). (The orbit KEPT is an Euler or a Lagrange
     orbit within 10% for 221 of the 300 network states; for the other 10 a nearer shooting orbit is kept.)
  2. The collision limit (collision_limit.py -> collision_limit_0.0001/). The limit 0.01 enters in four places: the
     early abandonment of an attempt, the acceptance of a finished attempt, the admissible copies of an accepted orbit
     and the admissible closed-form orbits. The whole chain was repeated with 1e-4 in all four: for all states of B
     and B', and for the 65 ensemble states on which a statement of the paper could change (no orbit kept within
     10%, no shooting solution, or a BHH-like shooting solution):
                                                         states | shooting solver closes | orbit kept within 10% 
         set                                                run |       0.01       1e-4  |       0.01       1e-4
         A_GU     networks, Lagrange data, GU                16 |         96         99  |         86         86
         A_GN     networks, Lagrange data, GN                20 |         92         99  |         81         82
         A_BHH    networks, BHH data                         29 |         97         98  |         94         95
         B        random states                             100 |         10         38  |          1          4
         B_clean  random states without near-collisions     100 |         56         81  |         19         28
     Fisher's exact test, every ensemble against every set of random states, orbit kept within 10%: p <= 4.1e-19
     with 0.01 and p <= 1.0e-14 with 1e-4.
     Lowering the limit can only add orbits: an attempt that never meets the limit runs identically with a lower
     one. collision_limit.py tests this for every ensemble state it runs, attempt by attempt (summary.txt): every
     solution accepted with 0.01 is accepted, identical in every digit, with 1e-4. The ensemble states that were not run
     therefore keep their orbit within 10%, and the counts above are exact (counts within 5% and families with 1e-4
     are not given for the ensembles, because they could change for the states that were not run).
     The lower limit adds more for the random states than for
     the network states. Of the 12 random states that gain an orbit within 10%, 9 gain an orbit that never
     approaches closer than 0.01: such an orbit is admissible under the limit of the paper, and the protocol lost it
     by abandoning the attempt early. The limits are common to all states but they are not neutral.
     Which orbit is the nearest also changes with the limit: of the 9 BHH-like outcomes of the GU ensemble, 4
     (1 of them within 10%) are replaced by a nearer orbit that matches no catalogue entry; of the 10 of the GN
     ensemble, 0. The nearest BHH-like orbit reached from the 200 random states is at 6.1% with 1e-4 and at
     5.4% with 0.01 (randclean:32, orbit A2; with 1e-4 that state has a nearer orbit of another family).
     The paper keeps 0.01 and gives both sets of counts (Section 4.7). A limit below 1e-4 was not tested.
  3. The distance measure (distance_measures.py -> results/distance_measures.csv, tests/distance_measures.txt).
     States with an orbit within 10%, the closed-form orbits included (GU / GN / BHH data / B / B'):
         distance to the initial condition returned by the solver (the submission)     84 / 80 / 92 / 1 / 8
         nearest copy under translation, time shift, rotation and scale only          86 / 81 / 93 / 1 / 18
         the rule of the paper (in addition reflection, time reversal, relabelling)    86 / 81 / 94 / 1 / 19
     The comparison of network states with random states does not depend on the measure. The distance to the
     returned initial condition is not used as the measure of the paper because it depends on which copy of the
     orbit the solver happens to return (WHAT THE PROTOCOL CAN MISS, item 2).
  4. The condition of B' (random_draws.py -> results/random_draws.json, tests/random_draws.txt). 100 of 1162 bound
     random draws satisfy it (1163 draws in all). The same condition holds for 87, 83 and 95 of the 100 network
     states of the three ensembles (265 of 300), which were not selected in any way, and for 7 of the 100 states
     of B. B' is therefore a selected set and the stricter of the two controls; the paper says so.
  5. Rounding (check_other_machine.py lastbit -> last_bit/). Every state of the three ensembles with one coordinate
     (x1) moved by one unit in the last place, same machine, same code: 3,006 of the 45,300 attempts (6.6%) are accepted
     in one of the two runs only; the rule keeps another orbit for 5 of the 300 states. The number of states with
     an orbit kept within 10% is the same in the two runs for every ensemble (86, 81, 94). Within 5% it is
     81, 77, 60 in the stored run and 81, 77, 58 in the last-bit run. The counts of the shooting solver
     alone (closed, within 5%, within 10%) change by at most 2. The sentences of the paper on rounding (start of
     Section 4) are taken from last_bit/compare.json.
  6. The integrator (check_integrator.py -> tests/check_integrator.txt). fast_flow.py is scipy's DOP853 written as a
     compiled loop. One detail differs: the first step is chosen with the Euclidean norm instead of scipy's RMS norm
     and is up to 14% smaller, so the two do not take identical steps. Both satisfy the same tolerances.
     The 300 network states together (medians of the relative difference):
     T = 1.0: fast against scipy as it is 4.8e-12 (same number of steps in 282 of 300); with the same first step
       5.2e-15 (same number of steps in 300); error against the reference: fast 9.6e-11, scipy 9.6e-11; fast is nearer
       to the reference than scipy in 155 of 300
     T = 3.5: fast against scipy as it is 8.7e-10 (same number of steps in 249 of 300); with the same first step
       9.4e-13 (same number of steps in 300); error against the reference: fast 1.2e-08, scipy 1.3e-08; fast is nearer
       to the reference than scipy in 148 of 300
     With scipy started from the first step of fast_flow the two take the same number of steps for every network
     state and differ by rounding only.
  7. Every kept orbit, checked independently (verify_independent.py all -> tests/verify_independent.txt): numpy and
     scipy only. For every state of every set: the stored point is integrated over the stored period with scipy at
     1e-13/1e-15 and must return to itself; the distance, T* and L* are recomputed; E < 0 and no approach closer
     than 0.01 are tested.
     26 sets, 2607 states, 2158 with an orbit. Largest closure error 1.1e-10. Largest differences from the result
     files: distance 0.0e+00, T* 0.0e+00, |L*| 0.0e+00. E < 0 for 2158; no approach closer than 0.01 for 2158.

REPRODUCIBILITY
  The closed-form step is exact and does not depend on the machine. The shooting protocol is deterministic on a given
  machine, but single shooting on chaotic dynamics is sensitive to rounding (ROBUSTNESS, item 5, isolates this on one
  machine). GU ensemble on a second machine (arm64
  macOS; only the accepted solution with the smallest solver distance was stored there, so the comparison is on that
  solution): it closes for the same 96 states, and for 1 more on the second machine only. Where it is not an Euler
  or Lagrange orbit (13 states) both machines return the same orbit (T*, |L*| equal to 1e-6). Where it is an Euler or
  Lagrange orbit (83 states) both return the same family but the same member for only 3 (|L*| differs by up to
  0.12); the protocol does not depend on this, because for these two families the candidate is the closed-form
  projection. For the 16 states with the same orbit on both machines the distance to the returned initial condition
  differs by up to 2.6 points, the distance to the orbit by at most 6.9e-5 points.
  The three ensembles on a third computer, through the whole chain (N. Kollias, 27 Nov 2026: Windows 10, Intel,
  Python 3.11, numpy 1.26, scipy 1.14, numba 0.60; other_machine/, exact comparison, 299 states: GN seed 17 had not
  been retrained then): 2,839 of the 45,149 attempts (6.3%) are accepted on one of the two computers only; the rule
  keeps the same orbit at the same distance (or none) for 294 states and another for 5 (BHH:43, BHH:49, BHH:63,
  GN:44, GU:32; two of them, BHH:49 and GN:44, are also among the 5 of the last-bit run). The number of states with
  an orbit kept within 10% is the same on both (86, 80 of 99, 94); within 5% it is 81, 76, 60 here and 81, 76, 58
  there. The effect of another computer is thus of the size of the effect of the last bit.
  Which orbits are accepted therefore depends on the machine and on the last bit of the input, and with them, for
  some states, the orbit kept by the rule. compare_machines.py compares two runs state by state;
  check_other_machine.py produces what the exact comparison needs (every accepted solution of the other run) for the
  three ensembles.
