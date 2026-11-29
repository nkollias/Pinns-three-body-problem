The three ensembles on a second computer (N. Kollias, 27 Nov 2026): check_other_machine.py of the package of 23 Nov 2026.

machine.txt                the computer and the versions of the libraries (Windows 10, Intel; Python 3.11, numpy 1.26, scipy 1.14, numba 0.60)
results/protocol_A_*.csv   the shooting protocol on that computer, as received (the GN file without the row of seed 17, see below)
results/orbits_A_*.csv     the orbit kept for every state, computed here by classify_orbits.py from the shooting solutions of that
                           computer (its files shooting_A_*.csv and homographic_A_*.csv), so that the orbits are identified against
                           the full catalogue as in results/ of this folder. Against the orbits_A_*.csv computed on that computer
                           the distances agree to 1e-8 and one identifier changes (BHH:50: "unmatched" becomes A9).
compare.txt, .csv, .json   python3 compare_machines.py other_machine/results 2 other_machine/compare

GN seed 17 is left out (299 states): on 27 Nov its state was still the one of seed 16; the network was trained afterwards.
The attempts files of that run (3 MB) are not included; compare_machines.py does not need them.
