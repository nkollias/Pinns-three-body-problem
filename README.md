# Pinns-three-body-problem

Physics-informed neural networks for the three-body problem.

This repository contains the code used for the numerical experiments on physics-informed neural networks (PINNs) applied to the three-body problem.

## Paper

This repository accompanies the paper

N. Kollias and N. M. Matzakos, "Physics-Informed Neural Networks for Recovering Periodic Orbits in the Gravitational Three-Body Problem".
Preprint (first version, under the title "... for Discovering Periodic Orbits ..."): https://arxiv.org/abs/2607.23501

If you use this code or data, please cite the paper. The version of the repository used for the paper is release v1.0, archived at https://doi.org/10.5281/zenodo.24649638.

## Framework

The PINN implementations in this repository are developed using [DeepXDE](https://github.com/lululxvi/deepxde), a library for scientific machine learning and physics-informed learning.

If you use this code or build upon these experiments, please also cite the DeepXDE paper:

> Lu, L., Meng, X., Mao, Z., & Karniadakis, G. E. (2021). *DeepXDE: A deep learning library for solving differential equations*. **SIAM Review, 63**(1), 208–228. https://doi.org/10.1137/19M1274067

## Repository contents

The repository contains implementations and experiments covering:

* two-body and three-body problems;
* Euler and Lagrange periodic orbits;
* figure-eight periodic orbits;
* PINN-based orbit discovery;
* experiments with noisy observational data;
* orbit-discovery metrics;
* cross-family orbit discovery;
* seed-ensemble experiments;
* topological characterization of periodic orbits.

## Repository structure and reproducibility

A detailed map of the repository is provided in [README_repository_map.md](README_repository_map.md). It links the experimental folders to the corresponding sections, tables, and figures of the revised manuscript, and identifies the files used to reproduce the reported results.

For instructions on reproducing the numerical results and generating the tables and figures of Section 4, see [baseline/README.txt](baseline/README.txt).

## Attribution

The PINN implementations and experimental code in this repository were written by the author. DeepXDE is used as an external scientific machine-learning framework and is acknowledged and cited above.

The topological characterization code uses published orbit-classification information from the relevant literature, which is cited in the corresponding source files.
