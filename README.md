# Pinns-three-body-problem

Physics-informed neural networks for the three-body problem.

This repository contains the code used for the numerical experiments on physics-informed neural networks (PINNs) applied to the three-body problem.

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

## Attribution

The PINN implementations and experimental code in this repository were written by the author. DeepXDE is used as an external scientific machine-learning framework and is acknowledged and cited above.

The topological characterization code uses published orbit-classification information from the relevant literature, which is cited in the corresponding source files.

