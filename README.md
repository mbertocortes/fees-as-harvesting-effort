# Fees as Harvesting Effort

Code for the working paper *Fees as Harvesting Effort: Optimal, Stepwise and Sustainable Fee Policies for an Asset Manager in a Random Environment* (Miguel Cortês, 2026).

The idea: a fund's assets under management (AUM) grow like a fish population, and the management fee works like fishing effort. A higher fee brings more revenue today but drives investors away, so the fund is smaller tomorrow. The model follows the stochastic harvesting framework of Brites and Braumann, with the fee in place of fishing effort:

    dX_t = [ f(X_t) - h(phi_t) ] X_t dt + sigma X_t dW_t
    h(phi) = q1 phi + q2 phi^2

The notebooks compare three kinds of fee policy: a fixed fee, the optimal fee that depends on fund size (from the HJB equation), and a fee that follows the optimal one but is only reset once a year or every three years.

## Contents

| File                            | Covers                                                                                                                                                                                                                                                                                                                                     | Figures                                                                                                      |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| `feemodel/`                   | the model as a small Python package: parameters, growth and fee drag, the long-run distribution, the HJB solver, Monte Carlo simulation, collapse times                                                                                                                                                                                    |                                                                                                              |
| `notebooks/calibration.ipynb` | the calibration: fees mostly between 0.5% and 3% a year, and a very small fund's growth on both sides of δ                                                                                                                                                                                                                                |                                                                                                              |
| `notebooks/logistic.ipynb`    | logistic growth, f(x) = r(1 - x/K): simulated paths, the long-run distribution and the largest fee that keeps it, the best fixed fee, the value of a fixed fee under discounting, the optimal fee from the HJB equation (grid convergence, two solvers), a Monte Carlo comparison of fee rules                                             | `stationary_logistic.png`, `optimal_fee_logistic.png`, `criteria_logistic.png`, `paths_logistic.png` |
| `notebooks/allee.ipynb`       | weak Allee effect, f(x) = r(1 - x/K)(x - A)/(K - A): how the Allee effect changes the long-run distribution and the fees, the optimal fee for very small funds (waiver or milking), the two costs of a fixed fee (rigidity and wrong criterion), running a fund down, expected time to collapse | `stationary_allee.png`, `optimal_fee_allee.png`, `criteria_allee.png`, `collapse_time.png`           |

Run the notebooks in this order. Each one prints its results under the cells that compute them and saves the figures used in the paper as PNG files.

## Requirements

Python 3.10 or newer with numpy (2.0 or newer), matplotlib and Jupyter:

    pip install -r requirements.txt

## Parameters

The calibration is illustrative, not estimated. It is chosen so that the fees the model produces are realistic, and so that the growth of a very small fund lies on both sides of the discount rate across the Allee cases. The baseline values are in `feemodel/parameters.py`; edit them there and rerun the notebooks. AUM is measured as a fraction of capacity, so K = 1.

## Methods

- Euler–Maruyama simulation with daily steps, with the same random shocks for every fee rule
- Stationary densities and expected passage times from scale and speed densities (Braumann, 2019)
- Finite differences for the HJB equation (one-sided for the drift term), solved by a fixed-point iteration on the fee, with the Thomas algorithm for each linear system
- Trapezoidal rule, with a change of variables where the stationary density is singular at zero

## References

- Braumann, C. A. (2019). *Introduction to Stochastic Differential Equations with Applications to Modelling in Biology and Finance*. Wiley.
- Brites, N. M. and Braumann, C. A. (2022). Profit optimization of stochastically fluctuating populations under harvesting: the effects of Allee effects. *Optimization*.

## Author

Miguel Cortês, Lisbon. 

The idea came from studying stochastic harvesting models in a stochastic calculus course. This repository is the cleaned-up version of that work, where the same stochastic calculus course and one on numerical methods came out quite handy.

I'd be glad to hear questions or comments.

## Disclaimer

This repository is academic work and does not constitute investment advice. The views expressed are the author's own and not those of his employer. No proprietary or client data is used.
