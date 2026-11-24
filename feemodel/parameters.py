"""Baseline parameters (rates per year). AUM is measured as a fraction of capacity, so K = 1.
The calibration is illustrative, not estimated."""

r = 0.15          # growth rate of a small fund without fees (logistic case)
sigma = 0.15      # noise
q1 = 2.0          # outflow caused by the fee: h(phi) = q1 phi + q2 phi^2
q2 = 50.0
c = 0.002         # cost of managing one unit of AUM per year (0.20%)
delta = 0.05      # discount rate
phi_max = 0.05    # fee cap (5%)
K = 1.0           # capacity
x0 = 0.10         # the fund starts at 10% of capacity

A_values = [-0.75, -0.50, -0.25]   # Allee parameter, as a fraction of K (None = logistic)
