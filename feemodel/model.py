"""The fee model: dX = [f(X) - h(phi)] X dt + sigma X dW."""
import numpy as np

from .parameters import r, sigma, q1, q2, K


def f(x, A=None):
    """growth rate of AUM without fees: logistic if A is None, weak Allee effect otherwise"""
    if A is None:
        return r * (1 - x / K)
    return r * (1 - x / K) * (x - A) / (K - A)


def f0(A=None):
    """growth rate of a very small fund, f(0)"""
    if A is None:
        return r
    return r * A / (A - K)


def h(phi):
    """extra outflow rate caused by the fee"""
    return q1 * phi + q2 * phi**2


def fee_bound(A=None):
    """largest fixed fee with a long-run (stationary) distribution: h(phi) < f(0) - sigma^2/2"""
    H = f0(A) - sigma**2 / 2
    return (-q1 + np.sqrt(q1**2 + 4 * q2 * H)) / (2 * q2)


def equilibrium(phi, A=None):
    """largest x with f(x) = h(phi), i.e. where the fund settles without noise (0 if none)"""
    if A is None:
        return max(K * (1 - h(phi) / r), 0)
    # r (1 - x/K)(x - A)/(K - A) = h(phi) is a quadratic in x
    roots = np.roots([-r / (K * (K - A)), r * (1 + A / K) / (K - A), -r * A / (K - A) - h(phi)])
    real = roots[np.isreal(roots)].real
    return real.max() if len(real) > 0 else 0.0
