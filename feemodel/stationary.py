"""Fixed fees in the long run: stationary density, its mean, and the sustainable fee."""
import math
import numpy as np

from .parameters import r, sigma, q1, q2, c, K
from .model import f0, h, fee_bound


def gamma_density(x, phi):
    """logistic case: the long-run distribution is Gamma(k, lambda)"""
    k = 2 * (r - h(phi)) / sigma**2 - 1
    lam = 2 * r / (sigma**2 * K)
    return lam**k * x**(k - 1) * np.exp(-lam * x) / math.gamma(k)


def allee_density(x, phi, A):
    """Allee case: x^p exp(-gamma (x - (K+A))^2), not normalised"""
    p = 2 * (f0(A) - h(phi)) / sigma**2 - 2
    gamma = r / (sigma**2 * K * (K - A))
    return x**p * np.exp(-gamma * (x - (K + A))**2)


def stationary_mean(phi, A=None, x_max=4.0, n=200001):
    """E[X] in the long run under a fixed fee (0 if there is no long-run distribution)"""
    H = f0(A) - h(phi)
    if H <= sigma**2 / 2:
        return 0.0
    if A is None:
        return K * (1 - h(phi) / r - sigma**2 / (2 * r))       # Gamma mean

    # Allee: integrate x^p g(x). If p < 0 the integrand is infinite at 0 and the trapezoidal
    # rule fails, so substitute u = x^(p+1): x^p dx = du / (p+1), and the integrand is bounded.
    p = 2 * H / sigma**2 - 2
    gamma = r / (sigma**2 * K * (K - A))
    u = np.linspace(0, x_max**(p + 1), n)
    x = u**(1 / (p + 1))
    g = np.exp(-gamma * (x - (K + A))**2)
    return np.trapezoid(x * g, u) / np.trapezoid(g, u)         # the factor 1/(p+1) cancels


def long_run_profit(phi, A=None):
    """Pi(phi) = (phi - c) E[X]"""
    return (phi - c) * stationary_mean(phi, A)


def sustainable_fee(A=None):
    """fixed fee that maximises long-run profit"""
    if A is None:
        # Pi'(phi) = 0 is the quadratic -3 q2 phi^2 + 2 (q2 c - q1) phi + (r - sigma^2/2 + q1 c) = 0
        a2 = -3 * q2
        b2 = 2 * q2 * c - 2 * q1
        c2 = r - sigma**2 / 2 + q1 * c
        return (-b2 - np.sqrt(b2**2 - 4 * a2 * c2)) / (2 * a2)

    # Allee: no closed form. Coarse grid up to the bound, then a finer grid around the best point.
    coarse = np.linspace(c, fee_bound(A) * (1 - 1e-7), 201)
    best = coarse[np.argmax([long_run_profit(p, A) for p in coarse])]
    step = coarse[1] - coarse[0]
    fine = np.linspace(best - step, best + step, 201)
    return fine[np.argmax([long_run_profit(p, A) for p in fine])]
