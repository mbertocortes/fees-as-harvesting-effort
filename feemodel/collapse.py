"""Expected time to fall from x to a low level l (scale and speed densities, Braumann 2019):

E_x[T_l] = 2 int_l^x s(xi) int_xi^inf m(eta) d eta d xi,   s = exp(-int 2a/b),   m = 1 / (b s)."""
import numpy as np

from .parameters import sigma
from .model import f, h, equilibrium


def cumulative_trapezoid(y, x):
    """running integral of y from x[0], same length as x"""
    out = np.zeros(len(x))
    out[1:] = np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(x))
    return out


def years_to_fall(x_start, net_growth, sig=sigma, level=0.05, x_max=4.0, n=400001):
    """net_growth(x) = f(x) - h(phi(x)); expected years to go from x_start down to `level`"""
    x = np.linspace(level, x_max, n)
    two_a_over_b = 2 * net_growth(x) / (sig**2 * x)
    integral = cumulative_trapezoid(two_a_over_b, x)
    integral = integral - np.interp(x_start, x, integral)
    log_s = -integral
    s = np.exp(log_s - log_s.max())                       # rescaled to avoid overflow; cancels in s * m
    m = 1 / (sig**2 * x**2 * s)
    tail = cumulative_trapezoid(m[::-1], -x[::-1])[::-1]  # integral of m from x to x_max
    i = np.searchsorted(x, x_start)
    return 2 * np.trapezoid((s * tail)[:i], x[:i])


def years_fixed_fee(phi, A=None):
    """start at the equilibrium of a fixed fee; returns (equilibrium, years). 0 years if no equilibrium."""
    x_hat = equilibrium(phi, A)
    if x_hat <= 0.06:
        return x_hat, 0.0

    def net_growth(x):
        return f(x, A) - h(phi)

    return x_hat, years_to_fall(x_hat, net_growth)


def years_optimal_fee(x_star, phi_star, A=None):
    """the same for the optimal fee: start where f(x) = h(phi*(x)); returns (equilibrium, years)"""
    def net_growth(x):
        return f(x, A) - h(np.interp(x, x_star, phi_star))

    grid = np.linspace(0.01, 1.5, 15001)
    sign_change = np.where(np.diff(np.sign(net_growth(grid))) != 0)[0]
    x_hat = grid[sign_change[-1]]
    return x_hat, years_to_fall(x_hat, net_growth)
