"""Discounted value of a fee and the optimal fee (HJB equation), by finite differences.

delta J = (phi - c) x + a(x) J' + 1/2 b(x) J'',  a(x) = [f(x) - h(phi)] x,  b(x) = sigma^2 x^2,
on [0, 2K] with J(0) = 0 and J'' = 0 at the top."""
import numpy as np

from .parameters import sigma, q1, q2, c, delta, phi_max, K, x0
from .model import f, h


def fd_coefficients(x, phi, A=None):
    """coefficients of J_{i-1}, J_i, J_{i+1} and the right-hand side at every grid point"""
    dx = x[1] - x[0]
    a = (f(x, A) - h(phi)) * x
    half_b = 0.5 * sigma**2 * x**2
    # one-sided differences: forward where the drift is positive, backward where it is negative,
    # so every off-diagonal coefficient is positive (central differences can make them negative)
    a_up = np.maximum(a, 0) / dx
    a_down = np.maximum(-a, 0) / dx
    lower = half_b / dx**2 + a_down
    main = -2 * half_b / dx**2 - a_up - a_down - delta
    upper = half_b / dx**2 + a_up
    rhs = -(phi - c) * x
    return lower, main, upper, rhs


def solve_dense(x, phi, A=None):
    """build the full matrix and use np.linalg.solve"""
    n = len(x) - 1
    lower, main, upper, rhs = fd_coefficients(x, phi, A)
    M = np.zeros((n + 1, n + 1))
    b = rhs.copy()
    # 1. interior nodes
    for j in range(1, n):
        M[j, j - 1] = lower[j]
        M[j, j] = main[j]
        M[j, j + 1] = upper[j]
    # 2. boundaries: J(0) = 0 and J'' = 0 at the top
    M[0, 0] = 1
    b[0] = 0
    M[n, n] = 1
    M[n, n - 1] = -2
    M[n, n - 2] = 1
    b[n] = 0
    return np.linalg.solve(M, b)


def solve_thomas(x, phi, A=None):
    """same system, using only the three diagonals (Thomas algorithm)"""
    n = len(x) - 1
    lower, main, upper, rhs = fd_coefficients(x, phi, A)
    # unknowns J_1 ... J_{n-1}; J_0 = 0
    lo = lower[1:n].copy()
    di = main[1:n].copy()
    up = upper[1:n].copy()
    d = rhs[1:n].copy()
    # J'' = 0 at the top means J_n = 2 J_{n-1} - J_{n-2}: substitute it into the last row
    lo[-1] = lo[-1] - up[-1]
    di[-1] = di[-1] + 2 * up[-1]
    up[-1] = 0
    # 1. forward elimination
    m = n - 1
    for i in range(1, m):
        w = lo[i] / di[i - 1]
        di[i] = di[i] - w * up[i - 1]
        d[i] = d[i] - w * d[i - 1]
    # 2. back substitution
    J_inner = np.zeros(m)
    J_inner[-1] = d[-1] / di[-1]
    for i in range(m - 2, -1, -1):
        J_inner[i] = (d[i] - up[i] * J_inner[i + 1]) / di[i]
    # 3. add the boundary values
    J = np.zeros(n + 1)
    J[1:n] = J_inner
    J[n] = 2 * J[n - 1] - J[n - 2]
    return J


def value_fixed_fee(phi, A=None, n=2000):
    """J(x0) for a fixed fee"""
    x = np.linspace(0, 2 * K, n + 1)
    J = solve_thomas(x, np.full(n + 1, phi), A)
    return np.interp(x0, x, J)


def best_fixed_fee(A=None, n=2000):
    """fixed fee with the highest J(x0): coarse grid, then a finer one around the best point"""
    coarse = np.linspace(0, phi_max, 51)
    best = coarse[np.argmax([value_fixed_fee(p, A, n) for p in coarse])]
    fine = np.linspace(best - 0.001, best + 0.001, 201)
    values = [value_fixed_fee(p, A, n) for p in fine]
    return fine[np.argmax(values)], max(values)


def best_fee_from(J, x):
    """optimal fee given J: 1 = h'(phi) J', i.e. phi = (1/J' - q1) / (2 q2), cut to [0, phi_max]"""
    dJ = np.gradient(J, x[1] - x[0])
    phi = np.clip((1 / np.maximum(dJ, 1e-12) - q1) / (2 * q2), 0, phi_max)
    phi = np.where(dJ > 0, phi, phi_max)
    phi[0] = phi[1]
    return phi


def solve_hjb(A=None, n=2000, solver=solve_thomas, tol=1e-10):
    """fixed-point iteration on the fee: guess a fee, solve for J, update the fee from J', repeat"""
    x = np.linspace(0, 2 * K, n + 1)
    phi = np.full(n + 1, 0.01)            # start from a flat 1% fee
    for iteration in range(1, 201):
        J = solver(x, phi, A)
        new_phi = best_fee_from(J, x)
        change = np.max(np.abs(new_phi - phi))
        phi = new_phi
        if change < tol:
            break
    J = solver(x, phi, A)
    return x, J, phi, iteration
