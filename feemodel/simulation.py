"""Monte Carlo with Euler-Maruyama: X_{k+1} = X_k + [f(X_k) - h(phi)] X_k dt + sigma X_k sqrt(dt) Z."""
import numpy as np

from .parameters import sigma, c, delta, x0
from .model import f, h


def simulate_fixed_fee(phi, A=None, n_paths=2000, years=150, dt=1/252, seed=0):
    """AUM of n_paths funds after `years` under a fixed fee"""
    rng = np.random.default_rng(seed)
    X = np.full(n_paths, x0)
    for k in range(int(years / dt)):
        z = rng.standard_normal(n_paths)
        X = X + (f(X, A) - h(phi)) * X * dt + sigma * X * np.sqrt(dt) * z
        X = np.maximum(X, 0)
    return X


def value_monte_carlo(phi, A=None, n_paths=4000, years=100, dt=1/252, seed=2026):
    """discounted profit of a fixed fee: mean and standard error"""
    rng = np.random.default_rng(seed)
    X = np.full(n_paths, x0)
    value = np.zeros(n_paths)
    for k in range(int(round(years / dt))):
        z = rng.standard_normal(n_paths)
        value += np.exp(-delta * k * dt) * (phi - c) * X * dt
        X = X + (f(X, A) - h(phi)) * X * dt + sigma * X * np.sqrt(dt) * z
        X = np.maximum(X, 0)
    return value.mean(), value.std() / np.sqrt(n_paths)


def compare_rules(rules, x_star, phi_star, A=None, n_paths=4000, years=100, dt=1/252, seed=2026):
    """discounted profit of each rule on each path, with the same shocks for every rule.

    rules: name -> ("fixed", fee) or ("reset", years between updates of the optimal fee; 0 = every step)
    x_star, phi_star: the optimal fee on a grid (from solve_hjb)"""
    rng = np.random.default_rng(seed)
    X = {name: np.full(n_paths, x0) for name in rules}
    fee = {}
    for name, (kind, value) in rules.items():
        if kind == "fixed":
            fee[name] = np.full(n_paths, value)
        else:
            fee[name] = np.interp(X[name], x_star, phi_star)
    profit = {name: np.zeros(n_paths) for name in rules}

    for k in range(int(round(years / dt))):
        z = rng.standard_normal(n_paths)                   # the same shocks for every rule
        discount = np.exp(-delta * k * dt)
        for name, (kind, value) in rules.items():
            x = X[name]
            if kind == "reset":
                if value == 0 or k % int(round(value / dt)) == 0:
                    fee[name] = np.interp(x, x_star, phi_star)
            p = fee[name]
            profit[name] += discount * (p - c) * x * dt
            x = x + (f(x, A) - h(p)) * x * dt + sigma * x * np.sqrt(dt) * z
            X[name] = np.maximum(x, 0)
    return profit


def one_path(rule, x_star, phi_star, fixed_fee=None, A=None, years=40, dt=1/252, seed=7):
    """AUM and fee along one path; rule is "optimal", "yearly" (reset once a year) or "fixed" """
    n_steps = int(years / dt)
    shocks = np.random.default_rng(seed).standard_normal(n_steps)
    x = x0
    p = fixed_fee if rule == "fixed" else np.interp(x, x_star, phi_star)
    X_path, fee_path = np.zeros(n_steps), np.zeros(n_steps)
    for k in range(n_steps):
        if rule == "optimal" or (rule == "yearly" and k % int(round(1 / dt)) == 0):
            p = np.interp(x, x_star, phi_star)
        X_path[k], fee_path[k] = x, p
        x = max(x + (f(x, A) - h(p)) * x * dt + sigma * x * np.sqrt(dt) * shocks[k], 0)
    return np.arange(n_steps) * dt, X_path, fee_path
