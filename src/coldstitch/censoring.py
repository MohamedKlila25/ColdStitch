"""Stock-out simulation and demand unconstraining.

H&M publishes no stock. Its sales are therefore taken as true demand, and stock-outs are simulated on top, which
gives a ground truth to score each correction against.
"""

import numpy as np
from scipy.special import digamma, gammaln


def simulate_stockouts(units, group, rng, rho=0.6, noise=0.35, service=1.0, replenish_prob=0.3):
    """Deplete a finite stock day by day. Returns weekly (sales, availability in [0, 1]).

    Buyers only partly anticipate hits: log-buy shrinks log-demand towards the group mean (weight `rho`). Stock-outs
    thus concentrate on best-sellers, so availability is endogenous, as in a real store network.
    """
    n, days = units.shape
    log_total = np.log1p(units.sum(1))
    codes = np.unique(group, return_inverse=True)[1]
    mean = np.bincount(codes, log_total) / np.bincount(codes)
    log_buy = rho * log_total + (1 - rho) * mean[codes] + rng.normal(0, noise, n)
    buy = np.ceil(service * np.exp(log_buy))
    replenish_day = np.where(rng.random(n) < replenish_prob, rng.integers(14, days, n), -1)

    sales, avail = np.zeros_like(units), np.zeros_like(units)
    stock = buy.copy()
    for t in range(days):
        stock += np.where(replenish_day == t, np.ceil(0.5 * buy), 0)
        want = units[:, t]
        sales[:, t] = np.minimum(want, stock)
        # Fraction of the day on shelf: 1 if demand is served, else the share served before running out.
        avail[:, t] = np.where(stock <= 0, 0.0, np.where(want <= stock, 1.0, stock / np.maximum(want, 1)))
        stock -= sales[:, t]
    weeks = (n, days // 7, 7)
    return sales.reshape(weeks).sum(2), avail.reshape(weeks).mean(2)


def unconstrain_ratio(sales, avail, floor=0.15):
    """Usual rule of thumb: divide by availability. Unstable when availability is low."""
    return np.where(avail > 0, sales / np.maximum(avail, floor), 0.0)


def unconstrain_em(sales, avail, group, n_iter=60):
    """Counterfactual demand under full availability, from a Gamma-Poisson model fitted by EM.

    demand_iw ~ Poisson(theta_i * m_gw), theta_i ~ Gamma(alpha_g, alpha_g), observed with exposure avail_iw.
    A stock-out is a stopping time of the sales process, so the exposure likelihood stays valid although
    availability depends on demand. The item effect theta_i handles selection: hits leave the shelf first, and
    pooling the survivors would underestimate late-life demand. Only the unobserved part is imputed.
    """
    out = np.empty_like(sales, dtype=float)
    grid = np.geomspace(0.05, 50, 200)
    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        s, a = sales[idx], avail[idx]
        m = (s.sum(0) + 0.5) / (a.sum(0) + 1.0)
        alpha = 1.0
        for _ in range(n_iter):
            shape, rate = alpha + s.sum(1), alpha + a @ m
            theta, log_theta = shape / rate, digamma(shape) - np.log(rate)
            m = (s.sum(0) + 1e-6) / (a.T @ theta + 1e-6)
            alpha = grid[np.argmax(grid * np.log(grid) - gammaln(grid) + grid * (log_theta - theta).mean())]
        theta = (alpha + s.sum(1)) / (alpha + a @ m)
        out[idx] = s + (1 - a) * theta[:, None] * m
    return out
