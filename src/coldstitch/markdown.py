"""Causal price elasticity, then markdown planning under stock and budget constraints."""

from itertools import combinations_with_replacement

import numpy as np
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from .model import N_JOBS


def dml_elasticity(demand, log_price_ratio, x, groups, n_iter=5, n_splits=3, seed=0):
    """Elasticity b in E[demand | X, T] = g(X) * exp(b * T), T = log(price / launch price).

    Markdowns are decided because demand slows down, so a raw regression is confounded. Both demand and price are
    residualised on X with models cross-fitted by article, using an orthogonal moment that accepts zero sales:
    E[(demand * exp(-b T) - g(X)) * (T - e(X))] = 0. Returns (estimate, cluster-robust standard error).
    """
    y, t = np.asarray(demand, float), np.asarray(log_price_ratio, float)
    folds = list(GroupKFold(n_splits).split(x, groups=groups))

    def crossfit(target, objective):
        out = np.empty(len(target))
        for tr, te in folds:
            m = xgb.XGBRegressor(
                objective=objective,
                n_estimators=150,
                learning_rate=0.1,
                max_depth=5,
                min_child_weight=20,
                random_state=seed,
                n_jobs=N_JOBS,
            )
            out[te] = m.fit(x[tr], target[tr]).predict(x[te])
        return out

    t_res = t - crossfit(t, "reg:squarederror")
    b = 0.0
    for _ in range(n_iter):
        g = crossfit(y * np.exp(-b * t), "count:poisson")
        old = b
        for _ in range(20):  # Newton steps on the moment condition, g held fixed
            adj = y * np.exp(-b * t)
            slope = -(adj * t * t_res).mean()
            step = ((adj - g) * t_res).mean() / slope
            b -= float(np.clip(step, -1, 1))
            if abs(step) < 1e-6:
                break
        if abs(b - old) < 1e-3:
            break
    psi = (y * np.exp(-b * t) - g) * t_res
    slope = -(y * np.exp(-b * t) * t * t_res).mean()
    clusters = np.bincount(np.unique(groups, return_inverse=True)[1], psi)
    return b, float(np.sqrt((clusters**2).sum()) / len(y) / abs(slope))


def fill_budget(value, given, best, budget, max_swaps=200):
    """Greedily spend what the multiplier solution leaves over: take the best single-article swap that still fits."""
    rows, best = np.arange(len(best)), best.copy()
    for _ in range(max_swaps):
        cost = given[rows, best]
        gain = np.where(given - cost[:, None] <= budget - cost.sum(), value - value[rows, best][:, None], 0)
        i, j = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[i, j] <= 1e-9:
            break
        best[i] = j
    return best


def optimise_markdowns(base, stock, price, elasticity, levels, budget_share, salvage=0.2, tol=1e-4):
    """Pick one non-decreasing discount path per article, maximising revenue plus salvage value.

    All monotone paths are enumerated per article. The shared budget (discount given away <= budget_share of
    full-price revenue without markdown) is priced by a Lagrange multiplier found by bisection, then topped up.
    """
    n, h = base.shape
    paths = np.array(list(combinations_with_replacement(sorted(levels), h)))
    lift = (1 - paths) ** elasticity
    left = np.repeat(stock[:, None], len(paths), 1).astype(float)
    revenue, given = np.zeros_like(left), np.zeros_like(left)
    for w in range(h):
        sold = np.minimum(base[:, [w]] * lift[:, w], left)
        left -= sold
        revenue += sold * price[:, None] * (1 - paths[:, w])
        given += sold * price[:, None] * paths[:, w]
    value = revenue + salvage * price[:, None] * left
    rows = np.arange(n)
    budget = budget_share * (np.minimum(base.sum(1), stock) * price).sum()

    def solve(lam):
        best = np.argmax(value - lam * given, axis=1)
        return best, given[rows, best].sum()

    lo, hi = 0.0, 0.0
    best, spend = solve(0.0)
    if spend > budget:
        hi = 1.0
        while solve(hi)[1] > budget:
            hi *= 2
        while hi - lo > tol:
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if solve(mid)[1] > budget else (lo, mid)
        best, spend = solve(hi)
        best = fill_budget(value, given, best, budget)
        spend = given[rows, best].sum()
    return {
        "discounts": paths[best],
        "value": value[rows, best],
        "value_no_markdown": value[:, 0],
        "leftover": left[rows, best],
        "leftover_no_markdown": left[:, 0],
        "spend": float(spend),
        "budget": float(budget),
        "shadow_price": hi,
        # Lagrangian dual bound: no feasible plan can beat it.
        "upper_bound": float((value - hi * given).max(1).sum() + hi * budget),
    }
