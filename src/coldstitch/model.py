"""Launch-curve forecaster: one row per article and week, everything known at decision time."""

import logging
import os

import numpy as np
import pandas as pd
import xgboost as xgb

from .data import CATEGORICALS

log = logging.getLogger("coldstitch")
N_JOBS = int(os.environ.get("OMP_NUM_THREADS", 8))


def group_momentum(sales, avail, launch_day, group, decision_day, lookback=28):
    """Weekly rate per launched article of the same group over the weeks completed before the decision.

    Pooled sales over pooled availability, so it needs no imputation and never looks past the decision date.
    """
    n, h = sales.shape
    end = (launch_day[:, None] + 7 * (np.arange(h) + 1)).ravel()
    out = np.full(n, np.nan)
    for g in np.unique(group):
        rows = np.repeat(group == g, h)
        order = np.argsort(end[rows])
        e = end[rows][order]
        cs = np.r_[0, np.cumsum(sales.ravel()[rows][order])]
        ca = np.r_[0, np.cumsum(avail.ravel()[rows][order])]
        q = np.flatnonzero(group == g)
        hi = np.searchsorted(e, decision_day[q], "right")
        lo = np.searchsorted(e, decision_day[q] - lookback, "right")
        num, den = cs[hi] - cs[lo], ca[hi] - ca[lo]
        out[q] = np.divide(num, den, out=np.full(len(q), np.nan), where=den > 0)
    return out


def base_features(launch: pd.DataFrame, articles: pd.DataFrame, launch_price, horizon) -> pd.DataFrame:
    meta = launch.merge(articles, on="article_id", how="left", validate="one_to_one")
    n = len(meta)
    x = meta.loc[np.repeat(np.arange(n), horizon), ["article_id", "launch", *CATEGORICALS]].reset_index(drop=True)
    for c in CATEGORICALS:
        x[c] = x[c].astype("category")
    x["w"] = np.tile(np.arange(horizon), n)
    doy = (x.launch + pd.to_timedelta(7 * x.w, unit="D")).dt.dayofyear
    x["season_sin"], x["season_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    x["launch_price"] = np.repeat(launch_price, horizon)
    return x


def fit_predict(x, y, train, valid, test, params, seed=0):
    """Poisson boosting with early stopping on the latest known launches."""
    model = xgb.XGBRegressor(
        objective="count:poisson",
        eval_metric="poisson-nloglik",
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=50,
        random_state=seed,
        n_jobs=N_JOBS,
        **params,
    )
    model.fit(x[train], y[train], eval_set=[(x[valid], y[valid])], verbose=False)
    log.info("%d features, best of %d trees: %d", x.shape[1], model.n_estimators, model.best_iteration + 1)
    return model.predict(x[test]), model
