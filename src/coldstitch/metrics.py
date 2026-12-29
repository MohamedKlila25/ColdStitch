"""Business metrics. All are volume-weighted, so best-sellers count more than the long tail."""

import numpy as np
import pandas as pd


def wsmape(y, f) -> float:
    """Pooled symmetric error in [0, 2]: 2 * sum|y - f| / sum(|y| + |f|)."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    denom = (np.abs(y) + np.abs(f)).sum()
    return float(2 * np.abs(y - f).sum() / denom) if denom else 0.0


def bias(y, f) -> float:
    """Relative volume bias; positive means over-forecasting."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float((f.sum() - y.sum()) / y.sum()) if y.sum() else float("nan")


def evaluate(df: pd.DataFrame, y: str, f: str) -> dict:
    """Score at the granularities used for allocation, buying and category planning."""
    out = {"bias": bias(df[y], df[f])}
    for name, keys in {
        "article_week": ["article_id", "w"],
        "article": ["article_id"],
        "group_week": ["garment_group_no", "w"],
    }.items():
        g = df.groupby(keys, observed=True)[[y, f]].sum()
        out[f"wsmape_{name}"] = wsmape(g[y], g[f])
    return out


def paired_bootstrap(folds: list[pd.DataFrame], model: str, reference: str, n_boot=5000, seed=0) -> dict:
    """Difference in article wSMAPE, model minus reference, averaged over folds, with a 95% interval.

    Each fold holds one row per article: demand `y` and one column of totals per model. Articles are resampled within
    each fold and both models are scored on the same draw. Retraining and seed variance are not covered.
    """
    rng = np.random.default_rng(seed)
    point, draws = 0.0, np.zeros(n_boot)
    for df in folds:
        y = df["y"].to_numpy(float)
        pick = rng.integers(0, len(y), (n_boot, len(y)))
        for name, sign in ((model, 1), (reference, -1)):
            f = df[name].to_numpy(float)
            err, size = 2 * np.abs(y - f), np.abs(y) + np.abs(f)
            point += sign * err.sum() / size.sum() / len(folds)
            draws += sign * err[pick].sum(1) / size[pick].sum(1) / len(folds)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"model": model, "reference": reference, "diff": float(point), "low": float(low), "high": float(high)}
