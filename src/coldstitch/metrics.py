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
