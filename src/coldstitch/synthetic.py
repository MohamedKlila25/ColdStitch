"""Small data set in the H&M file format with known demand drivers. For tests and smoke runs only."""

from pathlib import Path

import numpy as np
import pandas as pd

STYLES = ["slim", "oversized", "cropped", "pleated", "ribbed", "quilted", "satin", "denim", "linen", "floral"]
TYPES = ["dress", "sweater", "trousers", "jacket", "shirt", "skirt"]
COLOURS = ["black", "white", "red", "blue", "green"]
ELASTICITY = -1.8


def make_dataset(raw_dir, n_articles=3000, seed=0):
    rng = np.random.default_rng(seed)
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    ty, co = rng.integers(0, len(TYPES), n_articles), rng.integers(0, len(COLOURS), n_articles)
    st = np.array([rng.choice(len(STYLES), 2, replace=False) for _ in range(n_articles)])
    # Style effects are visible in the description only, never in the structured attributes.
    level = np.exp(
        1.6
        + rng.normal(0, 0.4, len(TYPES))[ty]
        + rng.normal(0, 0.2, len(COLOURS))[co]
        + rng.normal(0, 0.7, len(STYLES))[st].sum(1)
        + rng.normal(0, 0.4, n_articles)
    )
    name = [f"{STYLES[a]} {STYLES[b]} {TYPES[t]}" for (a, b), t in zip(st, ty, strict=True)]
    ids = [f"{i:010d}" for i in range(100_000_000, 100_000_000 + n_articles)]
    pd.DataFrame(
        {
            "article_id": ids,
            "prod_name": name,
            "product_type_no": ty,
            "product_type_name": [TYPES[t] for t in ty],
            "graphical_appearance_no": 1,
            "graphical_appearance_name": "Solid",
            "colour_group_code": co,
            "colour_group_name": [COLOURS[c] for c in co],
            "perceived_colour_master_id": co,
            "department_no": ty,
            "index_group_no": 1,
            "section_no": ty % 3,
            "section_name": "Womens",
            "garment_group_no": ty,
            "garment_group_name": [TYPES[t] for t in ty],
            "detail_desc": [f"A {n} in {COLOURS[c]}" for n, c in zip(name, co, strict=True)],
        }
    ).to_csv(raw / "articles.csv", index=False)

    weeks, horizon = 100, 16
    launch = rng.integers(0, weeks - 10, n_articles)
    price = rng.uniform(0.01, 0.06, n_articles)
    w = np.arange(horizon)
    peak = rng.uniform(1, 3, len(TYPES))[ty][:, None]
    curve = np.exp(1 - w / peak) * (w + 1) / peak
    week = launch[:, None] + w
    base = level[:, None] * curve * (1 + 0.3 * np.sin(2 * np.pi * week / 52 + ty[:, None]))
    # Confounding: slow weeks get deeper markdowns.
    slow = 1 / (1 + np.exp(2 * np.log(base + 0.3)))
    disc = np.where(w >= 2, np.clip(0.5 * slow + rng.normal(0, 0.12, base.shape), 0, 0.6), 0)
    demand = rng.poisson(base * (1 - disc) ** ELASTICITY)
    i, j = np.nonzero(demand * (week < weeks))
    rep = demand[i, j]
    i, j = np.repeat(i, rep), np.repeat(j, rep)
    day = 7 * week[i, j] + rng.integers(0, 7, len(i))
    pd.DataFrame(
        {
            "t_dat": (pd.Timestamp("2018-09-20") + pd.to_timedelta(day, unit="D")).strftime("%Y-%m-%d"),
            "customer_id": "c",
            "article_id": np.array(ids)[i],
            "price": price[i] * (1 - disc[i, j]),
            "sales_channel_id": 2,
        }
    ).to_csv(raw / "transactions_train.csv", index=False)
