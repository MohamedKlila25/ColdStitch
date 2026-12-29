"""H&M raw files -> daily and weekly demand of newly launched articles."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

CATEGORICALS = [
    "product_type_no",
    "graphical_appearance_no",
    "colour_group_code",
    "perceived_colour_master_id",
    "department_no",
    "index_group_no",
    "section_no",
    "garment_group_no",
]
TEXT = [
    "prod_name",
    "product_type_name",
    "graphical_appearance_name",
    "colour_group_name",
    "section_name",
    "garment_group_name",
    "detail_desc",
]


def load_articles(raw_dir) -> pd.DataFrame:
    df = pd.read_csv(Path(raw_dir) / "articles.csv", dtype={"article_id": str})
    df["text"] = df[TEXT].fillna("").astype(str).agg(". ".join, axis=1)
    return df[["article_id", "text", *CATEGORICALS]]


def load_daily(raw_dir) -> pd.DataFrame:
    """One row per article and day with sales: units and mean price."""
    path = Path(raw_dir) / "transactions_train.csv"
    q = (
        pl.scan_csv(path, schema_overrides={"article_id": pl.String, "t_dat": pl.Date})
        .group_by("article_id", "t_dat")
        .agg(pl.len().alias("units"), pl.col("price").mean())
    )
    return q.collect(engine="streaming").to_pandas().astype({"t_dat": "datetime64[ns]"})


def build_launches(daily: pd.DataFrame, horizon: int, burn_in_days: int):
    """Return (launch, units), where units has shape (n_articles, 7 * horizon), plus weekly prices.

    Articles already on sale during the burn-in have an unknown launch date and are excluded, as are launches
    whose horizon is not fully observed. No filter is applied on volume: that would select on the outcome.
    """
    start, end = daily.t_dat.min(), daily.t_dat.max()
    first = daily.groupby("article_id").t_dat.min()
    n_days = 7 * horizon
    ok = (first >= start + pd.Timedelta(days=burn_in_days)) & (first + pd.Timedelta(days=n_days - 1) <= end)
    launch = first[ok].sort_values(kind="stable")
    launch = pd.DataFrame({"article_id": launch.index, "launch": launch.to_numpy()})

    d = daily.merge(launch.assign(i=np.arange(len(launch))), on="article_id")
    d["day"] = (d.t_dat - d.launch).dt.days
    d = d[d.day < n_days]
    units = np.zeros((len(launch), n_days))
    units[d.i, d.day] = d.units

    value = np.zeros((len(launch), horizon))
    np.add.at(value, (d.i.to_numpy(), d.day.to_numpy() // 7), (d.price * d.units).to_numpy())
    weekly = units.reshape(len(launch), horizon, 7).sum(2)
    price = pd.DataFrame(np.where(weekly > 0, value / np.maximum(weekly, 1), np.nan)).ffill(axis=1).to_numpy()
    return launch, units, price
