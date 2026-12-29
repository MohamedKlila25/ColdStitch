"""End-to-end run: `coldstitch --config config.yaml`."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from . import censoring, data, embeddings, markdown, metrics, model, twins

log = logging.getLogger("coldstitch")


def prepare(cfg):
    """Load raw files once and cache the daily aggregate."""
    work = Path(cfg["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    cache = work / "daily.parquet"
    if cache.exists():
        daily = pd.read_parquet(cache)
    else:
        daily = data.load_daily(cfg["raw_dir"])
        daily.to_parquet(cache)
    launch, units, price = data.build_launches(daily, cfg["horizon"], cfg["burn_in_days"])
    articles = data.load_articles(cfg["raw_dir"])
    if cfg.get("index_groups"):
        segment = articles.article_id[articles.index_group_no.isin(cfg["index_groups"])]
        keep = launch.article_id.isin(segment).to_numpy()
        launch, units, price = launch[keep].reset_index(drop=True), units[keep], price[keep]
    log.info("%d launches, %s to %s", len(launch), launch.launch.min().date(), launch.launch.max().date())
    return launch, units, price, articles


def raw_embeddings(cfg, launch, texts):
    """CLIP vectors do not depend on the cutoff, so they are computed once and cached."""
    e = cfg["embedding"]
    if e["backend"] == "tfidf":
        return None
    cache = Path(cfg["work_dir"]) / "clip.npz"
    ids = launch.article_id.to_numpy(str)
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["ids"], ids):
            return z["txt"], z["img"]
    txt, img = embeddings.clip_embeddings(
        ids, texts, cfg.get("image_root", cfg["raw_dir"]), e["model"], e["batch_size"]
    )
    np.savez(cache, ids=ids, txt=txt, img=img)
    log.info("photos found for %.1f%% of launches", 100 * (np.abs(img).sum(1) > 0).mean())
    return txt, img


def run_fold(cfg, cutoff, launch, units, price, articles, clip):
    h = cfg["horizon"]
    day = (launch.launch - launch.launch.min()).dt.days.to_numpy()
    cut = (pd.Timestamp(cutoff) - launch.launch.min()).days
    known = day + 7 * h <= cut
    test = (day >= cut) & (day < cut + cfg["launch_window_days"])
    if known.sum() < 100 or not test.any():
        raise ValueError(f"cutoff {cutoff}: {known.sum()} known launches and {test.sum()} test launches")
    decision = np.where(day >= cut, cut, day)

    meta = launch.merge(articles, on="article_id", how="left", validate="one_to_one")
    group = meta.garment_group_no.to_numpy()
    demand = units.reshape(len(launch), h, 7).sum(2)
    rng = np.random.default_rng(cfg["seed"])
    sales, avail = censoring.simulate_stockouts(units, group, rng, **cfg["censoring"])

    # Only `known` rows of these targets are ever read: as training labels or as twin curves.
    em = np.zeros_like(sales)
    em[known] = censoring.unconstrain_em(sales[known], avail[known], group[known])
    targets = {"naive": sales, "ratio": censoring.unconstrain_ratio(sales, avail), "em": em, "oracle": demand}
    lost = (1 - avail[known]) > 0
    recovery = {
        name: {
            "wsmape_censored_weeks": metrics.wsmape(demand[known][lost], t[known][lost]),
            "bias_censored_weeks": metrics.bias(demand[known][lost], t[known][lost]),
        }
        for name, t in targets.items()
        if name != "oracle"
    }

    e, seed = cfg["embedding"], cfg["seed"]
    fit = day < cut
    emb = {"text": embeddings.tfidf_embeddings(meta.text, fit, e["dim"], seed)}
    if clip is not None:
        emb = {
            "text": embeddings.reduce(clip[:1], fit, e["dim"], seed),
            "image": embeddings.reduce(clip[1:], fit, e["dim"], seed),
            "text+image": embeddings.reduce(clip, fit, e["dim"], seed),
        }
    neighbours = {m: twins.find_twins(v, day, decision, h, cfg["twins"]["k"]) for m, v in emb.items()}
    main = list(emb)[-1]

    x = model.base_features(launch, articles, price[:, 0], h)
    ids = x[["article_id", "w", "garment_group_no"]]
    x = x.drop(columns=["article_id", "launch"])
    x["momentum"] = np.repeat(model.group_momentum(sales, avail, day, group, decision), h)
    valid_from = np.quantile(day[known], 0.85)
    rows = {
        k: np.repeat(v, h)
        for k, v in {
            "train": known & (day < valid_from),
            "valid": known & (day >= valid_from),
            "test": test,
        }.items()
    }

    def features(modality, target):
        idx, sim = neighbours[modality]
        cols = twins.twin_features(twins.twin_curves(target, idx, sim), sim)
        vec = np.repeat(emb[modality], h, axis=0)
        return pd.concat([x, pd.DataFrame(cols), pd.DataFrame(vec).add_prefix("emb_")], axis=1)

    def predict(xx, target):
        return model.fit_predict(xx, target.ravel(), rows["train"], rows["valid"], rows["test"], cfg["model"], seed)

    preds, importance = {}, None
    g_mean = pd.DataFrame(em[known]).groupby(group[known]).mean()
    preds["baseline: group average curve"] = g_mean.reindex(group[test]).fillna(em[known].mean()).to_numpy().ravel()
    preds[f"twins only ({main})"] = np.nan_to_num(twins.twin_curves(em, *neighbours[main])[test]).ravel()
    preds["xgb: attributes only"] = predict(x, em)[0]
    for m in emb:
        preds[f"xgb: + {m}"], fitted = predict(features(m, em), em)
    importance = pd.Series(fitted.get_booster().get_score(importance_type="total_gain"))
    preds[f"target naive ({main})"] = predict(features(main, sales), sales)[0]
    preds[f"target ratio ({main})"] = predict(features(main, targets["ratio"]), targets["ratio"])[0]
    preds[f"target oracle ({main})"] = predict(features(main, demand), demand)[0]

    out = ids[rows["test"]].assign(y=demand[test].ravel())
    scores = {name: metrics.evaluate(out.assign(f=p), "y", "f") for name, p in preds.items()}
    summary = {
        "cutoff": cutoff,
        "n_train": int(known.sum()),
        "n_test": int(test.sum()),
        "lost_demand_share": float(1 - sales[known].sum() / demand[known].sum()),
        "recovery": recovery,
        "scores": scores,
        "top_features": (importance / importance.sum()).nlargest(12).round(4).to_dict(),
    }
    best = preds[f"xgb: + {main}"].reshape(-1, h)
    totals = pd.DataFrame({"y": demand[test].sum(1)} | {k: p.reshape(-1, h).sum(1) for k, p in preds.items()})
    return summary, {
        "known": known,
        "totals": totals,
        "test": test,
        "forecast": best,
        "demand": demand,
        "group": group,
        "day": day,
    }


def run_markdown(cfg, price, fold):
    """Elasticity from known launches, then a plan for the launches of the last fold."""
    known, h = fold["known"], cfg["horizon"]
    y, p = fold["demand"][known], price[known]
    w = np.tile(np.arange(1, h), (known.sum(), 1))
    ratio = np.log(np.clip(p / p[:, :1], 0.2, 1.25))
    past = np.cumsum(y, axis=1)[:, :-1] / w
    season = (fold["day"][known][:, None] + 7 * w) % 365
    group = np.unique(fold["group"], return_inverse=True)[1]
    x = np.stack(
        [
            w,
            y[:, :-1],
            past,
            ratio[:, :-1],
            season,
            np.repeat(p[:, :1], h - 1, 1),
            np.repeat(group[known][:, None], h - 1, 1),
        ],
        axis=-1,
    ).reshape(-1, 7)
    arts = np.repeat(np.arange(known.sum()), h - 1)
    b, se = markdown.dml_elasticity(y[:, 1:].ravel(), ratio[:, 1:].ravel(), x, arts, seed=cfg["seed"])
    naive = np.polyfit(ratio[:, 1:].ravel(), np.log(y[:, 1:].ravel() + 0.5), 1)[0]
    summary = {"elasticity_dml": b, "elasticity_se": se, "elasticity_naive_ols": float(naive)}
    if b >= 0:
        log.warning("non-negative elasticity (%.2f): markdown plan skipped", b)
        return summary
    rng = np.random.default_rng(cfg["seed"])
    f = fold["forecast"]
    stock = np.ceil(f.sum(1) * rng.uniform(0.8, 1.8, len(f)))
    plan = markdown.optimise_markdowns(f, stock, price[fold["test"], 0], b, **cfg["markdown"])
    return summary | {
        "expected_value_gain": float(plan["value"].sum() / plan["value_no_markdown"].sum() - 1),
        "leftover_change": float(plan["leftover"].sum() / plan["leftover_no_markdown"].sum() - 1),
        "budget_used": plan["spend"] / plan["budget"],
        "optimality_gap": plan["upper_bound"] / float(plan["value"].sum()) - 1,
        "mean_discount_by_week": plan["discounts"].mean(0).round(3).tolist(),
    }


def run(cfg):
    launch, units, price, articles = prepare(cfg)
    texts = launch.merge(articles, on="article_id", how="left").text.fillna("").to_numpy()
    clip = raw_embeddings(cfg, launch, texts)
    jobs = min(cfg.get("fold_jobs", 1), len(cfg["cutoffs"]))
    done = Parallel(jobs)(delayed(run_fold)(cfg, c, launch, units, price, articles, clip) for c in cfg["cutoffs"])
    folds, fold = [summary for summary, _ in done], done[-1][1]
    for f in folds:
        log.info("fold %s\n%s", f["cutoff"], pd.DataFrame(f["scores"]).T.round(3).to_string())
    totals = [f["totals"] for _, f in done]
    names = list(totals[0].columns[1:])
    main_model = [n for n in names if n.startswith("xgb: + ")][-1]
    pairs = [(n, "xgb: attributes only") for n in names if n.startswith(("baseline", "twins", "xgb: + "))]
    pairs += [(main_model, n) for n in names if n.startswith("target ")]
    intervals = [metrics.paired_bootstrap(totals, a, b, seed=cfg["seed"]) for a, b in pairs]
    log.info("article wSMAPE differences\n%s", pd.DataFrame(intervals).round(3).to_string())
    result = {"folds": folds, "intervals": intervals, "markdown": run_markdown(cfg, price, fold)}
    report = Path(cfg["report_dir"])
    report.mkdir(parents=True, exist_ok=True)
    (report / "results.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(yaml.safe_load(Path(args.config).read_text()))


if __name__ == "__main__":
    main()
