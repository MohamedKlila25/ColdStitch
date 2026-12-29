import numpy as np
import pandas as pd
import pytest

from coldstitch import censoring, data, markdown, metrics, model, twins


def test_metrics_known_values():
    assert metrics.wsmape([1, 3], [1, 3]) == 0
    assert metrics.wsmape([0, 2], [2, 0]) == 2
    assert metrics.bias([10, 10], [15, 10]) == pytest.approx(0.25)


def test_build_launches_excludes_unknown_and_incomplete():
    d = pd.DataFrame(
        {
            "article_id": ["old", "old", "new", "new", "late"],
            "t_dat": pd.to_datetime(["2020-01-01", "2020-03-20", "2020-03-01", "2020-03-09", "2020-03-18"]),
            "units": [1, 1, 2, 3, 1],
            "price": [1.0, 1, 1, 0.5, 1],
        }
    )
    launch, units, price = data.build_launches(d, horizon=2, burn_in_days=30)
    assert launch.article_id.tolist() == ["new"]
    assert units.sum() == 5 and units[0, 0] == 2 and units[0, 8] == 3
    assert price.tolist() == [[1.0, 0.5]]


def test_stockouts_never_exceed_demand_and_flag_all_losses():
    rng = np.random.default_rng(0)
    units = rng.poisson(rng.gamma(1, 2, (500, 1)), (500, 56)).astype(float)
    sales, avail = censoring.simulate_stockouts(units, np.zeros(500, int), rng)
    demand = units.reshape(500, 8, 7).sum(2)
    assert (sales <= demand).all() and ((avail >= 0) & (avail <= 1)).all()
    assert (sales[avail == 1] == demand[avail == 1]).all()
    assert sales.sum() < demand.sum()


def test_em_recovers_demand_better_than_naive_and_ratio():
    rng = np.random.default_rng(1)
    n, shape = 3000, np.array([1, 1.5, 1.3, 1, 0.8, 0.6, 0.5, 0.4])
    rate = 5 * rng.gamma(1.5, 1 / 1.5, (n, 1)) * np.repeat(shape, 7) / 7
    units = rng.poisson(rate).astype(float)
    sales, avail = censoring.simulate_stockouts(units, np.zeros(n, int), rng)
    demand, lost = units.reshape(n, 8, 7).sum(2), avail < 1
    em = censoring.unconstrain_em(sales, avail, np.zeros(n, int))
    err = {
        k: metrics.wsmape(demand[lost], v[lost])
        for k, v in {"naive": sales, "ratio": censoring.unconstrain_ratio(sales, avail), "em": em}.items()
    }
    assert err["em"] < err["ratio"] and err["em"] < err["naive"], err
    assert abs(metrics.bias(demand[lost], em[lost])) < 0.10
    np.testing.assert_allclose(em[~lost], demand[~lost])


def test_twins_only_use_curves_known_at_decision():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(300, 8)).astype("float32")
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    day = np.sort(rng.integers(0, 400, 300))
    idx, _ = twins.find_twins(emb, day, day, horizon=8, k=5, chunk=64)
    i, j = np.nonzero(idx >= 0)
    assert len(i) and (day[idx[i, j]] + 56 <= day[i]).all()
    assert (idx[day < 56] == -1).all()


def test_momentum_ignores_the_future():
    rng = np.random.default_rng(0)
    day, group = np.sort(rng.integers(0, 300, 200)), rng.integers(0, 3, 200)
    sales, avail = rng.poisson(5, (200, 8)).astype(float), np.ones((200, 8))
    decision = np.minimum(day, 150)
    before = model.group_momentum(sales, avail, day, group, decision)
    future = day[:, None] + 7 * (np.arange(8) + 1) > 150
    after = model.group_momentum(np.where(future, 1e6, sales), avail, day, group, decision)
    np.testing.assert_allclose(before[day >= 150], after[day >= 150])


def test_dml_corrects_confounded_elasticity():
    rng = np.random.default_rng(0)
    n = 20000
    z = rng.normal(size=n)
    t = np.log(1 - np.clip(0.25 - 0.12 * z + rng.normal(0, 0.1, n), 0, 0.6))
    y = rng.poisson(np.exp(1 + 0.8 * z - 1.8 * t))
    b, se = markdown.dml_elasticity(y, t, np.c_[z, rng.normal(size=n)], np.arange(n))
    naive = np.polyfit(t, np.log(y + 0.5), 1)[0]
    assert abs(b + 1.8) < max(4 * se, 0.15), (b, se)
    assert abs(naive + 1.8) > 0.5


def test_markdown_plan_is_feasible_and_near_optimal():
    rng = np.random.default_rng(0)
    base = rng.uniform(1, 10, (60, 5))
    stock = np.ceil(base.sum(1) * rng.uniform(0.8, 2.5, 60))
    plan = markdown.optimise_markdowns(base, stock, rng.uniform(10, 50, 60), -2.0, [0, 0.2, 0.4], 0.05)
    assert plan["spend"] <= plan["budget"]
    assert (np.diff(plan["discounts"], axis=1) >= 0).all() and (plan["leftover"] >= -1e-9).all()
    total = plan["value"].sum()
    assert plan["value_no_markdown"].sum() <= total <= plan["upper_bound"] + 1e-6
    assert plan["upper_bound"] / total - 1 < 0.01


def test_paired_bootstrap_separates_real_gains_from_noise():
    rng = np.random.default_rng(0)
    folds = []
    for _ in range(3):
        y = rng.gamma(1, 100, 300)
        noise = {"ref": 0.6, "same": 0.6, "better": 0.2}
        folds.append(pd.DataFrame({"y": y} | {k: y * rng.lognormal(0, s, 300) for k, s in noise.items()}))
    better = metrics.paired_bootstrap(folds, "better", "ref")
    same = metrics.paired_bootstrap(folds, "same", "ref")
    assert better["low"] < better["diff"] < better["high"] < 0
    assert same["low"] < 0 < same["high"]
    expected = np.mean([metrics.wsmape(f.y, f.better) - metrics.wsmape(f.y, f.ref) for f in folds])
    assert better["diff"] == pytest.approx(expected)
