import numpy as np

from coldstitch import pipeline


def test_end_to_end_on_synthetic_data(cfg):
    r = pipeline.run(cfg)
    fold = r["folds"][0]
    s = {k: v["wsmape_article"] for k, v in fold["scores"].items()}
    print(s, fold["recovery"], r["markdown"])
    assert s["xgb: + text"] < s["xgb: attributes only"]
    assert s["xgb: + text"] < s["baseline: group average curve"]
    rec = {k: v["wsmape_censored_weeks"] for k, v in fold["recovery"].items()}
    assert rec["em"] < rec["naive"]
    assert abs(fold["scores"]["xgb: + text"]["bias"]) < abs(fold["scores"]["target naive (text)"]["bias"])


def test_predictions_do_not_depend_on_post_cutoff_sales(cfg):
    launch, units, price, articles = pipeline.prepare(cfg)
    cutoff = cfg["cutoffs"][0]
    cut = (np.datetime64(cutoff) - launch.launch.to_numpy()).astype("timedelta64[D]").astype(int)
    future = np.arange(units.shape[1])[None, :] >= cut[:, None]
    # Stock is ample in both runs, so the simulated buy cannot carry information about future demand.
    c = cfg | {"censoring": cfg["censoring"] | {"service": 1e9}}
    a = pipeline.run_fold(c, cutoff, launch, units, price, articles, None)[1]["forecast"]
    b = pipeline.run_fold(c, cutoff, launch, np.where(future, 3 * units + 1, units), price, articles, None)[1]
    np.testing.assert_allclose(a, b["forecast"], rtol=1e-5)
