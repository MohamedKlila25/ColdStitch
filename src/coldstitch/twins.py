"""Twin products: similar past articles whose sales curve was fully known at decision time."""

import numpy as np
import pandas as pd


def find_twins(emb, launch_day, decision_day, horizon, k, chunk=1024):
    """Top-k cosine neighbours j with launch_j + horizon <= decision_i. Missing neighbours are -1."""
    known_from = launch_day + 7 * horizon
    n = len(emb)
    k = min(k, n)
    idx, sim = np.full((n, k), -1), np.full((n, k), np.nan, "float32")
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        score = emb[s:e] @ emb.T
        score[known_from[None, :] > decision_day[s:e, None]] = -np.inf
        top = np.argpartition(-score, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(score, top, 1)
        order = np.argsort(-val, axis=1)
        top, val = np.take_along_axis(top, order, 1), np.take_along_axis(val, order, 1)
        ok = np.isfinite(val)
        idx[s:e], sim[s:e] = np.where(ok, top, -1), np.where(ok, val, np.nan)
    return idx, sim


def twin_curves(target, idx, sim, temperature=0.05):
    """Similarity-weighted mean demand curve of the twins, shape (n, horizon). NaN without any twin."""
    ok = idx >= 0
    best = np.where(ok.any(1), np.nanmax(np.where(ok, sim, -9), axis=1), 0)[:, None]
    w = np.where(ok, np.exp((np.nan_to_num(sim) - best) / temperature), 0.0)
    total = w.sum(1, keepdims=True)
    curve = np.einsum("nk,nkh->nh", w, target[idx])
    return np.divide(curve, total, out=np.full_like(curve, np.nan), where=total > 0)


def twin_features(curve, sim) -> dict:
    """Level, shape, speed and acceleration of the twin curve, one value per article and week."""
    total = curve.sum(1, keepdims=True)
    share = curve / np.maximum(total, 1e-6)
    speed = np.diff(share, axis=1, prepend=share[:, :1])
    accel = np.diff(speed, axis=1, prepend=speed[:, :1])
    flat = lambda v: np.broadcast_to(v, curve.shape).ravel()  # noqa: E731
    mean_sim = pd.DataFrame(sim).mean(axis=1).to_numpy()[:, None]
    return {
        "twin_level": curve.ravel(),
        "twin_total": flat(total),
        "twin_share": share.ravel(),
        "twin_speed": speed.ravel(),
        "twin_accel": accel.ravel(),
        "twin_sim_top": flat(sim[:, :1]),
        "twin_sim_mean": flat(mean_sim),
    }
