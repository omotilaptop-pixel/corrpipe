"""全変数まとめてのブートストラップCIと並べ替え検定(seed固定)。"""
from __future__ import annotations

import numpy as np

from .corr import pearson_vec


def bootstrap_ci(x, Y, B: int, rng, alpha=0.05):
    """都道府県を復元抽出するパーセンタイル法CI。"""
    n = len(x)
    out = np.empty((B, Y.shape[1]))
    for b in range(B):
        idx = rng.integers(0, n, n)
        out[b] = pearson_vec(x[idx], Y[idx])[0]
    return (np.nanpercentile(out, 100 * alpha / 2, axis=0),
            np.nanpercentile(out, 100 * (1 - alpha / 2), axis=0))


def permutation_p(x, Y, r_obs, B: int, rng):
    """両側。p=(1+#{|r*|>=|r|})/(B+1)。"""
    cnt = np.zeros(Y.shape[1])
    for _ in range(B):
        cnt += np.abs(pearson_vec(rng.permutation(x), Y)[0]) >= np.abs(r_obs) - 1e-12
    return (1 + cnt) / (B + 1)
