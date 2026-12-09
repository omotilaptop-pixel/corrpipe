"""多重検定補正。NaN は検定数に数えず、結果も NaN のまま返す。"""
from __future__ import annotations

import numpy as np


def holm(p):
    """Holm 法の調整p値: p_(i)*(m-i+1) の累積最大(昇順、1で打ち切り)。"""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv, kind="stable")
    adj = np.maximum.accumulate((m - np.arange(m)) * pv[order])
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def bh(p):
    """Benjamini-Hochberg の調整p値(q値): p_(i)*m/i の、大きい順側からの累積最小。"""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv, kind="stable")
    scaled = pv[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(scaled[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out
