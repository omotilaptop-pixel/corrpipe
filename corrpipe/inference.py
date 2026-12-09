"""確認分析用の統計部品(numpy/scipyのみ。statsmodels非依存)。

OLS/WLS(古典・HC3標準誤差)、VIF、Breusch-Pagan、Cook距離、偏相関(Fisher CI・t検定)、
Moran's I、同等性検定(TOST)、検出力。
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def ols(y, X, w=None) -> dict:
    """y ~ 1 + X。w を与えると重み付き最小二乗(WLS)。標準誤差は古典とHC3の両方。"""
    y = np.asarray(y, float)
    X = np.asarray(X, float).reshape(len(y), -1)
    n = len(y)
    Xc = np.column_stack([np.ones(n), X])
    k = Xc.shape[1]
    sw = np.ones(n) if w is None else np.sqrt(np.asarray(w, float))
    Xw, yw = Xc * sw[:, None], y * sw
    XtXi = np.linalg.inv(Xw.T @ Xw)
    b = XtXi @ Xw.T @ yw
    e_w = yw - Xw @ b                      # 重み付き残差
    h = np.einsum("ij,jk,ik->i", Xw, XtXi, Xw)   # てこ比
    s2 = e_w @ e_w / (n - k)
    se = np.sqrt(np.diag(XtXi) * s2)
    meat = (Xw * (e_w / (1 - h))[:, None]).T @ (Xw * (e_w / (1 - h))[:, None])   # HC3
    se_hc3 = np.sqrt(np.diag(XtXi @ meat @ XtXi))
    df = n - k
    t_hc3 = b / se_hc3
    resid = y - Xc @ b
    cooks = e_w**2 / (k * s2) * h / (1 - h) ** 2
    sst = ((yw - (sw * np.average(y, weights=sw**2))) ** 2).sum()
    return dict(b=b, se=se, se_hc3=se_hc3, t_hc3=t_hc3, df=df,
                p_hc3=2 * stats.t.sf(np.abs(t_hc3), df), p_classic=2 * stats.t.sf(np.abs(b / se), df),
                resid=resid, h=h, cooks=cooks, r2=1 - (e_w @ e_w) / sst, n=n, k=k)


def vif(X) -> np.ndarray:
    """各説明変数の分散拡大係数。1/(1-R²_j)。"""
    X = np.asarray(X, float)
    if X.shape[1] == 1:
        return np.array([1.0])
    out = []
    for j in range(X.shape[1]):
        o = ols(X[:, j], np.delete(X, j, axis=1))
        out.append(1.0 / (1.0 - o["r2"]))
    return np.array(out)


def breusch_pagan(resid, X):
    """Koenker型。e² を X に回帰し LM=nR²~χ²(説明変数の数)。 -> (LM, p)"""
    X = np.asarray(X, float).reshape(len(resid), -1)
    o = ols(np.asarray(resid) ** 2, X)
    lm = len(resid) * o["r2"]
    return lm, float(stats.chi2.sf(lm, X.shape[1]))


def _resid(v, Z):
    return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]


def partial_r(x, y, Z=None, alpha: float = 0.05) -> dict:
    """Z統制の偏相関。欠損行は除外。df=n-2-k、Fisher CIは se=1/sqrt(n-3-k)。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.empty((len(x), 0)) if Z is None else np.asarray(Z, float).reshape(len(x), -1)
    m = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(Z).any(1)
    n, k = int(m.sum()), Z.shape[1]
    if n - 3 - k < 1:
        return dict(r=np.nan, n=n, k=k, df=n - 2 - k, lo=np.nan, hi=np.nan, p=np.nan, p_lower=np.nan)
    Zc = np.column_stack([np.ones(n), Z[m]])
    rx, ry = _resid(x[m], Zc), _resid(y[m], Zc)
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = n - 2 - k
    t = r * np.sqrt(df / (1 - r**2)) if abs(r) < 1 else np.inf * np.sign(r)
    se = 1 / np.sqrt(n - 3 - k)
    z, q = np.arctanh(np.clip(r, -0.999999, 0.999999)), stats.norm.ppf(1 - alpha / 2)
    return dict(r=r, n=n, k=k, df=df, lo=float(np.tanh(z - q * se)), hi=float(np.tanh(z + q * se)),
                p=float(2 * stats.t.sf(abs(t), df)), p_lower=float(stats.t.cdf(t, df)))


def moran_i(v, W) -> float:
    """Moran's I。W は2値(行標準化しない)。隣接なしの県は寄与0。"""
    v = np.asarray(v, float)
    z = v - v.mean()
    return float(len(v) / W.sum() * (z @ W @ z) / (z @ z))


def moran_perm(v, W, B: int, rng) -> tuple[float, float, float]:
    """(I, E[I]=-1/(n-1), 並べ替え両側p)。"""
    v = np.asarray(v, float)
    i0 = moran_i(v, W)
    cnt = sum(abs(moran_i(rng.permutation(v), W) - (-1 / (len(v) - 1))) >= abs(i0 + 1 / (len(v) - 1)) - 1e-12
              for _ in range(B))
    return i0, -1 / (len(v) - 1), (1 + cnt) / (B + 1)


def tost_r(r: float, n: int, k: int, margin: float, alpha: float = 0.05) -> dict:
    """相関の同等性検定。H0: |ρ|>=margin。Fisher z(se=1/sqrt(n-3-k))。p_tost は2つの片側pの大きい方。"""
    se = 1 / np.sqrt(n - 3 - k)
    z, zm = np.arctanh(r), np.arctanh(margin)
    p_lo = float(stats.norm.sf((z + zm) / se))      # H0: ρ<=-margin
    p_hi = float(stats.norm.cdf((z - zm) / se))     # H0: ρ>= margin
    q = stats.norm.ppf(1 - alpha)
    return dict(p_tost=max(p_lo, p_hi), ci90_lo=float(np.tanh(z - q * se)), ci90_hi=float(np.tanh(z + q * se)),
                equivalent=bool(max(p_lo, p_hi) < alpha))


def min_detectable_r(n: int, k: int = 0, alpha: float = 0.05, power: float = 0.8) -> float:
    """両側検定で検出力 power を満たす最小の |ρ|(Fisher z近似)。"""
    return float(np.tanh((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / np.sqrt(n - 3 - k)))


def required_n(r: float, k: int = 0, alpha: float = 0.05, power: float = 0.8) -> int:
    """真の |ρ|=r を検出するのに必要な標本数(Fisher z近似)。"""
    return int(np.ceil(((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / np.arctanh(abs(r))) ** 2 + 3 + k))
