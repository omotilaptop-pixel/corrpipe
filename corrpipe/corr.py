"""ベクトル化した相関計算(基準変数 x と多数の変数 Y)。欠損はペアワイズ除外。"""
from __future__ import annotations

import numpy as np
from scipy import stats


def pearson_vec(x: np.ndarray, Y: np.ndarray):
    """x:(n,)  Y:(n,p) -> (r:(p,), n:(p,))。ペアワイズ完全case。"""
    x = np.asarray(x, float)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    m = ~np.isnan(Y) & ~np.isnan(x)[:, None]
    n = m.sum(0).astype(float)
    xm = np.where(m, x[:, None], 0.0)
    Ym = np.where(m, Y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = xm.sum(0) / n
        my = Ym.sum(0) / n
        dx = np.where(m, x[:, None] - mx, 0.0)
        dy = np.where(m, Y - my, 0.0)
        r = (dx * dy).sum(0) / np.sqrt((dx**2).sum(0) * (dy**2).sum(0))
    return np.clip(r, -1.0, 1.0), n


def fisher_ci(r, n, alpha: float = 0.05):
    """Fisher z による r の (1-alpha) 信頼区間。"""
    r = np.asarray(r, float)
    n = np.asarray(n, float)
    z = np.arctanh(np.clip(r, -0.999999999, 0.999999999))
    with np.errstate(invalid="ignore", divide="ignore"):
        se = 1.0 / np.sqrt(n - 3)
    q = stats.norm.ppf(1 - alpha / 2)
    return np.tanh(z - q * se), np.tanh(z + q * se)


def pearson_p(r, n):
    """H0: ρ=0 の両側p値(t検定)。"""
    r = np.asarray(r, float)
    n = np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = r * np.sqrt((n - 2) / (1 - r**2))
    return 2 * stats.t.sf(np.abs(t), n - 2)


def partial_corr(x, y, Z) -> float:
    """Z を統制した x,y の偏相関(残差の相関)。"""
    Z = np.column_stack([np.ones(len(x)), np.asarray(Z, float).reshape(len(x), -1)])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])
