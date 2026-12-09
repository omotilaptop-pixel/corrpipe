"""相関分析の本体(SSDSE-D 単体版)。"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .corr import fisher_ci, pearson_p, pearson_vec
from .multitest import bh, holm
from .resample import bootstrap_ci, permutation_p
from .ssdse import Ssdse, by_sex

log = logging.getLogger("corrpipe")

LIMITS = ("都道府県単位の相関(生態学的相関)であり、個人レベルの因果は示せない。"
          "多数の変数を調べる探索的分析のため、補正前p値だけで有意とは判断しない。")


@dataclass
class Result:
    table: pd.DataFrame
    exclusions: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _select_columns(df, cols, cfg: Config, sex, res: Result):
    keep = []
    for c in cols:
        v = df[c].values.astype(float)
        nv = int((~np.isnan(v)).sum())
        if nv < cfg.min_valid:
            res.exclusions.append(dict(sex=sex, code=c, reason=f"有効値{nv}件<{cfg.min_valid}"))
        elif np.nanstd(v) == 0:
            res.exclusions.append(dict(sex=sex, code=c, reason="分散ゼロ"))
        else:
            keep.append(c)
    return keep


def run_correlations(s: Ssdse, cfg: Config) -> Result:
    res = Result(pd.DataFrame())
    rows = []
    allnum = [c for c in s.data.columns if c in s.labels]
    for ci, crit in enumerate(cfg.criteria):
        if crit not in s.labels:
            raise KeyError(f"基準変数 {crit} がデータにありません")
        for si, sex in enumerate(cfg.sexes):
            df = by_sex(s, sex)
            if len(df) != 47:
                res.warnings.append(f"{sex}: 都道府県数が47ではなく{len(df)}件")
            if df[crit].isna().any():
                res.warnings.append(f"{sex}: 基準変数{crit}に欠損あり")
            cols = _select_columns(df, [c for c in allnum if c != crit], cfg, sex, res)
            x = df[crit].values.astype(float)
            Y = df[cols].values.astype(float)
            r, n = pearson_vec(x, Y)
            lo, hi = fisher_ci(r, n)
            p = pearson_p(r, n)
            xr = pd.Series(x).rank().values
            Yr = pd.DataFrame(Y).rank().values
            rho = pearson_vec(xr, Yr)[0]
            tau = np.array([stats.kendalltau(x, Y[:, j], nan_policy="omit")[0] for j in range(Y.shape[1])])
            rng = np.random.default_rng([cfg.seed, ci, si])
            if cfg.bootstrap:
                blo, bhi = bootstrap_ci(x, Y, cfg.bootstrap, rng, cfg.alpha)
            else:
                blo = bhi = np.full(len(cols), np.nan)
            pperm = permutation_p(x, Y, r, cfg.permutation, rng) if cfg.permutation else np.full(len(cols), np.nan)
            psel = pperm if cfg.permutation else p   # 補正の基準p(並べ替えがあればそれ)
            t = pd.DataFrame(dict(
                criterion=crit, sex=sex, code=cols, label=[s.labels[c] for c in cols], n=n.astype(int),
                pearson_r=r, ci_lo=lo, ci_hi=hi, p_t=p, spearman_rho=rho, kendall_tau=tau,
                boot_lo=blo, boot_hi=bhi, p_perm=pperm,
            ))
            t["p_holm"] = holm(psel)
            t["p_bh"] = bh(psel)
            t["sig_holm"] = t.p_holm < cfg.alpha
            t["sig_bh"] = t.p_bh < cfg.alpha
            t["sig_raw_only"] = (psel < cfg.alpha) & ~t.sig_bh   # 補正前のみ有意(区別して表示)
            # 部分-全体関係の自動検出(同じ調査区分のコード接頭辞で |r| が極端に高い)
            pw = (t.code.str[:2] == crit[:2]) & (t.pearson_r.abs() >= 0.9)
            t["part_whole_suspect"] = pw
            for c, rv in zip(t.code[pw], t.pearson_r[pw]):
                res.warnings.append(f"{sex}: {crit}と{c}は r={rv:.3f} で部分-全体関係の疑い(統制すると関連が消える可能性)")
            rows.append(t)
            log.info("%s x %s: %d変数 (除外 %d)", crit, sex, len(cols), len(allnum) - 1 - len(cols))
    res.table = pd.concat(rows, ignore_index=True)
    return res
