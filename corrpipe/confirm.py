"""確認分析(検定と裏付け)。config.yaml の confirm: / merge: ブロックで駆動する。

1 主仮説の事前固定と記録  2 基本検定  3 交絡調整  4 空間・地域への対処
5 分割再現と仕様曲線      6 同等性検定と検出力  7 生態学的相関の分解
結果は confirm.xlsx / confirm_report.md / 図 / prereg_record.json に出す。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .corr import pearson_vec
from .inference import (breusch_pagan, min_detectable_r, moran_perm, ols, partial_r, required_n, tost_r, vif)
from .keys import PREFS, REGIONS, adjacency_matrix, normalize_pref, region_of
from .merge import Merged, build_merged
from .multitest import bh, holm
from .ssdse import Ssdse, by_sex

log = logging.getLogger("corrpipe")

SET_NONE = "none"
TOKYO, OSAKA, AICHI = "東京都", "大阪府", "愛知県"


@dataclass
class ConfirmResult:
    tables: dict[str, pd.DataFrame]
    verdict: dict
    notes: list[str] = field(default_factory=list)
    prereg: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 準備
class Ctx:
    def __init__(self, s: Ssdse, cfg: Config, merged: Merged):
        c = cfg.raw["confirm"]
        self.s, self.cfg, self.merged = s, cfg, merged
        self.px, self.py = c["primary"]["x"], c["primary"]["y"]
        self.direction = c["primary"].get("direction", "negative")
        assert self.direction in ("negative", "positive")
        self.sets: dict[str, list[str]] = {k: list(v) for k, v in c["covariate_sets"].items()}
        self.main_set = c["main_set"]
        self.weights_col = c.get("weights")
        self.margin = float(c.get("equivalence_margin", 0.3))
        self.explore = list(c.get("explore_regions", ["北海道", "東北", "関東", "中部"]))
        self.B_cluster = int(c.get("cluster_bootstrap", 2000))
        self.alpha = cfg.alpha
        self.regions = np.array([region_of(p) for p in PREFS])
        self.W = adjacency_matrix()
        self.sexes = cfg.sexes
        self._frames: dict[str, pd.DataFrame] = {}
        for k, cols in self.sets.items():
            bad = [v for v in cols if v not in merged.data.columns and v not in s.labels]
            if bad:
                raise ValueError(f"covariate_sets.{k} に未定義の変数: {bad}")

    def rng(self, *tag):
        return np.random.default_rng([self.cfg.seed, *tag])

    def frame(self, sex) -> pd.DataFrame:
        if sex not in self._frames:
            d = by_sex(self.s, sex)
            d.index = d["pref"].map(normalize_pref)
            if d.index.isna().any() or set(d.index) != set(PREFS):
                raise ValueError(f"SSDSE-D の都道府県が47そろっていません({sex})")
            self._frames[sex] = d.loc[PREFS].join(self.merged.data)
        return self._frames[sex]

    def Z(self, d, set_name):
        cols = [] if set_name == SET_NONE else self.sets[set_name]
        return d[cols].to_numpy(float) if cols else np.empty((len(d), 0))

    def sign(self):
        return -1 if self.direction == "negative" else 1


def _z(v):
    v = np.asarray(v, float)
    return (v - v.mean(0)) / v.std(0, ddof=1)


def _res(v, Zc):
    return v - Zc @ np.linalg.lstsq(Zc, v, rcond=None)[0]


def _fast_r(x, y, Z=None):
    """欠損なし前提の軽量な(偏)相関。ブートストラップ・並べ替え用。"""
    if Z is not None and Z.shape[1]:
        Zc = np.column_stack([np.ones(len(x)), Z])
        x, y = _res(x, Zc), _res(y, Zc)
    return float(np.corrcoef(x, y)[0, 1])


def _tail_p(r_star, r0, direction):
    """片側(仮説方向)p。(1+#{r* が r0 以下/以上})/(B+1)。"""
    if direction == "negative":
        return (1 + np.sum(r_star <= r0 + 1e-12)) / (len(r_star) + 1)
    return (1 + np.sum(r_star >= r0 - 1e-12)) / (len(r_star) + 1)


# ---------------------------------------------------------------- 事前登録記録
def make_prereg(cfg: Config, cfg_path, ctx: Ctx) -> dict:
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    rec = dict(
        作成時刻=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        設定ファイルSHA256=sha(cfg_path),
        入力データSHA256={Path(cfg.ssdse_path).name: sha(cfg.ssdse_path),
                      **{Path(s["path"]).name: sha(s["path"]) for s in cfg.raw["merge"]["sources"]}},
        主仮説=dict(x=ctx.px, y=ctx.py, 方向=ctx.direction,
                 文=f"{ctx.px}(PC学習率)が高い県ほど {ctx.py}(スポーツ行動者率)が{'低い' if ctx.direction == 'negative' else '高い'}"),
        確認の検定族=f"性別{len(ctx.sexes)}区分を1つの族とし片側並べ替え検定をHolm補正",
        有意水準=ctx.alpha, 乱数seed=cfg.seed,
        共変量セット=ctx.sets, 主モデル=ctx.main_set, 同等性マージン=ctx.margin,
        探索側地方=ctx.explore,
        支持の判定基準="Holm補正後の片側並べ替えp<α かつ 主モデルの偏相関が同方向でFisher 95%CIが0を含まない",
        重要な限界="予備分析で同じデータを既に見た後に設計しており、厳密な事前登録ではない。"
               "確認の根拠は(1)判定基準の固定(2)探索側/確認側の分割(3)別の頑健性検査、による。",
    )
    return rec


# ---------------------------------------------------------------- 1,2 主仮説と基本検定
def primary_tests(ctx: Ctx) -> pd.DataFrame:
    cfg, rows = ctx.cfg, []
    for si, sex in enumerate(ctx.sexes):
        d = ctx.frame(sex)
        m = d[[ctx.px, ctx.py]].notna().all(1).to_numpy()
        x, y = d[ctx.px].to_numpy(float)[m], d[ctx.py].to_numpy(float)[m]
        names = np.array(PREFS)[m]
        n = len(x)
        r = float(np.corrcoef(x, y)[0, 1])
        t = r * np.sqrt((n - 2) / (1 - r**2))
        z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
        q = stats.norm.ppf(1 - ctx.alpha / 2)
        p_two = float(2 * stats.t.sf(abs(t), n - 2))
        p_one_t = float(stats.t.cdf(t, n - 2) if ctx.direction == "negative" else stats.t.sf(t, n - 2))
        rho, p_rho = stats.spearmanr(x, y)
        tau, p_tau = stats.kendalltau(x, y)
        rng_b, rng_p = ctx.rng(1, si), ctx.rng(2, si)
        boots = np.empty(cfg.bootstrap)
        for b in range(cfg.bootstrap):
            ix = rng_b.integers(0, n, n)
            boots[b] = np.corrcoef(x[ix], y[ix])[0, 1] if x[ix].std() > 0 and y[ix].std() > 0 else np.nan
        perms = np.array([np.corrcoef(rng_p.permutation(x), y)[0, 1] for _ in range(cfg.permutation)])
        p_perm_two = (1 + np.sum(np.abs(perms) >= abs(r) - 1e-12)) / (len(perms) + 1)
        p_perm_one = _tail_p(perms, r, ctx.direction)
        loo = np.array([np.corrcoef(np.delete(x, i), np.delete(y, i))[0, 1] for i in range(n)])
        keep = ~np.isin(names, [TOKYO])
        keep3 = ~np.isin(names, [TOKYO, OSAKA, AICHI])
        o = ols(y, x)
        top = np.argsort(o["cooks"])[::-1][:3]
        rows.append(dict(
            性別=sex[2:], n=n, pearson_r=r, ci_lo=float(np.tanh(z - q * se)), ci_hi=float(np.tanh(z + q * se)),
            p_two_t=p_two, p_one_t=p_one_t, spearman_rho=float(rho), p_spearman=float(p_rho),
            kendall_tau=float(tau), p_kendall=float(p_tau),
            boot_lo=float(np.nanpercentile(boots, 2.5)), boot_hi=float(np.nanpercentile(boots, 97.5)),
            boot_share_hyp_dir=float(np.nanmean(boots < 0) if ctx.direction == "negative" else np.nanmean(boots > 0)),
            p_perm_two=p_perm_two, p_perm_one=p_perm_one,
            shapiro_p_x=float(stats.shapiro(x).pvalue), shapiro_p_y=float(stats.shapiro(y).pvalue),
            cook_max=float(o["cooks"].max()), cook_max_pref=names[top[0]],
            cook_top3=" / ".join(f"{names[i]}({o['cooks'][i]:.2f})" for i in top),
            cook_n_over_4n=int((o["cooks"] > 4 / n).sum()),
            loo_min=float(loo.min()), loo_min_pref=names[loo.argmin()],
            loo_max=float(loo.max()), loo_max_pref=names[loo.argmax()],
            r_excl_tokyo=float(np.corrcoef(x[keep], y[keep])[0, 1]),
            r_excl_tokyo_osaka_aichi=float(np.corrcoef(x[keep3], y[keep3])[0, 1]),
        ))
    df = pd.DataFrame(rows)
    df["p_perm_one_holm"] = holm(df["p_perm_one"].to_numpy())
    df["p_perm_two_holm"] = holm(df["p_perm_two"].to_numpy())
    return df


# ---------------------------------------------------------------- 3 交絡調整
def adjusted_models(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for si, sex in enumerate(ctx.sexes):
        d = ctx.frame(sex)
        for set_name in [SET_NONE, *ctx.sets]:
            cov = [] if set_name == SET_NONE else ctx.sets[set_name]
            cols = [ctx.px, ctx.py, *cov] + ([ctx.weights_col] if ctx.weights_col else [])
            sub = d[cols].dropna()
            n = len(sub)
            X = sub[[ctx.px, *cov]].to_numpy(float)
            y = sub[ctx.py].to_numpy(float)
            pr = partial_r(sub[ctx.px].to_numpy(float), y, sub[cov].to_numpy(float) if cov else None)
            Xz, yz = _z(X), _z(y)
            o = ols(yz, Xz)
            sign = ctx.sign()
            df_ = o["df"]
            tb = o["b"][1] / o["se_hc3"][1]
            p_one_hc3 = float(stats.t.cdf(tb, df_) if sign < 0 else stats.t.sf(tb, df_))
            row = dict(性別=sex[2:], モデル=set_name, n=n, 共変量=",".join(cov) or "(なし)",
                       偏相関r=pr["r"], r_lo=pr["lo"], r_hi=pr["hi"], p_two_t=pr["p"],
                       標準化β=float(o["b"][1]), SE_古典=float(o["se"][1]), SE_HC3=float(o["se_hc3"][1]),
                       p_HC3_two=float(o["p_hc3"][1]), p_HC3_one=p_one_hc3, R2=float(o["r2"]))
            if ctx.weights_col:
                ow = ols(yz, Xz, w=sub[ctx.weights_col].to_numpy(float))
                row.update(β_WLS=float(ow["b"][1]), p_WLS_HC3=float(ow["p_hc3"][1]))
            if cov:
                v = vif(Xz)
                bp = breusch_pagan(o["resid"], Xz)
                row.update(VIF_max=float(v.max()), VIF_内訳=" ".join(f"{c}:{x:.1f}" for c, x in zip([ctx.px, *cov], v)),
                           BP_p=bp[1])
            else:
                bp = breusch_pagan(o["resid"], Xz)
                row.update(VIF_max=1.0, VIF_内訳="", BP_p=bp[1])
            row.update(残差Shapiro_p=float(stats.shapiro(o["resid"]).pvalue),
                       cook_max=float(o["cooks"].max()),
                       cook_max_pref=str(sub.index[int(o["cooks"].argmax())]))
            # 偏相関の1県抜き(最小・最大)
            idx = np.arange(n)
            loo = [partial_r(np.delete(sub[ctx.px].to_numpy(float), i), np.delete(y, i),
                             np.delete(sub[cov].to_numpy(float), i, 0) if cov else None)["r"] for i in idx]
            row.update(偏相関LOO_min=float(np.min(loo)), 偏相関LOO_max=float(np.max(loo)))
            rows.append(row)
    return pd.DataFrame(rows)


def perm_partial(ctx: Ctx) -> pd.DataFrame:
    """偏相関の並べ替え検定(残差を並べ替え)。全体と、地方内だけで並べ替える層化版。"""
    rows = []
    for si, sex in enumerate(ctx.sexes):
        d = ctx.frame(sex)
        for set_name in [SET_NONE, ctx.main_set]:
            cov = [] if set_name == SET_NONE else ctx.sets[set_name]
            m = d[[ctx.px, ctx.py, *cov]].notna().all(1).to_numpy()
            sub = d[m]
            Zc = np.column_stack([np.ones(len(sub)), sub[cov].to_numpy(float)]) if cov else np.ones((len(sub), 1))
            rx, ry = _res(sub[ctx.px].to_numpy(float), Zc), _res(sub[ctx.py].to_numpy(float), Zc)
            r0 = float(np.corrcoef(rx, ry)[0, 1])
            reg = ctx.regions[m]
            for kind, seedtag in (("全体", 3), ("地方内のみ", 4)):
                rng = ctx.rng(seedtag, si, 0 if set_name == SET_NONE else 1)
                rs = np.empty(ctx.cfg.permutation)
                for b in range(ctx.cfg.permutation):
                    if kind == "全体":
                        pv = rng.permutation(ry)
                    else:
                        pv = ry.copy()
                        for g in np.unique(reg):
                            ii = np.where(reg == g)[0]
                            pv[ii] = ry[rng.permutation(ii)]
                    rs[b] = np.corrcoef(rx, pv)[0, 1]
                rows.append(dict(性別=sex[2:], モデル=set_name, 並べ替え=kind, 偏相関r=r0,
                                 p_two=(1 + np.sum(np.abs(rs) >= abs(r0) - 1e-12)) / (len(rs) + 1),
                                 p_one=_tail_p(rs, r0, ctx.direction)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4 空間・地域
def spatial(ctx: Ctx) -> dict[str, pd.DataFrame]:
    out = {}
    rows = []
    for si, sex in enumerate(ctx.sexes):
        d = ctx.frame(sex)
        cov = ctx.sets[ctx.main_set]
        sub = d[[ctx.px, ctx.py, *cov]].dropna()
        ok = sub.index.map(PREFS.index).to_numpy()
        Wsub = ctx.W[np.ix_(ok, ok)]
        o_bi = ols(_z(sub[ctx.py]), _z(sub[[ctx.px]]))
        o_main = ols(_z(sub[ctx.py]), _z(sub[[ctx.px, *cov]]))
        for label, v in (("X(" + ctx.px + ")", sub[ctx.px]), ("Y(" + ctx.py + ")", sub[ctx.py]),
                         ("残差(Y~X)", o_bi["resid"]), (f"残差(Y~X+共変量:{ctx.main_set})", o_main["resid"])):
            i0, e0, p = moran_perm(np.asarray(v, float), Wsub, 9999, ctx.rng(5, si, len(rows)))
            rows.append(dict(性別=sex[2:], 対象=label, MoranI=i0, 期待値=e0, p_perm_two=p))
    out["Moran"] = pd.DataFrame(rows)

    rows = []
    for si, sex in enumerate(ctx.sexes):
        d = ctx.frame(sex)
        cov = ctx.sets[ctx.main_set]
        sub = d[[ctx.px, ctx.py, *cov]].dropna()
        x, y = sub[ctx.px].to_numpy(float), sub[ctx.py].to_numpy(float)
        Z = sub[cov].to_numpy(float)
        reg = ctx.regions[sub.index.map(PREFS.index).to_numpy()]
        names = list(dict.fromkeys(REGIONS))
        # 地方クラスタ・ブートストラップ(地方ごと復元抽出)
        rng = ctx.rng(6, si)
        res = {"bi": [], "main": []}
        members = {g: np.where(reg == g)[0] for g in names}
        for _ in range(ctx.B_cluster):
            pick = rng.integers(0, len(names), len(names))
            ix = np.concatenate([members[names[j]] for j in pick])
            try:
                res["bi"].append(_fast_r(x[ix], y[ix]))
                res["main"].append(_fast_r(x[ix], y[ix], Z[ix]))
            except Exception:
                pass
        for key, lab in (("bi", "未調整"), ("main", f"調整({ctx.main_set})")):
            a = np.array(res[key], float)
            a = a[np.isfinite(a)]
            rows.append(dict(性別=sex[2:], 推定=lab, 手法="地方クラスタ・ブートストラップ", 件数=len(a),
                             lo=float(np.percentile(a, 2.5)), hi=float(np.percentile(a, 97.5)),
                             仮説方向の割合=float(np.mean(a < 0) if ctx.direction == "negative" else np.mean(a > 0))))
        # 地方固定効果 + 共変量
        D = pd.get_dummies(pd.Series(reg), drop_first=True).to_numpy(float)
        pr = partial_r(x, y, np.column_stack([Z, D]))
        rows.append(dict(性別=sex[2:], 推定=f"偏相関r(共変量+地方ダミー)", 手法="地方固定効果", 件数=pr["n"],
                         lo=pr["lo"], hi=pr["hi"], 仮説方向の割合=np.nan, 値=pr["r"], p_two=pr["p"]))
    out["地方クラスタ"] = pd.DataFrame(rows)

    rows = []
    for sex in ctx.sexes:
        d = ctx.frame(sex)
        cov = ctx.sets[ctx.main_set]
        sub = d[[ctx.px, ctx.py, *cov]].dropna()
        reg = ctx.regions[sub.index.map(PREFS.index).to_numpy()]
        for g in dict.fromkeys(REGIONS):
            k = reg != g
            s2 = sub[k]
            pr = partial_r(s2[ctx.px].to_numpy(float), s2[ctx.py].to_numpy(float), s2[cov].to_numpy(float))
            rows.append(dict(性別=sex[2:], 除く地方=g, n=int(k.sum()),
                             r_未調整=float(np.corrcoef(s2[ctx.px], s2[ctx.py])[0, 1]), 偏相関r=pr["r"],
                             r_lo=pr["lo"], r_hi=pr["hi"]))
    out["地方抜き"] = pd.DataFrame(rows)
    return out


# ---------------------------------------------------------------- 5 分割再現・仕様曲線
def split_replication(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for sex in ctx.sexes:
        d = ctx.frame(sex)
        ex = d.index.map(lambda p: region_of(p) in ctx.explore).to_numpy()
        est = {}
        for side, mask in (("探索側", ex), ("確認側", ~ex)):
            for set_name in (SET_NONE, "demog" if "demog" in ctx.sets else ctx.main_set, ctx.main_set):
                cov = [] if set_name == SET_NONE else ctx.sets[set_name]
                sub = d[mask][[ctx.px, ctx.py, *cov]].dropna()
                pr = partial_r(sub[ctx.px].to_numpy(float), sub[ctx.py].to_numpy(float),
                               sub[cov].to_numpy(float) if cov else None)
                est[(side, set_name)] = pr
                rows.append(dict(性別=sex[2:], 側=side, モデル=set_name, n=pr["n"], df=pr["df"], r=pr["r"],
                                 lo=pr["lo"], hi=pr["hi"], p_two=pr["p"]))
        for set_name in {k[1] for k in est}:
            a, b = est[("探索側", set_name)], est[("確認側", set_name)]
            rows.append(dict(性別=sex[2:], 側="一致判定", モデル=set_name,
                             r=np.nan, 符号一致=bool(np.sign(a["r"]) == np.sign(b["r"])),
                             探索推定値が確認側CI内=bool(b["lo"] <= a["r"] <= b["hi"])))
    return pd.DataFrame(rows)


def spec_curve(ctx: Ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    spec_x = ctx.cfg.raw["confirm"].get("spec_x") or (
        [c for c in ctx.s.labels if c.startswith("MB") and len(c) <= 4] + [ctx.px])
    spec_y = [c for c in ctx.s.labels if c.startswith("MC")]
    rows = []
    for sex in ctx.sexes:
        d = ctx.frame(sex)
        for x in spec_x:
            for y in spec_y:
                if d[x].notna().sum() < ctx.cfg.min_valid or d[y].notna().sum() < ctx.cfg.min_valid:
                    continue
                for set_name in [SET_NONE, *ctx.sets]:
                    cov = [] if set_name == SET_NONE else ctx.sets[set_name]
                    pr = partial_r(d[x].to_numpy(float), d[y].to_numpy(float),
                                   d[cov].to_numpy(float) if cov else None)
                    rows.append(dict(性別=sex[2:], x=x, y=y, y名=ctx.s.labels[y], モデル=set_name,
                                     n=pr["n"], r=pr["r"], lo=pr["lo"], hi=pr["hi"], p_two=pr["p"]))
    df = pd.DataFrame(rows)
    df["q_BH"] = df.groupby(["性別", "x", "モデル"])["p_two"].transform(lambda p: bh(p.to_numpy()))
    g = df.groupby(["x", "モデル"])
    summ = g.agg(件数=("r", "size"), 負の割合=("r", lambda v: float((v < 0).mean())), 中央値r=("r", "median"),
                 BH負=("r", lambda v: 0)).reset_index()
    neg = df[(df.r < 0) & (df.q_BH < ctx.alpha)].groupby(["x", "モデル"]).size()
    pos = df[(df.r > 0) & (df.q_BH < ctx.alpha)].groupby(["x", "モデル"]).size()
    summ["BH補正後に負"] = [int(neg.get((a, b), 0)) for a, b in zip(summ.x, summ.モデル)]
    summ["BH補正後に正"] = [int(pos.get((a, b), 0)) for a, b in zip(summ.x, summ.モデル)]
    summ = summ.drop(columns="BH負")
    return df, summ


# ---------------------------------------------------------------- 6 同等性・検出力
def equivalence(ctx: Ctx, adj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in adj[adj.モデル.isin([SET_NONE, ctx.main_set])].itertuples():
        k = 0 if r.モデル == SET_NONE else len(ctx.sets[r.モデル])
        t = tost_r(r.偏相関r, r.n, k, ctx.margin, ctx.alpha)
        rows.append(dict(性別=r.性別, モデル=r.モデル, n=r.n, 共変量数=k, r=r.偏相関r,
                         マージン=ctx.margin, **t,
                         最小検出r_検出力80=min_detectable_r(r.n, k, ctx.alpha),
                         マージンrの検出に必要なn=required_n(ctx.margin, k, ctx.alpha)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 7 生態学的相関の分解
def decomposition(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for sex in ctx.sexes:
        d = ctx.frame(sex)
        sub = d[[ctx.px, ctx.py]].dropna()
        reg = ctx.regions[sub.index.map(PREFS.index).to_numpy()]
        x, y = sub[ctx.px].to_numpy(float), sub[ctx.py].to_numpy(float)
        gs = list(dict.fromkeys(REGIONS))
        mx = np.array([x[reg == g].mean() for g in gs])
        my = np.array([y[reg == g].mean() for g in gs])
        w = np.array([(reg == g).sum() for g in gs], float)
        wm = lambda v: np.average(v, weights=w)
        rb = np.sum(w * (mx - wm(mx)) * (my - wm(my))) / np.sqrt(
            np.sum(w * (mx - wm(mx)) ** 2) * np.sum(w * (my - wm(my)) ** 2))
        xw = x - np.array([mx[gs.index(g)] for g in reg])
        yw = y - np.array([my[gs.index(g)] for g in reg])
        eta = lambda v, m: float(np.sum(w * (m - wm(m)) ** 2) / np.sum((v - v.mean()) ** 2))
        rows.append(dict(性別=sex[2:], n=len(x), 全体r=float(np.corrcoef(x, y)[0, 1]),
                         地方間r_加重=float(rb), 地方内r=float(np.corrcoef(xw, yw)[0, 1]),
                         Xの地方間分散比=eta(x, mx), Yの地方間分散比=eta(y, my)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 判定
def decide(ctx: Ctx, prim: pd.DataFrame, adj: pd.DataFrame) -> dict:
    a = ctx.alpha
    out = {}
    for r in prim.itertuples():
        m = adj[(adj.性別 == r.性別) & (adj.モデル == ctx.main_set)].iloc[0]
        want = ctx.sign()
        same_dir_bi = np.sign(r.pearson_r) == want
        same_dir_adj = np.sign(m.偏相関r) == want
        ci_excl0 = (m.r_hi < 0) if want < 0 else (m.r_lo > 0)
        if same_dir_bi and r.p_perm_one_holm < a and same_dir_adj and ci_excl0:
            v = "支持された"
        elif (not same_dir_bi) and r.p_perm_two_holm < a:
            v = "仮説と逆向き(補正後も有意)"
        else:
            v = "支持されなかった(判定保留・差が見えない)"
        out[r.性別] = dict(判定=v, 未調整r=r.pearson_r, 調整後偏相関r=m.偏相関r, 調整後CI=(m.r_lo, m.r_hi),
                          補正後片側p=r.p_perm_one_holm)
    return out


# ---------------------------------------------------------------- 実行
def run_confirm(s: Ssdse, cfg: Config, cfg_path, out_dir) -> ConfirmResult:
    out_dir = Path(out_dir)
    merged = build_merged(cfg.raw["merge"])
    for line in merged.log:
        log.info("結合: %s", line)
    ctx = Ctx(s, cfg, merged)
    prereg = make_prereg(cfg, cfg_path, ctx)
    (out_dir / "prereg_record.json").write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("事前登録記録を保存(結果を計算する前): prereg_record.json")

    tables: dict[str, pd.DataFrame] = {}
    log.info("確認分析: 主仮説・基本検定")
    prim = primary_tests(ctx)
    tables["1_主仮説と基本検定"] = prim
    log.info("確認分析: 交絡調整")
    adj = adjusted_models(ctx)
    tables["2_交絡調整"] = adj
    tables["2b_偏相関の並べ替え"] = perm_partial(ctx)
    log.info("確認分析: 空間・地域")
    for k, v in spatial(ctx).items():
        tables[f"3_{k}"] = v
    log.info("確認分析: 分割再現・仕様曲線")
    tables["4_分割再現"] = split_replication(ctx)
    spec, spec_sum = spec_curve(ctx)
    tables["5_仕様曲線"] = spec
    tables["5b_仕様曲線の要約"] = spec_sum
    tables["6_同等性と検出力"] = equivalence(ctx, adj)
    tables["7_地方間と地方内"] = decomposition(ctx)
    cov = merged.data[sorted({c for v in ctx.sets.values() for c in v if c in merged.data.columns})].copy()
    tables["共変量の記述"] = pd.concat([cov.describe().T, pd.Series(
        {c: merged.labels[c] for c in cov.columns}, name="定義")], axis=1)
    tables["共変量の記述"].index.name = "変数"
    tables["結合ログ"] = pd.DataFrame({"記録": merged.log})
    verdict = decide(ctx, prim, adj)
    return ConfirmResult(tables, verdict, [], prereg)
