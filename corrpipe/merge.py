"""SSDSE-B/E などの都道府県データを YAML 宣言で結合し、共変量(交絡候補)を作る。

- 都道府県キーは keys.normalize_pref で正規化(東京→東京都、R13000→東京都 など)。
- 結合後は必ず47都道府県そろっていることを検証する(欠け・重複・未解決キーは警告、致命的なら例外)。
- 全国などの集計行は除外し、除外したことをログに残す。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .keys import PREFS, normalize_pref


@dataclass
class Merged:
    data: pd.DataFrame                      # index=PREFS(47), 列=コードまたは派生変数名
    labels: dict[str, str]                  # 列 -> 日本語名
    years: dict[str, str] = field(default_factory=dict)   # 列 -> 調査年
    log: list[str] = field(default_factory=list)          # 除外・選択・警告の記録


def _validate_47(keys: pd.Series, name: str, log: list[str]) -> pd.Series:
    """正規化したキーを返す。集計行(全国等)は除外してログに残す。"""
    norm = keys.map(normalize_pref)
    dropped = keys[norm.isna()].tolist()
    if dropped:
        log.append(f"[{name}] 都道府県として解決できない行を除外: {dropped}")
    return norm


def _finish(df: pd.DataFrame, norm: pd.Series, name: str, log: list[str]) -> pd.DataFrame:
    df = df.assign(_pref=norm).dropna(subset=["_pref"])
    dup = df["_pref"][df["_pref"].duplicated()].unique().tolist()
    if dup:
        raise ValueError(f"[{name}] 都道府県が重複しています: {dup}")
    df = df.set_index("_pref")
    missing = [p for p in PREFS if p not in df.index]
    if missing:
        raise ValueError(f"[{name}] 47都道府県がそろっていません。欠け: {missing}")
    df = df.loc[PREFS]
    log.append(f"[{name}] 47都道府県を確認(行数 {len(df)})")
    return df


def load_ssdse_e(path, columns, log: list[str]):
    """SSDSE-E: 1行目=コード / 2行目=調査年 / 3行目=日本語名 / 4行目以降=データ、キー=2列目(都道府県)。"""
    raw = pd.read_excel(path, header=None)
    codes = [str(c) for c in raw.iloc[0]]
    years = {c: str(y) for c, y in zip(codes, raw.iloc[1])}
    names = dict(zip(codes, [str(n) for n in raw.iloc[2]]))
    body = raw.iloc[3:].copy()
    body.columns = codes
    norm = _validate_47(body.iloc[:, 1], "E", log)
    use = _pick(columns, codes, "E")
    df = body[use].apply(pd.to_numeric, errors="coerce")
    df = _finish(df, norm, "E", log)
    return df, {c: names[c] for c in use}, {c: years[c] for c in use}


def load_ssdse_b(path, columns, year, log: list[str]):
    """SSDSE-B: 1行目=コード / 2行目=日本語名 / 3行目以降=データ(年度×都道府県)。year 行だけを使う。"""
    if year is None:
        raise ValueError("ssdse_b には year の指定が必要です(年度を選んだことを記録するため)")
    raw = pd.read_excel(path, header=None)
    codes = [str(c) for c in raw.iloc[0]]
    names = dict(zip(codes, [str(n) for n in raw.iloc[1]]))
    body = raw.iloc[2:].copy()
    body.columns = codes
    body = body[pd.to_numeric(body.iloc[:, 0], errors="coerce") == int(year)]
    norm = _validate_47(body.iloc[:, 2], "B", log)
    use = _pick(columns, codes, "B")
    df = body[use].apply(pd.to_numeric, errors="coerce")
    df = _finish(df, norm, "B", log)
    log.append(f"[B] 年度 {year} を選択")
    return df, {c: names[c] for c in use}, {c: str(year) for c in use}


def _pick(columns, codes, name):
    bad = [c for c in columns if c not in codes]
    if bad:
        raise ValueError(f"[{name}] 存在しない列コード: {bad}")
    return list(columns)


def build_merged(spec: dict) -> Merged:
    """spec は config.yaml の merge: ブロック。"""
    log: list[str] = []
    frames, labels, years = [], {}, {}
    for src in spec.get("sources", []):
        layout = src.get("layout")
        if layout == "ssdse_e":
            df, lb, yr = load_ssdse_e(src["path"], src["columns"], log)
        elif layout == "ssdse_b":
            df, lb, yr = load_ssdse_b(src["path"], src["columns"], src.get("year"), log)
        else:
            raise ValueError(f"未対応の layout: {layout}(対応: ssdse_e, ssdse_b)")
        clash = [c for c in df.columns if any(c in f.columns for f in frames)]
        if clash:
            raise ValueError(f"列名が他のソースと衝突: {clash}")
        frames.append(df)
        labels.update(lb)
        years.update(yr)
    if not frames:
        raise ValueError("merge.sources が空です")
    data = pd.concat(frames, axis=1)
    for name, expr in (spec.get("derived") or {}).items():
        data[name] = data.eval(expr, engine="python")
        labels[name] = f"{name} = {expr}"
        log.append(f"派生変数 {name} = {expr}")
    nan = data.isna().sum()
    for c in nan[nan > 0].index:
        log.append(f"警告: {c} に欠損 {int(nan[c])} 件")
    inf = np.isinf(data.select_dtypes("number")).sum()
    for c in inf[inf > 0].index:
        raise ValueError(f"{c} に無限大があります(0除算)")
    return Merged(data, labels, years, log)
