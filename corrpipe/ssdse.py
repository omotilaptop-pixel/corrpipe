"""SSDSE-D(社会生活基本調査)の読込。

1行目=コード、2行目=日本語名、3行目以降がデータ。変数名は重複するため、
列の識別は必ずコードで行う。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

SEX_COL, AREA_COL, PREF_COL = "sex", "area_code", "pref"
SEXES = ("0_総数", "1_男", "2_女")
NATIONAL = "全国"


@dataclass
class Ssdse:
    data: pd.DataFrame        # sex, area_code, pref + 数値列(コード名)
    labels: dict[str, str]    # コード -> 日本語名


def _to_minutes(v):
    if isinstance(v, dt.datetime):
        return v.hour * 60 + v.minute + v.second / 60
    if isinstance(v, dt.time):
        return v.hour * 60 + v.minute + v.second / 60
    return v


def load_ssdse_d(path, exclude_national: bool = True) -> Ssdse:
    raw = pd.read_excel(path, header=None)
    codes = [str(c) for c in raw.iloc[0]]
    names = [str(n) for n in raw.iloc[1]]
    if len(set(codes)) != len(codes):
        raise ValueError("列コードが重複しています")
    codes[:3] = [SEX_COL, AREA_COL, PREF_COL]
    df = raw.iloc[2:].copy()
    df.columns = codes
    df = df.reset_index(drop=True)
    for c in codes[3:]:
        df[c] = pd.to_numeric(df[c].map(_to_minutes), errors="coerce")
    if exclude_national:
        df = df[(df[PREF_COL] != NATIONAL) & (df[AREA_COL] != "R00000")]
    df = df.reset_index(drop=True)
    return Ssdse(df, dict(zip(codes[3:], names[3:])))


def by_sex(s: Ssdse, sex: str) -> pd.DataFrame:
    return s.data[s.data[SEX_COL] == sex].reset_index(drop=True)
