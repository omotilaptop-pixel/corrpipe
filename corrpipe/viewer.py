"""県ごとに見られるGUI(ブラウザで開く単独HTML)を生成する。外部通信なし・オフラインで動く。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .keys import REGIONS, region_of
from .pipeline import Result
from .ssdse import Ssdse, by_sex


CATS = {"MA": "人口", "MB": "学習・自己啓発", "MC": "スポーツ", "MD": "趣味・娯楽",
        "ME": "ボランティア", "MF": "旅行・行楽", "MG": "生活時間(分/日)", "MH": "起床・就寝などの時刻(0時からの分)"}


def _clean(a):
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 4) for v in a]


def build_data(s: Ssdse, cfg: Config, res: Result) -> dict:
    first = by_sex(s, cfg.sexes[0])
    prefs = first["pref"].tolist()
    used = set(res.table["code"]) | set(cfg.criteria)
    codes = [c for c in s.labels if c in used]
    vals = {}
    for sex in cfg.sexes:
        d = by_sex(s, sex)
        assert d["pref"].tolist() == prefs, "性別区分で都道府県の並びが一致しません"
        vals[sex] = {c: _clean(d[c].values.astype(float)) for c in codes}
    corr = {}
    for crit in cfg.criteria:
        corr[crit] = {}
        for sex in cfg.sexes:
            t = res.table[(res.table.criterion == crit) & (res.table.sex == sex)]
            corr[crit][sex] = {
                r.code: dict(r=round(r.pearson_r, 4), sig=bool(r.sig_bh), raw=bool(r.sig_raw_only),
                             pw=bool(r.part_whole_suspect))
                for r in t.itertuples()
            }
    return dict(
        prefs=prefs,
        regions=[region_of(p) for p in prefs],
        region_names=list(REGIONS),
        sexes=[dict(key=k, label=k[2:]) for k in cfg.sexes],
        vars=[dict(code=c, label=s.labels[c], cat=c[:2], fine=len(c) > 4) for c in codes],
        cats=CATS,
        vals=vals, corr=corr,
        defaults=dict(x=cfg.criteria[0], y=(cfg.highlight[0] if cfg.highlight else codes[0])),
    )


def write_viewer(path, s: Ssdse, cfg: Config, res: Result) -> Path:
    data = build_data(s, cfg, res)
    tpl = Path(__file__).with_name("viewer_template.html").read_text(encoding="utf-8")
    html = tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    p = Path(path)
    p.write_text(html, encoding="utf-8")
    return p



