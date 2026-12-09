"""YAML設定の読込と検証。分析の選択はすべてここに宣言し、実行ログに残す。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .ssdse import SEXES


@dataclass
class Config:
    ssdse_path: str
    output_dir: str = "out"
    criteria: list[str] = field(default_factory=lambda: ["MB021"])
    highlight: list[str] = field(default_factory=lambda: ["MC00", "MG16"])  # 散布図で見る目的変数
    sexes: list[str] = field(default_factory=lambda: list(SEXES))
    bootstrap: int = 5000
    permutation: int = 5000
    seed: int = 20261203
    min_valid: int = 40
    alpha: float = 0.05
    raw: dict = field(default_factory=dict)


def _abs(base: Path, v) -> str:
    p = Path(v)
    return str(p if p.is_absolute() else base / p)


def load_config(path) -> Config:
    path = Path(path)
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = path.resolve().parent
    try:
        ssdse_path = d["ssdse"]["path"]
    except (KeyError, TypeError):
        raise ValueError("config に ssdse.path が必要です")
    r = d.get("resample", {})
    ex = d.get("exclusion", {})
    cfg = Config(
        ssdse_path=_abs(base, ssdse_path),
        output_dir=_abs(base, d.get("output_dir", "out")),
        criteria=list(d.get("criteria", ["MB021"])),
        highlight=list(d.get("highlight", ["MC00", "MG16"])),
        sexes=list(d.get("sexes", SEXES)),
        bootstrap=int(r.get("bootstrap", 5000)),
        permutation=int(r.get("permutation", 5000)),
        seed=int(r.get("seed", 20261203)),
        min_valid=int(ex.get("min_valid", 40)),
        alpha=float(d.get("alpha", 0.05)),
        raw=d,
    )
    bad = [s for s in cfg.sexes if s not in SEXES]
    if bad:
        raise ValueError(f"未知の性別区分: {bad}")
    if cfg.bootstrap < 0 or cfg.permutation < 0:
        raise ValueError("resample は 0 以上にしてください")
    return cfg
