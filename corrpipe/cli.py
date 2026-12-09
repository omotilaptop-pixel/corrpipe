"""コマンドライン: python -m corrpipe run config.yaml"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

from .config import load_config
from .merge import build_merged
from .output import scatter_plots, setup_font, write_excel, write_report
from .pipeline import run_correlations
from .viewer import write_viewer
from .ssdse import load_ssdse_d
from . import confirm_output
from .confirm import Ctx, run_confirm


def _open_in_browser(path: Path) -> None:
    """.html の関連付けがエディタ等でも困らないよう、Chrome/Edge を直接指定して開く。"""
    import os
    import subprocess
    import webbrowser
    pf, pf86, la = (os.environ.get(k, "") for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"))
    for exe in (rf"{pf}\Google\Chrome\Application\chrome.exe", rf"{pf86}\Google\Chrome\Application\chrome.exe",
                rf"{la}\Google\Chrome\Application\chrome.exe", rf"{pf86}\Microsoft\Edge\Application\msedge.exe",
                rf"{pf}\Microsoft\Edge\Application\msedge.exe"):
        if exe and os.path.exists(exe):
            subprocess.Popen([exe, path.as_uri()])
            return
    webbrowser.open(path.as_uri())


def run(config_path, open_viewer: bool = False) -> int:
    cfg = load_config(config_path)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logfile = out / "run.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.FileHandler(logfile, "w", "utf-8"), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("corrpipe")
    t0 = time.time()
    shutil.copy(config_path, out / "config_used.yaml")   # 分析の選択を実行結果と一緒に残す
    log.info("設定: %s / seed=%s", config_path, cfg.seed)
    s = load_ssdse_d(cfg.ssdse_path)
    log.info("SSDSE-D 読込: %d行, %d変数", len(s.data), len(s.labels))
    res = run_correlations(s, cfg)
    for w in res.warnings:
        log.warning(w)
    for e in res.exclusions:
        log.info("除外 %s %s: %s", e["sex"], e["code"], e["reason"])
    write_excel(out / "results.xlsx", s, cfg, res)
    font = setup_font()
    scatter_plots(s, cfg, out)
    write_report(out / "report.md", cfg, res, font is not None)
    viewer = write_viewer(out / "viewer.html", s, cfg, res)
    if "confirm" in cfg.raw:
        cres = run_confirm(s, cfg, config_path, out)
        confirm_output.write_excel(out / "confirm.xlsx", cres)
        cctx = Ctx(s, cfg, build_merged(cfg.raw["merge"]))
        confirm_output.forest_plot(cctx, cres, out / "confirm_forest.png")
        confirm_output.spec_plot(cctx, cres, out / "confirm_spec.png")
        confirm_output.write_report(out / "confirm_report.md", cctx, cres)
        for sx, v in cres.verdict.items():
            log.info("判定 %s: %s", sx, v["判定"])
    log.info("完了 %.1f秒 -> %s", time.time() - t0, out)
    if open_viewer:
        _open_in_browser(viewer.resolve())
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="corrpipe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="設定ファイルに従って分析を実行")
    r.add_argument("config")
    g = sub.add_parser("gui", help="分析を実行し、県別ビューアをブラウザで開く")
    g.add_argument("config", nargs="?", default="config.yaml")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a.config)
    if a.cmd == "gui":
        return run(a.config, open_viewer=True)
    return 2
