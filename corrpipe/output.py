"""Excel・図・Markdownレポートの出力。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

from .config import Config
from .pipeline import LIMITS, Result
from .ssdse import Ssdse, by_sex

CM = 1 / 2.54
FONT_CANDIDATES = ("Noto Sans CJK JP", "Yu Gothic", "Meiryo", "Noto Sans JP", "MS Gothic")  # Noto JP は可変フォントのため後回し


def setup_font() -> str | None:
    have = {f.name for f in fm.fontManager.ttflist}
    for name in FONT_CANDIDATES:
        if name in have:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def write_excel(path, s: Ssdse, cfg: Config, res: Result):
    labels = pd.DataFrame({"code": list(s.labels), "label": list(s.labels.values())})
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        labels.to_excel(xw, sheet_name="変数対応表", index=False)
        res.table.to_excel(xw, sheet_name="全相関表", index=False)
        pd.DataFrame(res.exclusions or [{"sex": "", "code": "", "reason": "(なし)"}]).to_excel(xw, sheet_name="除外ログ", index=False)
        pd.DataFrame({"warning": res.warnings or ["(なし)"]}).to_excel(xw, sheet_name="警告", index=False)
        s.data.to_excel(xw, sheet_name="元データ", index=False)


def scatter_plots(s: Ssdse, cfg: Config, outdir: Path) -> list[Path]:
    """基準変数×目的変数の散布図。幅7.6cm(A4・2段組の1列)、300dpi。"""
    font = setup_font()
    paths = []
    for crit in cfg.criteria:
        for y in cfg.highlight:
            if y not in s.labels:
                continue
            fig, axes = plt.subplots(1, len(cfg.sexes), figsize=(7.6 * CM * len(cfg.sexes) / 1.0, 6.0 * CM), squeeze=False)
            # 3区分を1枚に並べると幅が足りないので、列幅7.6cmを区分数で割って各パネルを小さく描く
            fig.set_size_inches(7.6 * CM, 3.2 * CM)
            for ax, sex in zip(axes[0], cfg.sexes):
                d = by_sex(s, sex)
                ax.scatter(d[crit], d[y], s=5, alpha=0.7)
                m = d[[crit, y]].dropna()
                if len(m) > 2:
                    k = np.polyfit(m[crit], m[y], 1)
                    xs = np.linspace(m[crit].min(), m[crit].max(), 2)
                    ax.plot(xs, np.polyval(k, xs), lw=0.8, color="#c0392b")
                    ax.set_title(f"{sex[2:]} r={np.corrcoef(m[crit], m[y])[0, 1]:.2f}", fontsize=6)
                ax.tick_params(labelsize=5)
            fig.supxlabel(f"{crit} {s.labels[crit]}", fontsize=5)
            fig.supylabel(f"{y}", fontsize=5)
            fig.tight_layout(pad=0.4)
            p = outdir / f"scatter_{crit}_{y}.png"
            fig.savefig(p, dpi=300)
            plt.close(fig)
            paths.append(p)
    return paths


def write_report(path, cfg: Config, res: Result, font_ok: bool):
    t = res.table
    L = ["# 相関分析レポート(自動生成)", "", "## 重要な注意", "", f"- {LIMITS}",
         "- 結果が仮説と逆でもそのまま掲載している。除外した変数・分析の選択は設定ファイル(コピーを出力)とログに記録した。",
         "- 補正は基準変数×性別ごとの検定族に Holm 法と BH-FDR 法を適用。p値は並べ替え検定(設定で0なら t 検定)を基準にした。",
         f"- 乱数seed={cfg.seed}、ブートストラップ{cfg.bootstrap}回、並べ替え{cfg.permutation}回。", ""]
    for crit in cfg.criteria:
        L += [f"## 基準変数 {crit}", ""]
        for sex in cfg.sexes:
            d = t[(t.criterion == crit) & (t.sex == sex)]
            L += [f"### {sex}(解析変数 {len(d)}件)", "",
                  f"- 補正後有意: Holm {int(d.sig_holm.sum())}件 / BH {int(d.sig_bh.sum())}件",
                  f"- 補正前のみ有意(参考・有意とは扱わない): {int(d.sig_raw_only.sum())}件", ""]
            hl = d[d.code.isin(cfg.highlight)]
            if len(hl):
                L += ["| 変数 | r | 95%CI(Fisher) | ρ | τ | 並べ替えp | Holm | BH |", "|---|---|---|---|---|---|---|---|"]
                for _, r in hl.iterrows():
                    L.append(f"| {r.code} {r.label} | {r.pearson_r:.3f} | [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | "
                             f"{r.spearman_rho:.3f} | {r.kendall_tau:.3f} | {r.p_perm:.4f} | {r.p_holm:.4f} | {r.p_bh:.4f} |")
                L.append("")
            top = d.reindex(d.pearson_r.abs().sort_values(ascending=False).index).head(10)
            L += ["上位10件(|r|順):", "", "| 変数 | r | BH | 区分 |", "|---|---|---|---|"]
            for _, r in top.iterrows():
                tag = "補正後有意" if r.sig_bh else ("補正前のみ" if r.sig_raw_only else "有意でない")
                L.append(f"| {r.code} {r.label} | {r.pearson_r:.3f} | {r.p_bh:.4f} | {tag} |")
            L.append("")
    L += ["## 警告", ""] + [f"- {w}" for w in (res.warnings or ["なし"])] + ["", "## 除外した変数", ""]
    L += [f"- {e['sex']} {e['code']}: {e['reason']}" for e in res.exclusions[:50]] or ["- なし"]
    if len(res.exclusions) > 50:
        L.append(f"- …ほか{len(res.exclusions) - 50}件(Excelの「除外ログ」参照)")
    if not font_ok:
        L += ["", "※ 日本語フォントが見つからず、図の文字が欠ける可能性がある。"]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
