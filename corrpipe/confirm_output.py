"""確認分析の出力: Excel・図(300dpi, 幅7.6cm)・Markdownレポート。

文言の規則: 補正前のp値だけで「有意」とは書かない。仮説と逆向きの結果もそのまま書く。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .confirm import SET_NONE, ConfirmResult, Ctx
from .output import setup_font

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # カテゴリ色 slot1-3(散布系で検証済みの3色)
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
SEX_COLOR = {"総数": BLUE, "男": ORANGE, "女": AQUA}
SET_LABEL = {SET_NONE: "未調整", "demog": "+人口密度・高齢化", "socio": "+所得・大学生比率",
             "full": "+単独世帯(主モデル)", "full_fac": "+体育施設数", "prelim_mb00": "MB00のみ統制(予備)"}


def write_excel(path, res: ConfirmResult) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in res.tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=name == "共変量の記述")
        pd.DataFrame([{"項目": k, "内容": json_s(v)} for k, v in res.prereg.items()]).to_excel(
            xw, sheet_name="事前登録記録", index=False)


def json_s(v):
    import json
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _fmt(v, nd=3, integer=False):
    if integer and isinstance(v, (float, np.floating)) and not np.isnan(v):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        if 0 < abs(v) < 0.001:
            return f"{v:.1e}"
        return f"{v:.{nd}f}"
    return str(v)


def md_table(df: pd.DataFrame, cols=None, nd=3) -> str:
    cols = cols or list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(_fmt(r[c], nd, c in ("n", "df", "件数", "共変量数", "マージンrの検出に必要なn"))
                                      for c in cols) + " |")
    return "\n".join(out)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=6, length=2)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _xn(ctx):
    return ctx.cfg.raw["confirm"]["primary"].get("x_name", ctx.px)


def _yn(ctx):
    return ctx.cfg.raw["confirm"]["primary"].get("y_name", ctx.py)


def forest_plot(ctx: Ctx, res: ConfirmResult, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_font()
    adj = res.tables["2_交絡調整"]
    sets = [SET_NONE, *ctx.sets]
    fig, ax = plt.subplots(figsize=(7.6 / 2.54, 6.0 / 2.54))
    sexes = list(dict.fromkeys(adj.性別))
    for j, sx in enumerate(sexes):
        for i, st in enumerate(sets):
            r = adj[(adj.性別 == sx) & (adj.モデル == st)].iloc[0]
            y = i + (j - 1) * 0.22
            ax.plot([r.r_lo, r.r_hi], [y, y], color=SEX_COLOR[sx], lw=1.1, solid_capstyle="round")
            ax.plot(r.偏相関r, y, "o", ms=3.4, color=SEX_COLOR[sx], mec="#fcfcfb", mew=0.6,
                    label=sx if i == 0 else None)
    ax.axvline(0, color=MUTED, lw=0.7, ls="--")
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels([SET_LABEL.get(s, s) for s in sets], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.set_xlabel(f"{_xn(ctx)}と{_yn(ctx)}の相関(95%CI)", fontsize=6, color=INK)
    _style(ax)
    ax.legend(fontsize=6, frameon=False, loc="lower left", handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def spec_plot(ctx: Ctx, res: ConfirmResult, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_font()
    sp = res.tables["5_仕様曲線"]
    sp = sp[(sp.x == ctx.px) & (sp.性別 == "総数")]
    a = sp[sp.モデル == SET_NONE].sort_values("r")
    b = sp[sp.モデル == ctx.main_set].set_index("y").loc[a.y]
    fig, ax = plt.subplots(figsize=(7.6 / 2.54, 5.2 / 2.54))
    xs = np.arange(len(a))
    ax.axhline(0, color=MUTED, lw=0.7, ls="--")
    ax.plot(xs, a.r, "o-", ms=2.8, lw=0.8, color=BLUE, mec="#fcfcfb", mew=0.4, label="未調整")
    ax.plot(xs, b.r, "o-", ms=2.8, lw=0.8, color=ORANGE, mec="#fcfcfb", mew=0.4, label="調整後(主モデル)")
    ax.set_xticks([])
    ax.set_xlabel(f"スポーツの種目({len(a)}種)を未調整rの順に並べた", fontsize=6, color=INK)
    ax.set_ylabel(f"{_xn(ctx)}との相関 r(総数)", fontsize=6, color=INK)
    ax.set_ylim(-1, 1)
    _style(ax)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(fontsize=6, frameon=False, loc="upper left", borderaxespad=0.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def write_report(path, ctx: Ctx, res: ConfirmResult) -> None:
    t = res.tables
    prim, adj, perm = t["1_主仮説と基本検定"], t["2_交絡調整"], t["2b_偏相関の並べ替え"]
    mor, cl, loo = t["3_Moran"], t["3_地方クラスタ"], t["3_地方抜き"]
    spl, summ, eq, dec = t["4_分割再現"], t["5b_仕様曲線の要約"], t["6_同等性と検出力"], t["7_地方間と地方内"]
    pre = res.prereg
    L = ["# 確認分析レポート(検定と裏付け)", ""]
    L += ["## 0. 事前に固定した仮説と判定基準", "",
          f"- 主仮説: {pre['主仮説']['文']}(`{ctx.px}` × `{ctx.py}`、方向={ctx.direction})",
          f"- 検定族: {pre['確認の検定族']}。有意水準 α={ctx.alpha}",
          f"- 支持の判定基準: {pre['支持の判定基準']}",
          f"- 記録: `prereg_record.json`(設定ファイルと入力データのSHA256、作成時刻 {pre['作成時刻']})",
          f"- **限界**: {pre['重要な限界']}", ""]
    L += ["## 1. 判定(要約)", ""]
    for sx, v in res.verdict.items():
        L.append(f"- **{sx}**: {v['判定']}  / 未調整 r={v['未調整r']:.3f}、"
                 f"調整後の偏相関 r={v['調整後偏相関r']:.3f} "
                 f"[{v['調整後CI'][0]:.3f}, {v['調整後CI'][1]:.3f}]、Holm補正後の片側並べ替えp={v['補正後片側p']:.4f}")
    L += ["", "※仮説と逆向きの結果もそのまま報告する(結果を見てから仮説の向きは変えない)。", ""]
    L += ["## 2. 基本検定(未調整)", "", md_table(prim, ["性別", "n", "pearson_r", "ci_lo", "ci_hi", "spearman_rho",
                                                     "kendall_tau", "boot_lo", "boot_hi", "p_perm_two", "p_perm_one",
                                                     "p_perm_one_holm"]), "",
          "並べ替え回数が有限のため p の最小は 1/(B+1)。Holm補正は性別3区分の族で行った。", "",
          "診断:", "", md_table(prim, ["性別", "shapiro_p_x", "shapiro_p_y", "cook_max", "cook_top3", "cook_n_over_4n",
                                      "loo_min", "loo_min_pref", "loo_max", "loo_max_pref", "r_excl_tokyo",
                                      "r_excl_tokyo_osaka_aichi"]), ""]
    L += ["## 3. 交絡調整", "",
          "**予備分析の偏相関(女 −0.07)との関係**: 予備分析は `MB00`(学習・自己啓発の総数)だけを統制していた。"
          "MB00 は MB021 を構成要素に含む(部分-全体)ため、統制すると MB021 の分散そのものを削り、"
          "共通の「活動的な県」因子まで除いてしまう(悪い統制の疑い)。"
          "下表の `prelim_mb00` がその再現で、県の人口・経済的性質を統制した他のモデルと符号・大きさが異なる。"
          "どの統制を正当とみなすかで結論が変わることを、論文では明記する必要がある。", "",
          "共変量セット: " + " / ".join(f"`{k}`={','.join(v)}" for k, v in ctx.sets.items()) +
          f"。主モデルは `{ctx.main_set}`。", "",
          md_table(adj, ["性別", "モデル", "n", "偏相関r", "r_lo", "r_hi", "標準化β", "SE_HC3", "p_HC3_two",
                         "β_WLS", "p_WLS_HC3", "VIF_max", "BP_p", "残差Shapiro_p", "cook_max", "cook_max_pref",
                         "偏相関LOO_min", "偏相関LOO_max"]), "",
          "偏相関の並べ替え検定(全体/地方内のみ):", "", md_table(perm), "",
          "VIFの内訳は Excel の「2_交絡調整」シート。VIF>10は多重共線性の目安。", ""]
    L += ["## 4. 空間・地域への対処", "",
          "Moran's I(隣接=陸続き+橋/トンネルで結ばれた海峡越え5組。沖縄は隣接なし):", "", md_table(mor), "",
          "地方クラスタ・ブートストラップ/地方固定効果:", "", md_table(cl), "",
          "地方を1つ除いた再計算:", "", md_table(loo), "",
          "地方は8つしかなく(北海道は1県)、クラスタ手法は不安定。補助的に読む。", ""]
    L += ["## 5. 分割再現と仕様曲線", "",
          f"探索側={'・'.join(ctx.explore)}、確認側=それ以外。探索側で見えたものを確認側で1回だけ確かめる。", "",
          md_table(spl), "", "仕様曲線の要約(x×モデルごと。BH補正は 性別×x×モデル で種目方向に実施):", "",
          md_table(summ[summ.x == ctx.px] if (summ.x == ctx.px).any() else summ), "",
          "※仕様曲線は記述であり、補正前p値で「有意」と読まない。", ""]
    L += ["## 6. 同等性検定と検出力", "",
          f"同等性の範囲 ±{ctx.margin}(Fisher z、TOST、90%CI)。「差がない」と言うには同等性が示される必要がある。", "",
          md_table(eq, ["性別", "モデル", "n", "r", "ci90_lo", "ci90_hi", "p_tost", "equivalent", "最小検出r_検出力80",
                        "マージンrの検出に必要なn"]), ""]
    L += ["## 7. 生態学的相関の分解と限界", "", md_table(dec), "",
          "- 県単位の相関は、個人の「PC学習をする人ほどスポーツをしない」を示さない(生態学的誤謬)。",
          "- MB021 は『過去1年のパソコンなどの情報処理の学習・自己啓発の行動者率』で、PC利用時間そのものではない。",
          "- 共変量の調査年は 2020〜2024 年とSSDSE-Dの2021年調査と一致しない(定義は共変量の記述シート)。",
          "- 個人レベルの裏付けには個票(社会生活基本調査の匿名データ等)が必要。`docs/Perplexity_prompt.md` を参照。", "",
          "## 図", "", "- `confirm_forest.png`: 調整による相関の変化(95%CI)", "- `confirm_spec.png`: スポーツ種目ごとの相関(未調整と調整)", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")
