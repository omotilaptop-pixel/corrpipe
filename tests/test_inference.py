"""確認分析の統計部品のテスト(合成データと手計算・scipyとの照合)。"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from corrpipe.inference import (breusch_pagan, min_detectable_r, moran_i, ols, partial_r, required_n, tost_r, vif)
from corrpipe.keys import PREFS, adjacency_matrix
from corrpipe.merge import build_merged


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = 1.0 + X @ np.array([0.5, -0.3, 0.0]) + rng.normal(size=n)
    return y, X


def test_ols_matches_lstsq_and_classical_se():
    y, X = _data()
    o = ols(y, X)
    Xc = np.column_stack([np.ones(len(y)), X])
    assert np.allclose(o["b"], np.linalg.lstsq(Xc, y, rcond=None)[0])
    res = y - Xc @ o["b"]
    s2 = res @ res / (len(y) - 4)
    assert np.allclose(o["se"], np.sqrt(np.diag(np.linalg.inv(Xc.T @ Xc)) * s2))


def test_hc3_close_to_classical_when_homoskedastic():
    y, X = _data(n=2000, seed=1)
    o = ols(y, X)
    assert np.allclose(o["se_hc3"], o["se"], rtol=0.1)


def test_hc3_larger_with_high_leverage_outlier():
    rng = np.random.default_rng(2)
    x = np.append(rng.normal(size=30), 8.0)
    y = np.append(rng.normal(size=30), 6.0)
    o = ols(y, x)
    assert o["h"][-1] > 0.5 and o["cooks"].argmax() == 30


def test_wls_equals_ols_on_unit_weights_and_differs_otherwise():
    y, X = _data(n=60)
    assert np.allclose(ols(y, X, w=np.ones(60))["b"], ols(y, X)["b"])
    assert not np.allclose(ols(y, X, w=np.arange(1, 61))["b"], ols(y, X)["b"])


def test_vif_collinear_and_independent():
    rng = np.random.default_rng(3)
    a = rng.normal(size=500)
    X = np.column_stack([a, a + 0.05 * rng.normal(size=500), rng.normal(size=500)])
    v = vif(X)
    assert v[0] > 100 and v[1] > 100 and v[2] < 1.1


def test_breusch_pagan_detects_heteroskedasticity():
    rng = np.random.default_rng(4)
    x = rng.uniform(1, 10, 400)
    e_h = rng.normal(size=400) * x
    e_o = rng.normal(size=400)
    assert breusch_pagan(e_h, x)[1] < 0.001
    assert breusch_pagan(e_o, x)[1] > 0.01


def test_partial_r_matches_formula_and_df():
    y, X = _data(n=100, seed=5)
    x, z = X[:, 0], X[:, 1]
    rxy, rxz, ryz = (np.corrcoef(a, b)[0, 1] for a, b in ((x, y), (x, z), (y, z)))
    expect = (rxy - rxz * ryz) / np.sqrt((1 - rxz**2) * (1 - ryz**2))
    pr = partial_r(x, y, z)
    assert pr["r"] == pytest.approx(expect)
    assert pr["df"] == 97 and pr["n"] == 100
    t = pr["r"] * np.sqrt(97 / (1 - pr["r"] ** 2))
    assert pr["p"] == pytest.approx(2 * stats.t.sf(abs(t), 97))
    assert pr["lo"] < pr["r"] < pr["hi"]


def test_partial_r_drops_nan_rows():
    y, X = _data(n=50, seed=6)
    y = y.copy()
    y[:5] = np.nan
    assert partial_r(X[:, 0], y, X[:, 1])["n"] == 45


def test_moran_positive_for_smooth_field_and_adjacency_sanity():
    W = adjacency_matrix()
    assert (W == W.T).all() and W.sum() == 182            # 91組
    assert W[PREFS.index("沖縄県")].sum() == 0
    assert W[PREFS.index("東京都")].sum() == 4
    assert W[PREFS.index("長野県")].sum() == 8             # 日本一多く隣接する県
    assert W[PREFS.index("北海道")].sum() == 1
    # 東日本ほど高い値(連続的に変化) -> 正の空間自己相関。ランダムなら期待値付近
    smooth = np.arange(47, dtype=float)
    assert moran_i(smooth, W) > 0.2
    rng = np.random.default_rng(0)
    vals = [moran_i(rng.permutation(smooth), W) for _ in range(300)]
    assert abs(np.mean(vals) + 1 / 46) < 0.03


def test_tost_equivalence_and_non_equivalence():
    assert tost_r(0.0, 400, 0, 0.3)["equivalent"]
    assert not tost_r(0.0, 30, 0, 0.3)["equivalent"]
    assert not tost_r(0.5, 400, 0, 0.3)["equivalent"]


def test_power_helpers_known_values():
    # n=47, α=.05, 検出力80%で最小検出 |r| ≈ 0.40(教科書値 n=47 -> r≈0.40)
    assert min_detectable_r(47) == pytest.approx(0.399, abs=0.005)
    assert required_n(0.3) == 85                        # 相関0.3の検出に必要な n=85
    assert required_n(0.5) == 30                        # Fisher z近似(厳密法の29よりわずかに保守的)


def test_build_merged_validates_and_normalizes(tmp_path):
    rows = [["x", "Prefecture", "A1101", "A1102"], [None, "年度", 2024, 2024], ["地域コード", "都道府県", "総人口", "日本人人口"]]
    for p in ["全国"] + [p[:-1] if p != "北海道" else p for p in PREFS]:   # 「東京」など県名の短縮表記
        rows.append(["R", p, 10.0, 9.0])
    f = tmp_path / "e.xlsx"
    pd.DataFrame(rows).to_excel(f, header=False, index=False)
    spec = {"sources": [{"path": str(f), "layout": "ssdse_e", "columns": ["A1101"]}],
            "derived": {"d": "A1101 / 2"}}
    m = build_merged(spec)
    assert list(m.data.index) == PREFS and m.data["d"].eq(5.0).all()
    assert any("全国" in line for line in m.log)
    # 1県欠ければ例外
    pd.DataFrame(rows[:-1]).to_excel(f, header=False, index=False)
    with pytest.raises(ValueError, match="47都道府県"):
        build_merged(spec)
