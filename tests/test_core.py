"""(b)合成データ、(c)キー表記ゆれ、(d)多重検定補正の手計算との一致。"""
import numpy as np
import pytest

from corrpipe.corr import fisher_ci, pearson_p, pearson_vec
from corrpipe.keys import normalize_pref
from corrpipe.multitest import bh, holm


def test_synthetic_r_and_ci():
    # y = x の完全一致、x と反転、および手計算できる小例
    x = np.arange(10.0)
    r, n = pearson_vec(x, np.column_stack([x, -x, x**2]))
    assert r[0] == pytest.approx(1.0) and r[1] == pytest.approx(-1.0)
    assert r[2] == pytest.approx(np.corrcoef(x, x**2)[0, 1])
    # r=0.5, n=28 -> z=atanh(.5)=0.549306, se=1/5=0.2, 95%CI=tanh(0.549306∓0.391993)
    lo, hi = fisher_ci(0.5, 28)
    assert float(lo) == pytest.approx(np.tanh(0.549306 - 1.959964 * 0.2), abs=1e-5)
    assert float(hi) == pytest.approx(np.tanh(0.549306 + 1.959964 * 0.2), abs=1e-5)


def test_pearson_pairwise_nan():
    x = np.array([1, 2, 3, 4, 5.0])
    y = np.array([2, 4, np.nan, 8, 10.0])
    r, n = pearson_vec(x, y)
    assert n[0] == 4 and r[0] == pytest.approx(1.0)


def test_pearson_p_matches_scipy():
    from scipy import stats
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=30), rng.normal(size=30)
    r, n = pearson_vec(x, y)
    assert pearson_p(r, n)[0] == pytest.approx(stats.pearsonr(x, y)[1])


@pytest.mark.parametrize("raw,expected", [
    ("東京", "東京都"), ("東京都", "東京都"), (" 東京 都 ", "東京都"), ("大阪", "大阪府"),
    ("京都", "京都府"), ("北海道", "北海道"), ("R13000", "東京都"), ("13", "東京都"), (13, "東京都"),
    ("沖縄", "沖縄県"), ("全国", None), ("R00000", None), ("48", None), (None, None),
])
def test_normalize_pref(raw, expected):
    assert normalize_pref(raw) == expected


def test_holm_hand_calculation():
    # p=[0.01,0.04,0.03,0.005], m=4: 昇順 .005,.01,.03,.04 -> *4,*3,*2,*1 = .02,.03,.06,.04 -> 累積最大 .02,.03,.06,.06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_bh_hand_calculation():
    # 昇順 .005,.01,.03,.04 -> *4/1,*4/2,*4/3,*4/4 = .02,.02,.04,.04 -> 後ろからの累積最小 .02,.02,.04,.04
    assert bh([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_multitest_nan_and_cap():
    out = holm([0.5, np.nan, 0.9])
    assert np.isnan(out[1]) and out[0] == pytest.approx(1.0) and out[2] == pytest.approx(1.0)
    assert bh([0.9, 0.95])[0] <= 1.0
