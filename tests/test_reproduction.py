"""予備分析(SSDSE-D 単体)の数値を再現できること。"""
import numpy as np
import pytest

from corrpipe.corr import fisher_ci, partial_corr, pearson_vec
from corrpipe.ssdse import SEXES, by_sex

# 予備分析の基準値(小数3桁)
R_MC00 = {"0_総数": 0.845, "1_男": 0.797, "2_女": 0.789}
R_MG16 = {"0_総数": 0.244, "1_男": 0.056, "2_女": 0.457}


def test_shape(ssdse_d):
    d = ssdse_d.data
    assert len(d) == 47 * 3
    assert (d.groupby("sex").size() == 47).all()
    assert "全国" not in set(d["pref"])


@pytest.mark.parametrize("sex", SEXES)
def test_pearson_matches_preliminary(ssdse_d, sex):
    d = by_sex(ssdse_d, sex)
    r, n = pearson_vec(d["MB021"].values, d[["MC00", "MG16"]].values)
    assert n.tolist() == [47, 47]
    assert round(r[0], 3) == R_MC00[sex]
    assert round(r[1], 3) == R_MG16[sex]


def test_fisher_ci_total(ssdse_d):
    d = by_sex(ssdse_d, "0_総数")
    r, n = pearson_vec(d["MB021"].values, d["MC00"].values)
    lo, hi = fisher_ci(r, n)
    assert round(float(lo[0]), 3) == 0.737
    assert round(float(hi[0]), 3) == 0.911


def test_part_whole_mb021_mb00(ssdse_d):
    d = by_sex(ssdse_d, "0_総数")
    r, _ = pearson_vec(d["MB021"].values, d["MB00"].values)
    assert round(float(r[0]), 3) == 0.963


def test_partial_corr_controlling_mb00(ssdse_d):
    # 基準値 -0.07 は 女×MC00(-0.072)。総数では +0.004 で一致しない点に注意。
    f = by_sex(ssdse_d, "2_女")
    assert round(partial_corr(f["MB021"].values, f["MC00"].values, f["MB00"].values), 3) == -0.072
    t = by_sex(ssdse_d, "0_総数")
    assert round(partial_corr(t["MB021"].values, t["MC00"].values, t["MB00"].values), 3) == 0.004
