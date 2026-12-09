"""都道府県キーの正規化(表記ゆれ・地域コード対応)。"""
from __future__ import annotations

import re

PREFS = [
    "北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県", "茨城県", "栃木県", "群馬県",
    "埼玉県", "千葉県", "東京都", "神奈川県", "新潟県", "富山県", "石川県", "福井県", "山梨県", "長野県",
    "岐阜県", "静岡県", "愛知県", "三重県", "滋賀県", "京都府", "大阪府", "兵庫県", "奈良県", "和歌山県",
    "鳥取県", "島根県", "岡山県", "広島県", "山口県", "徳島県", "香川県", "愛媛県", "高知県", "福岡県",
    "佐賀県", "長崎県", "熊本県", "大分県", "宮崎県", "鹿児島県", "沖縄県",
]
_SHORT = {p[:-1]: p for p in PREFS if p != "北海道"}   # 東京 -> 東京都
_BY_CODE = {f"R{i:02d}000": p for i, p in enumerate(PREFS, start=1)}

REGIONS = {
    "北海道": PREFS[0:1], "東北": PREFS[1:7], "関東": PREFS[7:14], "中部": PREFS[14:23],
    "近畿": PREFS[23:30], "中国": PREFS[30:35], "四国": PREFS[35:39], "九州沖縄": PREFS[39:47],
}


def normalize_pref(v) -> str | None:
    """名称('東京','東京都',' 東京 都 ')または地域コード('R13000','13','13000')を正式名へ。
    解決できなければ None。"""
    if v is None:
        return None
    s = re.sub(r"[\s　]", "", str(v))
    if not s or s == "nan":
        return None
    if s in PREFS:
        return s
    if s in _SHORT:
        return _SHORT[s]
    if s in _BY_CODE:
        return _BY_CODE[s]
    m = re.fullmatch(r"R?(\d{1,2})(000)?", s)
    if m and 1 <= int(m.group(1)) <= 47:
        return PREFS[int(m.group(1)) - 1]
    return None


def region_of(pref: str) -> str | None:
    for r, ps in REGIONS.items():
        if pref in ps:
            return r
    return None


# 隣接関係(陸続き + 橋・トンネルで結ばれた海峡越え5組)。沖縄県は隣接なし。
_ADJ = """北海道-青森 青森-岩手 青森-秋田 岩手-秋田 岩手-宮城 宮城-秋田 宮城-山形 宮城-福島 秋田-山形 山形-福島 山形-新潟
福島-茨城 福島-栃木 福島-群馬 福島-新潟 茨城-栃木 茨城-埼玉 茨城-千葉 栃木-群馬 栃木-埼玉 群馬-埼玉 群馬-新潟 群馬-長野
埼玉-千葉 埼玉-東京 埼玉-山梨 埼玉-長野 千葉-東京 東京-神奈川 東京-山梨 神奈川-山梨 神奈川-静岡 新潟-富山 新潟-長野
富山-石川 富山-岐阜 富山-長野 石川-福井 石川-岐阜 福井-岐阜 福井-滋賀 福井-京都 山梨-長野 山梨-静岡 長野-岐阜 長野-静岡 長野-愛知
岐阜-愛知 岐阜-三重 岐阜-滋賀 静岡-愛知 愛知-三重 三重-滋賀 三重-京都 三重-奈良 三重-和歌山 滋賀-京都 京都-大阪 京都-兵庫 京都-奈良
大阪-兵庫 大阪-奈良 大阪-和歌山 兵庫-鳥取 兵庫-岡山 兵庫-徳島 奈良-和歌山 鳥取-島根 鳥取-岡山 鳥取-広島 島根-広島 島根-山口
岡山-広島 岡山-香川 広島-山口 広島-愛媛 山口-福岡 徳島-香川 徳島-愛媛 徳島-高知 香川-愛媛 愛媛-高知
福岡-佐賀 福岡-熊本 福岡-大分 佐賀-長崎 熊本-大分 熊本-宮崎 熊本-鹿児島 大分-宮崎 宮崎-鹿児島"""


def adjacency_matrix():
    """47×47の対称2値行列(PREFS順)。"""
    import numpy as np
    idx = {normalize_pref(p): i for i, p in enumerate(PREFS)}
    W = np.zeros((47, 47))
    for pair in _ADJ.split():
        a, b = pair.split("-")
        i, j = idx[normalize_pref(a)], idx[normalize_pref(b)]
        W[i, j] = W[j, i] = 1
    return W
