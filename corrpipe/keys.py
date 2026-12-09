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
