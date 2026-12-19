"""Price and reference parsing. Unknown digits are never interpreted as a bid."""

import re


def reference(word):
    text, conf = word
    if conf < 0.80:
        return
    pattern = r"(\d{1,3}(?:,\d{3})+|\d{3,8})"
    m = re.fullmatch(pattern + r"[~～〜—-]" + pattern, re.sub(r"\s", "", text.replace("，", ",")))
    if m:
        a, b = [int(x.replace(",", "")) for x in m.groups()]
        if 0 < a <= b <= 99999999 and a % 50 == 0 and b % 50 == 0:
            return [a, b]


def number(w, zero=False):
    t, q = w
    t = re.sub(r"[\s，,.。]", "", t).strip()
    if zero and t in ("O", "o", "0", "〇"):
        return 0
    if q < 0.60:
        return None
    m = re.search(r"(\d+)$", t)
    return int(m[1]) if m else None


def money(w):
    t, q = w
    s = re.sub(r"\s", "", t).replace("，", ",").replace(".", ",")
    s = re.sub(r",+", ",", s)
    m = re.search(r"(?<![\d,])(\d{1,3}(?:,\d{3})+|\d{3,8})$", s)
    if m and q > 0.54:
        return int(m[1].replace(",", ""))
    return 0 if re.search(r"投入[◎oO0]+$", s) else None
