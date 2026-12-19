"""Numeric answers shared by replay OCR and the viewer. Pure text only."""

import re
import unicodedata


def _normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).replace("為", "为"))


def split_number(top, lower):
    """A line break at the thousands separator may contain a stray stroke."""
    head = re.search(r"为(\d{1,3})[,、.][一—-]?$", _normalize(top))
    tail = re.fullmatch(r"(\d{3}(?:\.\d{1,2})?)[.。]?", _normalize(lower))
    if head and tail:
        return "为" + head[1] + "," + tail[1]


def value(text, key):
    """Accept an answer only if its unit and number are complete.

    A card asking for the average of 1-cell items also contains a '为1格'
    in the question. A missing response must never turn that 1 into a price.
    """
    if key is None or key // 1000 != 8:
        return None
    line = _normalize(text)
    if "为" not in line or "?" in line:
        return None
    answer = line.rsplit("为", 1)[1]
    # A decorative stroke sometimes follows a complete full stop. Never
    # strip it from '为136，一' where the amount continues on the next line.
    answer = re.sub(r"。[一—-]+$", "。", answer)
    answer = re.sub(r"(?<=[格件级])[,、.][一—-]*$", "。", answer)
    if key == 8001:
        match = re.fullmatch(r"([CBASZ])级?[.。]?", answer)
        return match[1] if match else None
    if 8100 <= key < 8300:
        unit = "格" if key < 8200 else "件"
        match = re.fullmatch(r"(\d{1,3})" + unit + r"[.。]?", answer)
        if match and int(match[1]) <= 120:
            return int(match[1])
        return None

    # '136，一' plus '694.44。' is 136694.44. A comma with no complete
    # continuation is not a decimal terminator, even on repeated frames.
    answer = re.sub(r"^(\d{1,3})[,、][一—-]?(?=\d{3}(?:[.。]|币|$))", r"\1,", answer)
    match = re.fullmatch(r"(\d[\d,.]*?)(?:币)?[.。]?", answer)
    if not match:
        return None
    token = match[1]
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        token = token.replace(".", ",")
    if not re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?", token):
        return None
    amount = float(token.replace(",", ""))
    if key == 8002 or key >= 8500:
        if amount > 15_000_000:
            return None
    elif amount % 50 or amount > 35_000_000:
        return None
    return int(amount) if amount.is_integer() else amount


def answer_from_lines(top, lower, key):
    """Allow a second line only as a continuation of the question or answer."""
    a, b = _normalize(top), _normalize(lower)
    wrapped = split_number(a, b)
    if wrapped:
        return value(wrapped, key)
    if not b or "。" in a:
        return value(a, key)
    # Prevent an unreadable second row from shortening a known thousands group.
    if re.search(r"为\d{1,3}[,、][一—-]?$", a):
        return None
    if "为" in b or a.endswith("为") or re.search(r"[\d,.]$", a):
        return value(a + b, key)
    return value(a, key)
