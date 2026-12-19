"""Parse the visible rush fee only if both crops and the button agree."""

from game_rules import MAX_RUSH_READING


def observe_fee(words, bright, money, maximum=MAX_RUSH_READING):
    a, b, title, wallet = words
    fee = money(a)
    if (
        not bright
        or title[1] < 0.78
        or "提前竞拍" not in title[0].replace(" ", "")
        or not fee
        or fee != money(b)
        or min(a[1], b[1]) < 0.78
        or fee % 1000
        or not 1000 <= fee <= maximum
    ):
        return None
    cash = money(wallet) if wallet[1] >= 0.80 else None
    return (fee, cash)
