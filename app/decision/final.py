"""One ceiling from the same posterior as the visible density."""
import math


def ceiling(mean, rules):
    if not math.isfinite(mean) or mean < rules.start:
        return 0
    return rules.start + int((min(mean, rules.max_bid) - rules.start) // rules.increment) * rules.increment


def break_even(post, price, spent, rules):
    """Weighted probability of covering all costs if bought at this price."""
    if not price or spent is None or not 0 <= spent <= rules.max_spent:
        return None
    threshold = price + spent + rules.entry
    weights = post["w"]
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0:
        return None
    return float(weights[post["v"] >= threshold].sum()) / total
