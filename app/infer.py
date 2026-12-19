"""Compatibility surface for saved studies and callers of the original Bank API."""

from game_rules import CARDS, CATS, DB, GRADES, ITEMS, P, ROLES, START, STEP, coins
from valuation.spatial import FULL, Layouts, free_mask, rect, scan_gap, vacancies
from valuation.bank import Bank as ValuationBank
from valuation.posterior import (
    clean_tail,
    order_weight,
    highest_breakdown,
    quantiles,
    distribution,
    apply_scan_evidence,
    gap_detail,
    gap_estimate,
)
from decision.information import quote
import numpy as np


class Bank(ValuationBank):
    def quote(self, k, p, round_no=4, reach=None, spent=0):
        return quote(self, k, p, round_no, reach, spent)

    def budget(self, k, p, round_no=4, reach=None):
        return self.quote(k, p, round_no, reach)[0]
