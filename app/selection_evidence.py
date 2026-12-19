"""Evidence of how a set of visible tiles was chosen. No outcome or valuation."""

from collections import defaultdict
from typing import NamedTuple
from game_rules import CARDS, CATS, GRADES


class Reveal(NamedTuple):
    categories: tuple = ()
    random_grades: bool = False

    @classmethod
    def recorded(cls, state):
        """Use only tags actually saved before this decision, never the receipt."""
        obs = state.get("observed") or state
        if any(state.get(k) for k in ("unstable", "subsetNote", "venueConflict")):
            return cls()
        if any(
            obs.get(k)
            for k in (
                "unstable_grid",
                "verified_subset",
                "unverified_rare",
                "deferred_marks",
            )
        ):
            return cls()
        if obs.get("picker_open") and not (
            state.get("phase") == "bid" and obs.get("confirmed_bid_overlay") is True
        ):
            return cls()
        names = obs.get("skill_categories")
        if state.get("hero") == 5 and isinstance(names, (list, tuple)):
            return cls(tuple(sorted({c for c in names if c in CATS})))
        if obs.get("random_grades") is True and random_role(
            state.get("hero"), state.get("round", state.get("rd"))
        ):
            return cls(random_grades=True)
        return cls()

    def fields(self):
        if self.categories:
            return dict(skill_categories=self.categories)
        if self.random_grades:
            return dict(random_grades=True)
        return {}


def random_role(hero, rd):
    return hero in (4, 7, 9) or (hero == 8 and rd in (1, 2, 3))


def complete_groups(tiles):
    """A point or unread colour prevents certifying the entire named group."""
    groups = defaultdict(list)
    partial = set()
    for t in tiles:
        c = t.get("c")
        if c not in CATS:
            continue
        if (
            not t.get("w")
            or not t.get("h")
            or t.get("q") not in tuple(GRADES)
            or t.get("region")
            or t.get("dashed")
        ):
            partial.add(c)
        else:
            groups[c].append((t["x"], t["y"], t["w"], t["h"], t["q"]))
    return {c: tuple(sorted(v)) for c, v in groups.items() if c not in partial}


def grade_sample(tiles):
    return bool(tiles) and all(
        t.get("q") in tuple(GRADES)
        and not t.get("c")
        and not t.get("region")
        and "itemId" not in t
        and "topCell" not in t
        for t in tiles
    )


def random_receipts(tiles, receipts):
    """Require a one-to-one count match. Extremes and skill reveals are not random."""
    if not grade_sample(tiles):
        return False
    expected = shapes = 0
    for _, _, key in receipts:
        card = CARDS.get(key)
        if not card:
            return False
        if card["f"] == 8:
            continue
        op = card["args"][0]
        if card["f"] != 2 or op not in (2, 3):
            return False
        count = card["args"][1]
        expected += count
        if op == 3:
            shapes += count
    return expected == len(tiles) and shapes == sum(
        bool(t.get("w") and t.get("h") and not t.get("dashed")) for t in tiles
    )


class SkillReveals:
    """Per-match evidence. Never equate a category icon with a complete reveal.

    A Ye batch can only start before a purchase in the corresponding round.
    Require two matching board reads in that window. A later change withdraws
    that category, even if the previous shape set reappears during a flash.
    """

    def __init__(self):
        self.round = 0
        self.last_read = None
        self.seen = set()
        self.previous = set()
        self.proved = {}
        self.listed = set()
        self.review = {}
        self.pending = None
        self.blocked = False

    def observe(
        self,
        hero,
        rd,
        phase,
        tiles,
        receipts=(),
        *,
        fresh=False,
        purchased=False,
        reliable=True,
        raw=None,
    ):
        if hero != 5:
            if self.round:
                self.__init__()
            # These agents do not automatically reveal graded silhouettes here.
            if reliable and random_role(hero, rd) and random_receipts(tiles, receipts):
                return Reveal(random_grades=True)
            return Reveal()
        if not reliable or not rd:
            self.review.clear()
            self.pending = None
            return Reveal()
        if rd < self.round:
            self.__init__()
        if fresh and raw is not None:
            # Polling a background worker can revisit one capture. Two
            # evaluations of the same decoded list are only one reading.
            fresh = raw is not self.last_read
            self.last_read = raw
        if rd != self.round:
            self.blocked = rd != self.round + 1
            self.round = rd
            self.previous = self.seen.copy()
            self.pending = None
        now = complete_groups(tiles)
        self.seen.update(t["c"] for t in tiles if t.get("c") in CATS)
        for c, group in tuple(self.proved.items()):
            if now.get(c) != group:
                del self.proved[c]
        # History names a fully revealed category, never its contents.
        # Require two new, clean observations of all its visible members.
        if self.listed and fresh and raw is not None:
            visible = complete_groups(raw)
            for cat in self.listed:
                group = now.get(cat)
                if not group or visible.get(cat) != group:
                    self.review.pop(cat, None)
                elif self.review.get(cat) == group:
                    self.proved[cat] = group
                else:
                    self.review[cat] = group
        new = self.seen - self.previous
        if (
            rd > 3
            or phase != "buy"
            or purchased
            or len(new) > 1
            or any(p == "buy" and r == rd for p, r, _ in receipts)
        ):
            self.blocked = True
        if not self.blocked and fresh and len(new) == 1:
            cat = next(iter(new))
            group = now.get(cat)
            if not group or (
                raw is not None and complete_groups(raw).get(cat) != group
            ):
                self.pending = None
            elif self.pending == (cat, group):
                self.proved[cat] = group
                self.blocked = True
            else:
                self.pending = (cat, group)
        return Reveal(tuple(sorted(self.proved)))
