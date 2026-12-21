"""Information equivalence and physical support on an open wealthy board."""

import numpy as np
from game_rules import WEALTHY
from reader import Reader
from valuation.bank import Bank
from valuation.layout_check import packed
from valuation.service import Evidence, canonical_facts, supported


def test_facts():
    def key(facts, tiles=()):
        return canonical_facts(facts, tiles)

    for f in [{8206: 1}, {8305: 200000}, {8105: 2}, {8504: 200000}]:
        assert key(f) == key({8001: "Z", **f})
        assert key(f) != key({8001: "S", **f})
    assert key({8206: 0}) != key({8206: 0, 8001: "Z"})
    assert key({8205: 3}) != key({8205: 3, 8001: "S"})
    assert key({8205: 3, 8206: 0}) == key({8205: 3, 8206: 0, 8001: "S"})
    assert key({8001: "Z"}, [dict(q="Z")]) == ()
    assert key({8001: "Z"}, []) != ()
    total = {8205: 3, 8304: 1000000}
    for f in (
        {8205: 3, 8503: 333333.33},
        {8304: 1000000, 8503: 333333.33},
        dict(total),
    ):
        assert key(f) == key(total)
    assert key({**total, 8503: 333333.34}) != key(total)
    counts = {8202: 4, 8203: 5, 8204: 8, 8205: 6, 8206: 1}
    assert key(counts) == key({8201: 24, **counts})
    assert key(counts) != key({8201: 25, **counts})


def test_distribution():
    # An anchor in row ten rules out boxes ending before cell 118.
    tiles = [
        dict(x=8, y=8, w=2, h=2, q="C", c="珠宝饰品"),
        dict(x=0, y=9, w=2, h=1, q="C", c="珠宝饰品"),
    ]
    b = Bank(room=WEALTHY.name)

    def ev(f):
        return Evidence.capture("", tiles, f, (0, 0), scene="2/buy")

    before = ev({8206: 1, 8309: 1200000})
    after = ev({8309: 1200000, 8001: "Z", 8206: 1})
    assert before.key == after.key
    for seed in (259831, 259832):
        a, c = [
            e.estimate(b, (), None, 896, seed=seed, recover=False)
            for e in (before, after)
        ]
        assert supported(a) and packed(a)
        assert (a["source"].area[a["w"] > 0] >= 118).all()
        for k in ("v", "w", "q"):
            assert np.array_equal(a[k], c[k])


def test_public_transition():
    r = Reader()
    r.check_venue("buy", 6000)
    r.check_venue("buy", 6000)
    r.hero = 5
    r.opponents = None
    r.lastRound = 2
    r.current = [dict(x=0, y=0, w=1, h=1, q="A")]
    r.phase = "buy"
    r.audit = dict(round=2, offers=[dict(id=8205, price=6000)])
    r.facts = {8206: 1}
    r.update(None)
    old, key = r.p, r.key
    assert old and key[-1] == "2/buy"
    r.phase = "pub"
    r.audit = dict(round=2, offers=[dict(id=8001, given=True)])
    for _ in range(2):
        r.record(8001, "Z")
    assert r.facts[8001] == "Z" and r.p is old
    view = r.update(None)
    assert r.key == key and r.p is old and r.audit["redundantFacts"] == [8001]
    assert "已知信息" in r.explain(view)["reason"]
    r.phase = "lot"
    r.audit = dict(round=2)
    r.update(None)
    assert r.p is old
    r.facts[8205] = 4
    r.update(None)
    assert r.key != key and r.p is not old and not Evidence.scene_from_key(r.key)


if __name__ == "__main__":
    test_facts()
    test_distribution()
    test_public_transition()
    print(
        "PASS equivalent evidence, packed support, duplicate receipts and phase transitions"
    )
