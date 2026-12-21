"""Whole-group receipts and first-pass latency safeguards."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from box_stream import Stream
from game_rules import GRADES, CATS, CARDS
from reader import Reader
from selection_evidence import Reveal, CompleteReveals, apply_reveals
from valuation.service import Evidence, canonical_facts
from valuation.conditioned import Price


def test_reveals():
    for i, q in enumerate(GRADES):
        entries = {("buy", 2, 3001+i): {}}
        t = dict(x=0, y=0, w=1, h=1, q=q)
        tiles = [t, dict(t, x=2)]
        c = CompleteReveals()
        c.observe(entries, tiles, tiles, True)
        c.observe(entries, tiles, tiles, True)
        assert not c.counts()
        c.observe(entries, tiles, tiles.copy(), True)
        assert c.counts() == {8202+i: 2}
        c.observe(entries, tiles, [], True)
        assert c.counts() == {8202+i: 2}
        c.observe(entries, tiles, tiles+[dict(t, x=4)], True)
        assert not c.counts()
        for bad in ([], [dict(t, dashed=True)], [dict(t, region=True)], [t,t], [dict(q=q)]):
            for _ in range(2):
                c.observe(entries, bad, bad.copy(), True)
            assert not c.counts()
    r = Reader()
    r.room = True
    r.book.entries["buy",2,3005] = {}
    for _ in range(2):
        r.audit = dict(candidate_grid=[t])
        apply_reveals(r,[t],Reveal())
    assert r.facts == {8206:1}
    for _ in range(2):
        r.record(8206,1,("pub",2))
    r.refresh_grid()
    assert r.facts == {8206:1} and r.received[8206] == ("pub",2)
    r.reset()
    assert not r.facts and not r.complete.proved
    c = CompleteReveals()
    for _ in range(2):
        c.observe({("buy",1,1001):{},("lot",1,1002):{}},[t],[t],True)
    assert c.counts(True)[8201] == c.counts(True)[8206] == 1
    assert c.counts(True)[8205] == 0
    for k in range(7001,7007):
        name = CATS[CARDS[k]["args"][1]-1]
        tile = dict(t, c=name)
        del tile["q"]
        for _ in range(2):
            c.observe({("lot",1,k):{}}, [tile], [tile], True)
        assert c.categories() == (name,)
        tag = Reveal.recorded(dict(hero=1, complete_reveals=[k], skill_categories=[name]))
        assert Evidence.capture("",[tile],{},(0,0),reveal=tag).reveal.explicit == (name,)
    for k in (2001,14001,15001,16001):
        for _ in range(2):
            c.observe({("buy",1,k):{}}, [t], [t], True)
        assert not c.counts() and not c.categories()
    assert canonical_facts({8105:1,8001:"Z"},[t]) == ((8206,1),)
    assert canonical_facts({8105:2},[t]) == ((8105,2),)
    f = {8201:10,8202:1,8203:2,8204:3,8205:3}
    assert canonical_facts(f,[]) == canonical_facts(f | {8206:1,8001:"Z"},[])


def test_budget():
    s = SimpleNamespace(workers=12, target=1, slow=0, changed=0, bidding=True,
                        last_spike=0, plan=None, adaptive=True, cool_until=0)
    with patch("box_stream.time.monotonic", side_effect=range(1,24)):
        for _ in range(8):
            Stream.latency(s,.095)
        assert s.target == 12
        for _ in range(10):
            Stream.latency(s,.22)
        assert s.target == 1
    p = Price.__new__(Price)
    prev = np.random.default_rng(7).random(90000)
    p.table = {():prev}
    p.memory = 0
    opts = [(0,i,.1) for i in (0,17,32769,70000)]
    p.blocks = [opts]
    ref = np.zeros(100001)
    for _, price, pr in opts:
        n = min(len(ref)-price,len(prev))
        ref[price:price+n] += prev[:n]*pr
    assert np.array_equal(p.extend((0,),100000),ref)


if __name__ == "__main__":
    test_reveals()
    test_budget()
    print("PASS complete reveals, duplicate facts, latency and coefficient parity")
