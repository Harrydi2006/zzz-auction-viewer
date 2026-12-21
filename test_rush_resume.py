"""A rush changes future decisions, not observations already paid for."""
from copy import deepcopy

from box_stream import Routes, resume_quotes, publish_quotes, signature
from decision.information import quote
from game_rules import PUBLIC, NEWCOMER_RULES, WEALTHY
from decision.opponents import Ledger
from valuation.bank import Bank
from valuation.service import Evidence


def test_transition():
    sig = signature(dict(solver="layout"))
    ids = (8515, 14002, 2103)
    old = (3, ids, (1., .5, .75), 40000, "buy")
    now = (3, ids, (1., .5, 0.), 40000, "buy")
    def batch(x):
        return {k:(5000, "old", dict(pairedDelta=5000, _rushDelta=x,
                    endings=[dict(end=3,probability=.25,delta=round(x)),
                             dict(end=4,probability=.75,delta=6000)])) for k in ids}
    routes = Routes(sig, WEALTHY.name, None)
    routes.reset_menu(old)
    routes.quotes[sig] = [batch(x) for x in (-500,1200,2000,2200)]
    prior = routes.quotes
    routes.reset_menu(None)
    assert not routes.quotes
    routes.reset_menu(now)
    assert routes.resumed[sig] == 4 and prior[sig][0][8515][2]["pairedDelta"] == 5000
    rows = routes.quotes[sig]
    box = {}
    assert not publish_quotes(box,now,rows[:2]) and not box
    prices = publish_quotes(box,now,rows)
    assert all(v[0]==1225 and v[3]==[-500,1200,2000,2200] for v in prices.values())
    assert prices[8515][2]["endings"] == [dict(end=3,probability=1.,delta=1225,batches=4)]
    routes.reset_menu(None)
    routes.reset_menu(now)
    assert len(routes.quotes[sig]) == 4
    for changed in [(2,*now[1:]), (3,ids[::-1],*now[2:]), (*now[:3],0,"buy"),
                    (*now[:4],"lot"), (3,ids,(1.,.5,.1),40000,"buy")]:
        assert not resume_quotes(old,changed,prior)
    routes = Routes(sig, WEALTHY.name, None)
    routes.reset_menu(now)
    assert not routes.quotes


def test_same_draw():
    for rules in (PUBLIC, NEWCOMER_RULES, WEALTHY):
        compare_draws(rules)


def compare_draws(rules):
    bank = Bank(room=rules.name)
    market = Ledger(rules).before('')
    e = Evidence.capture("",[],{},(0,0.))
    ids = (8515,14002,2103,8205,2601)
    old = (2, ids, (1.,.55,.8), 0, "buy")
    new = (2, ids, (1.,0.,0.), 0, "buy")
    def prices(p,menu,seed):
        p.update(_paired=True,_drawSeed=seed,_menuPhase="buy")
        out={}
        for k in ids:
            cap,why=quote(bank,k,p,2,menu[2],0)
            out[k]=(cap,why,p.get("_precision",{}).get(k))
        return out
    before, direct = [], []
    for seed in range(4):
        p=e.estimate(bank,(),market,224,seed=259831+7919*seed)
        before.append(prices(deepcopy(p),old,seed))
        direct.append(prices(p,new,seed))
    projected=resume_quotes(old,new,{0:before})[0]
    a,b=[publish_quotes({},new,rows) for rows in (projected,direct)]
    assert a.keys()==b.keys()==set(ids)
    for k in ids:
        assert a[k][0]==b[k][0] and a[k][3]==b[k][3]
        assert a[k][2]["batchSE"]==b[k][2]["batchSE"]
        assert "_rushDelta" not in a[k][2]


if __name__=="__main__":
    test_transition()
    test_same_draw()
    print("PASS rush carry, immediate policy, cross-fit counts and independent batch errors")
