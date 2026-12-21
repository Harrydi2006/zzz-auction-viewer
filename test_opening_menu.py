"""Paired hand parity and stable early choices on the original card slots."""
from types import SimpleNamespace
import numpy as np
from alerts import Tracker
from decision.menu import MenuAdvice
from decision.random_clues import joint_categories
from hud import paint


def original_hands(live, seed, draw):
    rng = np.random.default_rng(seed)
    count = live.sum(1)
    k = min(int(count.max()), draw)
    repeats = 2*max(4,(int(count.max())+k-1)//k)
    col = np.arange(len(live))[:,None,None]
    offsets = count[:, None, None] * np.arange(repeats)[None, :, None] // repeats
    rank = (offsets + np.arange(k)) % np.maximum(1, count[:, None, None])
    orders = [np.where(live,rng.random(live.shape),2.).argsort(axis=1) for _ in range(2)]
    return np.concatenate([orders[i][col,rank[:,i::2]] for i in range(2)], axis=1)


def test_hands():
    # A 896-layout, twelve-variant opening used to miss the 8 MiB cache.
    n=896*12
    rng=np.random.default_rng(71)
    live=rng.random((n,53))>.18
    live[0]=True
    live[1]=False
    post=dict(w=np.ones(n)/n,v=np.arange(n)+1000000,source=SimpleNamespace(),ess=n,
              _paired=True,_drawSeed=3000001,_ceiling_payoffs={1:True})
    signal=rng.integers(0,5,live.shape)
    utility=rng.random((2,n))
    def run(draw):
        result=joint_categories(post,live,None,draw,np.arange(n)%3,utility,
                                np.arange(n)//12%4,signal=signal)
        saved=post["_hand_indices"]
        assert saved[1].nbytes<2**21
        assert np.array_equal(saved[1],original_hands(live,post["_drawSeed"],draw))
        return saved,result
    a,first=run(4)
    b,second=run(4)
    assert first==second and a is b
    c,_=run(3)
    assert c[4] is a[4]
    live[1,0]=True
    d,_=run(3)
    assert d[4] is not c[4]
    post["_drawSeed"]+=1
    e,_=run(3)
    assert e[4] is not d[4]


def test_options():
    adv=MenuAdvice()
    def run(n, rev=False, seconds=18, evidence="a", price=6000, phase="buy"):
        values=[21000,20000]
        if rev:values.reverse()
        cards=[dict(slot=i,name=str(i),fee=price,gain=0,batchCaps=[v-4000,v+4000]*(n//2))
               for i,v in zip((1,3),values)]
        cards.insert(1,dict(name="2",slot=2,fee=price,gain=None,dominated=True))
        return adv.apply(dict(mode="read",match=1,phase=phase,round=1,
                              cards=cards,menuSeconds=seconds),evidence,1)
    assert not run(6).get("buyOptions")
    assert not run(6).get("buyOptions")
    view=run(8,True)
    assert view["buyOptions"]==[1,3] and "slot" not in view
    assert run(10)["title"]==view["title"]
    for expanded in (False,True):
        paint(view,1,expanded=expanded)
    sound=Tracker()
    assert sound.observe(view,1,True)=="buy"
    final=run(12,True,4)
    assert final["slot"]==3 and not sound.observe(final,2,True)
    assert not run(12,seconds=0).get("buyOptions")
    run(6)
    assert not run(8,evidence="b").get("buyOptions")
    assert not run(10,evidence="b",price=19500).get("buyOptions")
    assert not run(10,phase="lot").get("buyOptions")


if __name__=="__main__":
    test_hands()
    test_options()
    print("PASS exact opening draws, independent confirmation, slots and single cue")
