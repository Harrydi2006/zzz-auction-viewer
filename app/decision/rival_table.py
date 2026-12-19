"""Settlement-only four-seat scenarios. No action or settlement feeds its own model."""
import numpy as np
from game_rules import CARDS,ITEMS,REVEAL_FIELDS,WEALTHY as W
from valuation.bank import Bank


def contest(caps, opener, start, jumps):
    """Each seat follows an empirical limit, at most five offers, no self-raises."""
    n=len(caps)
    idx=np.arange(n)
    leader=np.full(n,opener,int)
    top=np.full(n,W.start if opener>=0 else 0,int)
    left=np.full((n,4),5,int)
    if opener>=0:
        left[:,opener]-=1
    cursor=np.full(n,(opener+1)%4) if opener>=0 else start
    for turn in range(20):
        minimum=np.where(top,top+W.increment,W.start)
        ready=(left>0)&(np.arange(4)!=leader[:,None])&(caps>=minimum[:,None])
        live=ready.any(1)
        if not live.any():
            break
        seat=np.where(ready,(np.arange(4)-cursor[:,None])%4,4).argmin(1)
        extra=np.where((seat!=0)&(top>0),jumps[:,turn],0)
        price=np.minimum(minimum+extra*W.increment,caps[idx,seat])
        left[idx[live],seat[live]]-=1
        leader[live]=seat[live]
        top[live]=price[live]
        cursor=(seat+1)%4
    return top,leader,left


def signal(bank,k,rng):
    """Only fields disclosed to this seat. No own private evidence."""
    card=CARDS[k]
    family=card["f"]
    if family==8:
        return bank.signal(k)
    live=bank.v>0
    if family in (2,14,15,16,5):
        op,draw=card["args"][:2]
        if family in (14,15,16):
            by={14:bank.q,15:bank.a,16:bank.v}[family]
            live &= by==by.max(1)[:,None]
        if family==5:
            avail=np.stack([(bank.c==i).any(1) for i in range(1,7)],axis=1)
            categories=np.where(avail,rng.random(avail.shape),2.).argsort(1)[:,:draw]+1
            live &= (bank.c[:,:,None]==categories[:,None,:]).any(2)
        else:
            rank=np.where(live,rng.random(live.shape),2.).argsort(1).argsort(1)
            live &= rank<draw
        fields=REVEAL_FIELDS[op]
        if "p" in fields:
            return (live*bank.v).sum(1)
        feature=np.zeros_like(bank.q)
        for field in fields:
            feature=feature*16+{"s":bank.a,"c":bank.c,"q":bank.q}[field]
        return (live*feature).sum(1)
    if family==7:
        return (bank.a*(bank.c==card["args"][1])).sum(1)
    return bank.signal(k)


def beliefs(bank,cards,rng):
    # Leave each historical box out of its own signal-to-gross regression.
    v=bank.total.astype(float)
    prior=(v.sum()-v)/(len(v)-1)
    effects=[]
    for k in cards:
        x=signal(bank,k,rng)
        cuts=np.unique(np.quantile(x,[.2,.4,.6,.8]))
        key=np.searchsorted(cuts,x)
        mass=np.bincount(key)[key]-1
        sums=np.bincount(key,weights=v)[key]-v
        effects.append((sums-mass*prior)/(mass+4))
    return prior if not effects else np.maximum(0,prior+sum(effects)/np.sqrt(len(effects)))


def simulate(game,history):
    """Use the roster and confirmed card types available before the first bid."""
    if game.get("venue")!=W.name or not history:
        return
    stage=max(game.get("rounds") or [0])
    snap=game.get("stages",{}).get(f"{stage}/bid",{}).get("first")
    if not snap or not snap.get("cap") or stage not in (2,3,4):
        return
    earlier=[v for k,v in sorted(history.items()) if k[:15]<game["id"][:15]]
    boxes=[ids for ids,_ in earlier if ids]
    events=[b for _,events in earlier for b in events]
    if len(boxes)<8 or not events:
        return dict(status="insufficient_history",boxes=len(boxes))
    ids=np.full((len(boxes),max(map(len,boxes))),len(ITEMS),int)
    for i,row in enumerate(boxes):
        ids[i,:len(row)]=row
    bank=Bank(ids,room=W.name)
    rng=np.random.default_rng(108)
    # Sample earlier observed maxima, never the current winning bid or truth.
    # They are lower-bound proxies; stress-test one tick on either side.
    n=2048
    sample=rng.integers(len(boxes),size=n)
    caps=np.zeros((n,4),int)
    caps[:,0]=snap["cap"]
    public=[]
    for rd in range(1,stage+1):
        s=game["stages"].get(f"{rd}/public",{}).get("last",{})
        if s and s.get("t",float("inf"))<=snap["t"]:
            public.extend(c["id"] for c in s.get("offers",[]) if c.get("given") and c.get("id") in CARDS)
    report={}
    for seat in (2,3,4):
        awards=[a["cardId"] for a in game.get("lotAwards",[]) if a.get("seat")==seat
                and a.get("status")=="observed_zero" and a.get("confirmedAt",float("inf"))<=snap["t"]
                and a.get("cardId") in CARDS]
        heroes={s["opponents"][seat-2] for entry in game["stages"].values()
                for s in entry.values() if isinstance(s,dict) and s.get("t",float("inf"))<=snap["t"]
                and len(s.get("opponents") or ())>=seat-1 and s["opponents"][seat-2]}
        hero=next(iter(heroes)) if len(heroes)==1 else None
        estimate=beliefs(bank,public+awards,rng)
        weights=np.array([(2 if b[1]==stage else 1)*(1+int(bool(hero) and hero==b[2])) for b in events],float)
        donor=rng.choice(len(events),size=n,p=weights/weights.sum())
        anchor=np.array([b[0] for b in events])[donor]
        limit=anchor+estimate[sample]-estimate.mean()
        caps[:,seat-1]=W.start+np.maximum(0,np.floor((limit-W.start)/W.increment)).astype(int)*W.increment
        report[seat]=dict(hero=hero,wonClues=awards,beliefP10P50P90=np.rint(
            np.quantile(estimate,[.1,.5,.9])).astype(int).tolist())
    jumps=rng.choice([e[3] for e in events],size=(n,20))
    starter=rng.integers(4,size=n)
    seat=(game.get("initiator") or {}).get("seat")
    opener=seat-1 if seat in (1,2,3,4) and stage<4 else -1
    scenarios=[]
    for shift in (-1,0,1):
        test=caps.copy()
        test[:,1:]=np.clip(test[:,1:]+shift*W.increment,W.start,99600000)
        price,winner,_=contest(test,opener,starter,jumps)
        scenarios.append(dict(ticks=shift,winRate=round(float((winner==0).mean()),4),
                              meanPrice=round(float(price.mean()))))
    return dict(status="scenario",boxes=len(boxes),seatMaxima=len(events),stage=stage,
                public=public,seats=report,scenarios=scenarios,ownCap=snap["cap"])


def learn(game):
    from learning_gate import assess
    slots,a=assess(game)
    ids=None
    if a["status"]=="accepted" and slots and all(len(s)==1 for s in slots):
        ids=tuple(next(iter(s)) for s in slots)
    events=[]
    for seat in (2,3,4):
        bids=[b for b in game.get("bidHistory",[]) if b.get("seat")==seat and not b.get("own")
              and b.get("seatStatus")=="repeated" and b.get("stage") in (2,3,4)
              and type(b.get("price"))==int and b["price"]>0 and W.legal_price(b["price"])]
        if bids:
            b=max(bids,key=lambda b:b["price"])
            jump=b.get("jump") or W.increment
            events.append((b["price"],b["stage"],b.get("hero"),max(0,jump//W.increment-1)))
    return ids,tuple(events)
