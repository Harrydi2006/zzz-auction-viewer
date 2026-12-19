"""Batch evaluation of bidding policies under a common observable market.

Generate policies on a range of beliefs with the same Bellman transitions
as live bidding. Forward propagate the probability of each possible ending.
Actual values score a policy; they cannot select it on a held-out box.
"""
import numpy as np
from decision.market_policy import tick_grid, ceiling_reply
from game_rules import rules_for, WEALTHY

def policies(post,stage,cash=None,opening='open',shock=0.):
    market=post['opponents']
    mean=float(post['v']@post['w'])
    prices=tick_grid(market)
    cash=prices[-1] if cash is None else cash
    (q,F),(r,G)=market.curves(prices,stage,mean,shock)
    # A stopped bidder may still get a rebate after further rival bids.
    n=len(prices)
    stop=np.diag(1-r)
    for i in range(n-2,-1,-1):
        stop[i]+=r[i]*(G[i,i+1:]@stop[i+1:])
    # A common policy basis lets independent batches share sufficient
    # statistics without matching rows by a batch-specific mean.
    beliefs=prices if post.get("_paired") and rules_for(post)==WEALTHY else np.unique(np.r_[prices,round(mean)])
    b=len(beliefs);idx=np.arange(b)
    baseline=(np.maximum(0,prices[None,:]+rules_for(post).entry-beliefs[:,None])//4)@stop.T
    previous=baseline
    last=4 if opening=='self' else 5
    paired = rules_for(post)==WEALTHY
    reply = ceiling_reply(r,q) if paired else None
    strategies=[]
    for _ in range(last):
        if paired:
            # Share the live conditional ceiling law with clue valuation.
            legal=(prices[None,:]>prices[:,None]) & (prices[None,:]<=cash)
            legal[:,-1]=False
            scores=((1-reply)*(beliefs[:,None,None]-prices)
                    +reply*(previous@F.T)[:,None,:])
            scores[:,~legal]=-np.inf
            best=scores.max(2)
            strategies.append(np.where(best>baseline+1.e-6,scores.argmax(2),-1))
            previous=np.maximum(baseline,best)
            continue
        offer=(1-q)*(beliefs[:,None]-prices)+q*(previous@F.T)
        offer[:,(prices>cash)|(prices==0)]=-np.inf
        offer[:,-1]=-np.inf
        # Suffix argmax, preferring the smaller of equally valuable offers.
        best=np.maximum.accumulate(offer[:,::-1],axis=1)[:,::-1]
        ties=np.where(offer==best,np.arange(n),n)
        choices=np.minimum.accumulate(ties[:,::-1],axis=1)[:,::-1]
        act=np.full((b,n),-1,int)
        act[:,:-1]=np.where(best[:,1:]>baseline[:,:-1]+1.e-6,choices[:,1:],-1)
        previous=baseline.copy()
        previous[:,:-1]=np.maximum(previous[:,:-1],best[:,1:])
        strategies.append(act)
    # First column is "no opening yet"; a forced self opening spends an
    # attempt and always starts at START, even for a pessimistic belief.
    active=np.zeros((b,n));won=np.zeros_like(active);passed=np.zeros_like(active)
    if opening=='self':
        won[:,1]=1-q[1]
        active[:]=q[1]*F[1]
    else:active[:,int(opening=='rival')]=1.
    for act in reversed(strategies):
        passed+=np.where(act<0,active,0)
        chosen=np.where(act>=0,act,0)
        offers=np.bincount((idx[:,None]*n+chosen).ravel(),weights=active.ravel(),
                           minlength=b*n).reshape(b,n)
        offers[:,0]=0
        if paired:
            probability=reply[np.arange(n),chosen]
            contested=np.bincount((idx[:,None]*n+chosen).ravel(),
                weights=(active*probability).ravel(),minlength=b*n).reshape(b,n)
            contested[:,0]=0
            won+=offers-contested
            active=contested@F
        else:
            won+=offers*(1-q)
            active=(offers*q)@F
    lost=(passed+active)@stop
    return prices,beliefs,won,lost,active.sum(1)

def opportunity(post,stage):
    """Expected net for each candidate strategy and hidden box, pre-fees."""
    cache=post.setdefault('_opportunity',{})
    if stage not in cache:
        prices,beliefs,won,lost,_=policies(post,stage,opening='rival' if stage<4 else 'open')
        # Remove strategies with identical win/lose paths before evaluation.
        _,ix,inv=np.unique(np.c_[won,lost],axis=0,return_index=True,return_inverse=True)
        if post.get("_paired"):
            post.setdefault("_policyRows",{})[stage]=inv.ravel()
        v=post['v'];w=post['w']
        revenue=won[ix].sum(1)[:,None]*v-(won[ix]@prices)[:,None]
        rebate=np.maximum(0,prices[:,None]+rules_for(post).entry-v)//4
        cache[stage]=(revenue+lost[ix]@rebate)*w
    return cache[stage]

def rollout(post,stage,cash,opening,shock,estimate,truth,paid):
    prices,beliefs,won,lost,exhausted=policies(post,stage,cash,opening,shock)
    k=np.searchsorted((beliefs[1:]+beliefs[:-1])*.5,estimate)
    win=won[k];lose=lost[k]
    income=truth[:,None]-prices
    refund=np.maximum(0,rules_for(post).entry-income)//4
    net=np.sum(win*income+lose*refund,axis=1)-paid
    loss=np.sum(win*(income<paid)+lose*(refund<paid),axis=1)
    return net,win.sum(1),loss,(win+lose)@prices,exhausted[k]

