"""Expected net with learned probabilities and a distribution of reply sizes.

The box posterior is fixed conditional on current clues. A bid informs the
price path, not the hidden settlement. The other path (stop) lets the
rivals continue bidding among themselves. Paid fees are sunk on both paths.
"""
import numpy as np
from game_rules import PUBLIC,WEALTHY,rules_for

def tick_grid(model, observed=0):
    # One terminal tick above the highest supported price, for replies only.
    rules=getattr(model,"rules",PUBLIC)
    limit = model.maxprice
    if rules == WEALTHY and observed and rules.legal_price(observed):
        # Beyond the history, evaluate one real follow-up. Do not speculate
        # about large jumps or promote the terminal sentinel into an offer.
        limit = max(limit, min(rules.minimum(observed), rules.max_bid))
        limit -= (limit-rules.start) % rules.increment
    return np.r_[0,np.arange(rules.start,limit+2*rules.increment,rules.increment)]

def rewards(v,w,price):
    # Exact posterior E[floor((P-V)+/4)] at every legal price. The units
    # may include half coins; prefix sums include the integer remainders.
    ix=np.argsort(v);values=v[ix];weights=w[ix]
    k=np.searchsorted(values,price,side='left')
    return (price//4)*np.r_[0.,weights.cumsum()][k]-np.r_[0.,(weights*np.ceil(values/4.)).cumsum()][k]

def stand_aside(refund,q,kernel):
    # Solve a triangular Bellman equation, with no loop on the same price.
    b=refund*(1-q)
    for i in range(len(b)-2,-1,-1):
        b[i]+=q[i]*np.sum(kernel[i,i+1:]*b[i+1:])
    return b

def ceiling_reply(q, own=None):
    # Row i, column j: P(H > j | H >= i). Holding the same H fixed,
    # bidding j wins exactly the paths that would have stopped by j.
    # Otherwise the next decision is conditioned on H >= j+1.
    n = len(q)
    reply=np.cumprod(np.where(np.triu(np.ones((n,n),bool)),q,1.),axis=1)
    if own is not None and not np.array_equal(q,own):
        # Skipped ticks use rival continuation, only the final offer is ours.
        i,j=np.triu_indices(n,1)
        skipped=np.cumprod(np.where(np.triu(np.ones((n,n),bool),1),q,1.),axis=1)
        reply[i,j]=skipped[i,j-1]*own[j]
    return reply


def learned(post,spent,cash,stage,model,observed=0):
    v=post['v'];w=post['w'];mean=float(v@w)
    price=tick_grid(model,observed)
    n=len(price)
    # Keep the board posterior untouched. A wealthy-room purchase at a
    # low offer selects disproportionately many cheap boxes.
    purchase=model.purchase_values(price,v,w) if hasattr(model,"purchase_values") else np.full(n,mean)
    (prob,F),(other,G)=model.curves(price,stage,mean)
    # Entry is part of winner cost. The no-sale sentinel earns no rebate.
    winner_cost=np.where(price>0,price+rules_for(post).entry,0)
    base=stand_aside(rewards(v,w,winner_cost),other,G)
    paired = rules_for(post)==WEALTHY
    reply = ceiling_reply(other,prob) if paired else prob[None,:]
    after=base.copy();refund=base.copy();winner=np.zeros(n);limit=np.zeros(n,int)
    table={};cap=0
    # A player can choose any legal higher price, including a jump.
    legal=(price[None,:]>price[:,None])&(price[None,:]<=cash)
    legal[:,-1]=False
    if paired:
        # A safe minimum must not become a jump with a negative
        # conditional net just to conserve a call. Test the all-in price.
        cover = np.array([w[v>=j+spent].sum() for j in price])
        net = purchase-price-spent
        safe = np.r_[(cover[1:]>=.8)&(net[1:]>0),False]
        legal[safe] &= (net>0)
    valid=np.flatnonzero(legal.any(1))
    metadata={}
    for remaining in range(1,6):
        scores=(1-reply)*(purchase-price)+reply*(F@after)
        wins=1-reply+reply*(F@winner)
        back=reply*(F@refund)
        if not paired:
            scores,wins,back=[np.broadcast_to(a,legal.shape) for a in (scores,wins,back)]
        path=np.maximum(price,np.max(np.where(F>0,limit[None,:],0),axis=1))
        chosen=np.argmax(np.where(legal,scores,-np.inf),axis=1)
        opt=np.arange(n),chosen
        go=legal.any(1)&(scores[opt]>base+1e-6)
        after=np.where(go,scores[opt],base)
        refund=np.where(go,back[opt],base)
        winner=np.where(go,wins[opt],0.)
        limit=np.where(go,path[chosen],0)
        cap=max(cap,int(limit.max()))
        for i in valid:
            j=chosen[i];bid=int(price[j]);minimum=int(price[i+1])
            gain=scores[i,j]-base[i]
            delta=back[i,j]-base[i]
            if bid not in metadata:metadata[bid]=model.detail(bid,stage,mean)
            table[int(price[i]),remaining]=dict(
                bid=bid if go[i] else None,trial=bid,minimum=minimum,
                minNet=round(scores[i,i+1]-spent),minReply=round(float(reply[i if paired else 0,i+1]),4),
                stop=round(base[i]-spent),follow=round(scores[i,j]-spent),
                marketMean=round(purchase[j]),gain=round(gain),edge=float(gain),pathCap=int(limit[i]),
                jumpGain=max(0,round(scores[i,j]-scores[i,i+1])),win=round(float(wins[i,j]),4),
                reply=round(float(reply[i if paired else 0,j]),4),ifWon=round(purchase[j]-bid-spent),
                stopRebate=round(base[i]),followRebate=round(back[i,j]),
                rebateDelta=round(delta),rebateDriven=bool(go[i] and delta>0 and gain-delta<=0),
                evidence=metadata[bid])
    return dict(cap=cap,policy=table)

