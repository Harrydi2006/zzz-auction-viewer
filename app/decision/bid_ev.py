"""Risk-neutral finite-horizon public-room planner. No live outcome is used.

H is the maximum effective rival ceiling. Absent our next bid, the other
three seats may already clear at C, with C<=H. An accepted reply raises
the lower bound on the clearing price. Only the *incremental* rebate counts.
"""
from functools import lru_cache
import numpy as np
from game_rules import WEALTHY, rules_for, MAX_BID_READING, START,STEP
from decision.market import MARKET,willingness,WIDTH

# Scenario assumptions, not observed frequencies. Eligible rivals can still
# time out or run out of attempts. Their price ceilings already model refusal.
REPLY_IF_ABLE=.95
@lru_cache(maxsize=5)
def rivals(stage):
    rng=np.random.default_rng(185330)
    size=384
    # Common room budgets with independent seats, additional headroom
    # beyond a closing price, and a continuum of absolute spending limits.
    ref=np.resize(MARKET,size)
    base=ref[:,None]-STEP*rng.integers(0,6,(size,3))
    base[:,0]=ref+rng.uniform(0,2*STEP,size)
    base=base+rng.normal(0,.68*WIDTH,base.shape)
    attention=rng.uniform(.2,.65,(size,3))
    attention[::4]=0.
    attention=np.minimum(1.,attention*(1.+.33*max(0,stage-2)))
    error=rng.normal(0,52000,base.shape)
    return base,attention,error

from valuation.posterior import compress

def scenarios(post,stage):
    value=compress(post['v'],post['w'])
    base,attention,error=rivals(stage)
    # A hypothetical opponent gets a plausible estimate, not this row's
    # hidden settlement. With no validated price -> residual calibration,
    # cross every sampled bidding path with every possible box value. A
    # high bid can change reply odds and refunds but cannot reprice the box.
    proxy=np.random.default_rng(91103).permutation(np.resize(value,len(base)))
    estimates=proxy[None,:,None]+error
    rival=np.maximum(START,willingness(base,float(value.mean()),estimates,stage,attention))
    # Independent long tail. Varying the unseen expensive item cannot
    # increase this seat's spending. Randomness shared across price bins.
    tail=np.arange(0,len(base),32)
    rival[:,tail,0]=np.linspace(360000,1040000,len(tail))
    rival=(rival//STEP)*STEP
    rival.sort(axis=2)
    ceiling=rival[:,:,2]
    clear=np.minimum(ceiling,rival[:,:,1]+STEP)
    return (np.repeat(value,len(base)),np.tile(ceiling[0].astype(int),len(value)),
            np.tile(clear[0],len(value)))

def contract(values,limits,clear,spent,cash,*,reply=REPLY_IF_ABLE,price_effect=False,divisor=4,rival_fees=0):
    """Decision table under the one-step rival response model.

    After an observed price i only scenarios H>=i remain. An offer j wins
    if H<=j or eligible opponents fail to act. A counterbid reaches j+step.
    B_i=sum_{H>=i} rebate(max(i,C),V). With no calls left F_0(i)=B_i.
    F_t(i)=max(B_i,max_j[sum_{our wins}(V-j)+reply*F_{t-1}(j+step)]).
    Use unconditional sums for recursion. Divide only for displayed EVs.
    """
    values=np.asarray(values,dtype=float)
    limits=np.asarray(limits,dtype=int)
    clear=np.asarray(clear,dtype=float)
    if not (0<=reply<=1 and divisor>0 and len(values)==len(limits)==len(clear) and len(values)):
        raise ValueError('无效的竞价情景')
    # Going past the highest rival limit by more than a step always costs
    # more for the same purchase. Fees already paid never affect this bound.
    bound=int(min(cash,int(limits.max())+STEP,MAX_BID_READING)//STEP)*STEP
    if bound<START:return dict(cap=0,policy={})
    prices=np.r_[0,np.arange(START,bound+1,STEP)]
    n=len(prices)
    which=np.searchsorted(prices,limits)
    mass=np.bincount(which,minlength=n+1).astype(float)
    value=np.bincount(which,weights=values,minlength=n+1)
    def tail(x):return np.cumsum(x[::-1])[::-1]
    alive=tail(mass);total=tail(value)
    # Baseline already includes bids the other players would make unaided.
    # Even with no calls left, a higher last observed quote changes rebate.
    refunds=np.zeros(n+1)
    for i,h in enumerate(np.r_[prices,bound+STEP]):
        m=limits>=h
        if m.any():
            refunds[i]=(np.maximum(0,np.maximum(h,clear[m])+rival_fees-values[m])//divisor).sum()
    # A single exceptionally large bid is weak evidence of another one.
    # Cap the *conditional* response after reaching i, rather than applying
    # the whole marginal chance of reaching j a second time. Constant
    # reply remains available for exact small-game comparisons.
    rate=np.full((n,n),float(reply))
    if price_effect:
        premium=np.maximum(0.,prices+STEP-np.quantile(MARKET,.75))/WIDTH
        upper=reply/(1+premium**2)
        rate=np.minimum(rate,upper[None,:]*alive[:n,None]/np.maximum(1.,alive[None,1:]))
        # Sparse upper ticks often contain only an isolated overbidder.
        # For the same jump size do not extrapolate an increasing reply
        # chance from their presence alone. The opening tick is special.
        i,j=np.triu_indices(n,1)
        keep=i>0;i=i[keep];j=j[keep]
        band=np.ones((n,n))
        band[j-i,i]=rate[i,j]*alive[j+1]/np.maximum(1.,alive[i])
        smooth=np.minimum.accumulate(band,axis=1)
        rate[i,j]=np.minimum(rate[i,j],smooth[j-i,i]*alive[i]/np.maximum(1.,alive[j+1]))
    eligible=alive[None,1:]*rate
    win_mass=alive[:n,None]-eligible
    win_value=total[:n,None]-rate*total[None,1:]
    win_payoff=win_value-win_mass*prices[None,:]
    win_payoff[~np.triu(np.ones((n,n),bool),k=1)]=-np.inf
    # Future states also track expected compensation, purchase probability,
    # and the highest quote reachable along this policy's own reply path.
    after=refunds.copy();refund_after=refunds.copy()
    win_count=np.zeros(n+1);path=np.zeros(n+1,int)
    idx=np.arange(n);decisions={};cap=0
    for attempts in range(1,6):
        score=win_payoff+rate*after[None,1:]
        chosen=score.argmax(axis=1)
        best=score[idx,chosen]
        go=(best>refunds[:n]+1.e-6)&(alive[:n]>0)
        probability=win_mass[idx,chosen]+rate[idx,chosen]*win_count[chosen+1]
        returns=rate[idx,chosen]*refund_after[chosen+1]
        ceiling=np.maximum(prices[chosen],np.where(eligible[idx,chosen]>0,path[chosen+1],0))
        after[:n]=np.where(go,best,refunds[:n])
        refund_after[:n]=np.where(go,returns,refunds[:n])
        win_count[:n]=np.where(go,probability,0.)
        path[:n]=np.where(go,ceiling,0)
        cap=max(cap,int(path.max()))
        for i in np.flatnonzero((alive[:n]>0)&(prices<bound)):
            j=chosen[i];den=alive[i]
            baseline=refunds[i]/den-spent
            net=best[i]/den-spent
            gain=net-baseline
            beat=eligible[i,j]/den
            win=win_mass[i,j]
            immediate=win_payoff[i,j]/win-spent if win>1.e-8 else None
            rebate_delta=(returns[i]-refunds[i])/den
            minimum=int(prices[i+1])
            offer=int(prices[j])
            # Keep positive sub-coin advantages in the policy; round only UI.
            decisions[int(prices[i]),attempts]=dict(
                bid=offer if go[i] else None,trial=offer,minimum=minimum,minNet=round(score[i,i+1]/den-spent),
                minReply=round(float(eligible[i,i+1]/den),4),marketMean=round(total[i]/den),stop=round(baseline),follow=round(net),gain=round(gain),
                edge=float(gain),pathCap=int(path[i]),jumpGain=max(0,round((best[i]-score[i,i+1])/den)),
                win=round(float(probability[i]/den),4),reply=round(float(beat),4),
                ifWon=round(immediate) if immediate is not None else None,
                stopRebate=round(refunds[i]/den),followRebate=round(returns[i]/den),
                rebateDelta=round(rebate_delta),rebateDriven=bool(go[i] and rebate_delta>0 and gain-rebate_delta<=0))
    return dict(cap=cap,policy=decisions)

def auction(post,spent,cash,stage,*,incomplete=False,observed=0):
    # Incomplete grades stay open in inference. Do not penalize variance
    # again here. A changed clue or grade closure creates a new posterior.
    rules = rules_for(post)
    if rules.entry and post.get("opponents") is None:
        from decision.opponents import Ledger
        post["opponents"] = Ledger(rules).before("")
    cache=post.setdefault('_auction',{})
    model=post.get('opponents')
    extend = observed if (rules == WEALTHY and observed and rules.legal_price(observed)
                          and observed >= model.maxprice) else 0
    key=(int(spent),int(cash),int(stage),bool(incomplete),model,extend)
    if key not in cache:
        if model is None:
            draws=scenarios(post,stage)
            result=contract(*draws,spent,cash,price_effect=True)
        else:
            from decision.market_policy import learned
            result=learned(post,spent,cash,stage,model,extend)
        board=round(float(post['v']@post['w']))
        # Log a percentile *before* fees, separately from probability
        # of recovering our expenses at this price.
        v,w=post['v'],post['w']
        rank={j:round(float(w[v<=j].sum()),5) for j in {d['trial'] for d in result['policy'].values()}}
        for d in result['policy'].values():
            d.update(boardMean=board,priceRank=rank[d['trial']])
        if len(cache)>=4:cache.clear()
        cache[key]=result
    return cache[key]

