"""Conditional first-fit completion for holes beyond the empirical S count support."""
from functools import lru_cache
from math import exp, factorial
from random import Random
from valuation.spatial import W, positions, counts_fit

def complete(layout, required, free, reserved, exact, lower, facts, limits, used, n, seed):
    # This branch describes all-S completions only. The ordinary sampler
    # retains non-ordered layouts and all evidence for other grades.
    if not required or lower[4] or exact.get('Z',0) or facts.get(8001)=='Z':return
    fixed_s=[o for o,_ in reserved if layout.items[o[4][0]][0]=='S']
    target=exact.get('S')
    if target is not None:target-=len(fixed_s)
    if 8201 in facts:
        count=facts[8201]-len(reserved)
        if target is not None and target!=count:return
        target=count
    if target is not None and target<1:return
    pool=layout.pool('S')
    # A single unmarked gap with a fitting item also has ordinary samples.
    first=(required&-required).bit_length()-1
    if not fixed_s and target in (None,1) and any(first%W+w<=W and not ((bits<<first)&~free)
            and not (required&~(bits<<first)) for w,h,bits,*_ in pool):return
    if target==1 and not fixed_s:return
    # Smooth the old 0/1-only profiles with the complete earlier boxes.
    # Use the common continuation prior for extra pieces. A Poisson tail
    # tempers the order hypothesis for counts unseen in any whole box.
    history=[row[3] for row in layout.profiles]+list(getattr(layout,'s_counts',()))
    rate=sum(history)/len(history)
    more=layout.continuation()
    total=sum(o[3] for o in pool)
    sizes=tuple(limits)
    known=len(reserved)
    area=facts.get(8104)
    if area is not None:area-=sum(o[0]*o[1] for o in fixed_s)
    budget=5000
    minimum=121
    class Limit(Exception):pass
    @lru_cache(None)
    def visit(mask,k,counts):
        nonlocal budget,minimum
        budget-=1
        if budget<0:raise Limit
        need=mask&required
        cells=free.bit_count()-mask.bit_count()
        if target is not None and (k>target or need.bit_count()>12*(target-k)):return (),0.
        if area is not None and cells+need.bit_count()>area:return (),0.
        if any(c>max(limits[s],default=-1) for c,s in zip(counts,sizes)):return (),0.
        moves=[];mass=0.
        if not need and (target is None or k==target) and (area is None or cells==area):
            if counts_fit(limits,dict(zip(sizes,counts)),0):
                minimum=min(minimum,k)
                mass=1.
                moves.append((None,None,None,mass))
        if not mask or target==k or area==cells:return moves,mass
        # Unconstrained suffixes remain available through the general
        # sampler. Avoid enumerating arbitrary fillings of unused rows.
        if mass and target is None and area is None:return moves,mass
        pos=(need&-need).bit_length()-1
        for o in pool:
            w,h,bits,prior=o[:4]
            if need:
                start=pos
                if start%W+w>W or (bits<<start)&~mask:continue
            else:
                starts=positions(mask,w,h)
                if not starts:continue
                start=(starts&-starts).bit_length()-1
            nxt=(mask^(bits<<start),k+1,tuple(v+(w*h==s) for s,v in zip(sizes,counts)))
            _,prob=visit(*nxt)
            if not prob:continue
            # Once all earlier cells are covered, an extra item would have
            # to appear after the visible ones. Don't pack the suffix by default.
            step=more if target is None else 1.
            if not need and target is None and area is None:step/=known+1
            mass+=prior/total*step*prob
            moves.append((o,start,nxt,mass))
        return moves,mass
    root=(free,0,tuple(used[s] for s in sizes))
    try:
        if not visit(*root)[1]:return
    except Limit:return
    rng=Random(seed)
    paths=[]
    for _ in range(n):
        path=reserved.copy();state=root
        while state:
            moves,mass=visit(*state)
            pick=mass*rng.random()
            o,start,state,_=next(m for m in moves if m[-1]>=pick)
            if o:path.append((o,start))
        paths.append(path)
    # Temper a cover that would require many more S items than observed.
    # Explicit counts/area override the weak history.
    trust=1.
    if target is None and area is None and minimum>max(history):
        cdf=sum(exp(-rate)*rate**j/factorial(j) for j in range(minimum))
        trust=max(0.,1.-min(1.,cdf)**len(history))
    return paths,trust

