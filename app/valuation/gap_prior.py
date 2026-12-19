"""Second-round packing proposal under the row-major first-fit hypothesis."""
from functools import lru_cache
from valuation.spatial import scan_gap, positions, W

def propose(layout,tiles,closed,facts,free,exact,lower,limits,used,law,reserved,n):
    # Apply only to a complete C+B board and a measured A area. Other anchors,
    # incomplete outlines, and additional known rare items use the general solver.
    if (closed!=frozenset('CB') or 8103 not in facts or
        any(t.get('region') or not t.get('w') or t.get('q') not in ('C','B') for t in tiles)):
        return []
    gap=scan_gap(tiles)
    if not gap or not gap[2]:return []
    required=gap[2];a_cells=int(facts[8103])
    if a_cells<0 or a_cells>free.bit_count() or lower[4] or exact.get('Z',0):return []
    # Compete with the ordinary sampler. Never change the rate of S by
    # repeatedly counting the same price siblings as independent evidence.
    from random import Random
    rng=Random(27021)
    options=[]
    for g in ('A','S'):
        pool=layout.pool(g)
        norm=sum(o[3] for o in pool)
        options.append([(o,o[3]/norm) for o in pool])
    areas=tuple(sorted(limits))
    choices={}
    capacity=free.bit_count()-a_cells
    total=int(facts[8201])-len(tiles) if 8201 in facts else None
    rows,mass=law.table(2,0,total)
    for (_,_,na,ns,nz),wt in zip(rows.tolist(),mass):
        if nz or ns>capacity or required.bit_count()>a_cells+12*ns:continue
        choices[na,ns]=wt
    # Cache a probability tree rather than enumerate every ordered list.
    class TooLarge(Exception):pass
    budget=5500
    @lru_cache(None)
    def visit(mask,a,na,ns,counts):
        nonlocal budget
        budget-=1
        if budget<0:raise TooLarge
        need=mask&required
        if not na<=a<=9*na or a+ns>mask.bit_count() or need.bit_count()>a+12*ns:return (),0.
        if any(not any(count<=lim<=count+na+ns for lim in limits[sz]) for sz,count in zip(areas,counts)):
            return (),0.
        if not na+ns:return (),float(not need and a==0)
        moves=[];total=0.
        first=need & -need
        for g,count in enumerate((na,ns)):
            if not count:continue
            for o,prior in options[g]:
                w,h,bits=o[:3];size=w*h
                if not g and size>a:continue
                if first:
                    pos=first.bit_length()-1
                    if pos%W+w>W:continue
                else:
                    starts=positions(mask,w,h)
                    if not starts:continue
                    pos=(starts&-starts).bit_length()-1
                rectangle=bits<<pos
                if mask&rectangle!=rectangle:continue
                next_counts=tuple(k+int(z==size) for z,k in zip(areas,counts))
                nxt=(mask^rectangle,a-(0 if g else size),na-(g==0),ns-(g==1),next_counts)
                _,mass=visit(*nxt)
                if not mass:continue
                total+=mass*prior*count/(na+ns)
                moves.append((total,(o,pos),nxt))
        return moves,total
    roots=[];weights=[];out=[]
    try:
        for (na,ns),prior in sorted(choices.items(),key=lambda item:-item[1]):
            root=(free,a_cells,na,ns,tuple(used[z] for z in areas))
            try:_,prob=visit(*root)
            except TooLarge:break
            if prob:roots.append(root);weights.append(prior*prob)
        if not roots:return []
        for state in rng.choices(roots,weights=weights,k=n):
            path=reserved[:]
            while state[2]+state[3]:
                moves,mass=visit(*state)
                point=rng.random()*mass
                _,item,state=next(m for m in moves if m[0]>=point)
                path.append(item)
            out.append((path,120-state[0].bit_count()))
        return out
    except TooLarge:return []
    finally:visit.cache_clear()
