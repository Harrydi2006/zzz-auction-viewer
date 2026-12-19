"""Conditional probability of seeing another round if we do not initiate.
Only completed earlier matches, one observation per at-risk transition.
"""
from pathlib import Path
import json,math
from functools import lru_cache
import numpy as np
PUBLIC=json.loads(Path(__file__).with_name('reach_counts.json').read_text(encoding='utf8'))
from game_rules import PUBLIC as ROOM, VENUES, recorded_venue
LOW=ROOM.name
ROLES=12

def observed(game, rules=ROOM):
    if game.get('end') not in ('round_reset','settle'):return
    stages=game.get('stages',{})
    rounds=game.get('rounds',[])
    if not rounds or any(type(i)!=int or i not in (1,2,3,4) for i in rounds):return
    end=max(rounds)
    opener=(game.get('initiator') or {}).get('seat')
    for r in (2,3):
        if r>end:break
        def first(k):
            return stages.get(f'{r}/'+k,{}).get('first') or {}
        # Avoid late joins and one-frame round-number glitches. Take the
        # earliest roster observable at a decision, never future portraits.
        opening=first('buy') or first('public') or first('lot')
        if not opening:continue
        rivals=opening.get('opponents') or ()
        roles=tuple(k for k in rivals[:3] if type(k)==int and 1<=k<=ROLES)
        if r<end:
            if not any(str(r+1)+'/'+phase in stages for phase in ('buy','public','lot','bid','private','won')):continue
            yield r,1,roles
        else:
            if opener==1:continue # our intervention censors opponent behaviour
            bid=first('bid')
            if not bid and opener not in (2,3,4):continue
            if opener not in (2,3,4):
                # Legacy sessions lack an opener marker. If spending already
                # covers a possible rush, leave the outcome unknown.
                cost=bid.get('spent')
                if type(cost)!=int or not 0<=cost<({2:rules.rush_second,3:rules.rush_third}[r]):continue
            yield r,0,roles

def features(roles):
    # A simultaneous roster is a single observation. A missing portrait
    # is imputed at the room mean. Multiples of a hero are possible.
    return np.bincount(np.asarray(roles,dtype=int),minlength=ROLES+1)[1:].astype(float)

class Continuation:
    def __init__(self):
        self.rows={room:{} for room in PUBLIC}
    def learn(self,game,room=LOW):
        if room not in PUBLIC or not game or not game.get('id'):return
        if recorded_venue(game)!=room:return
        rows=tuple(observed(game, VENUES[room]))
        if rows:self.rows[room].setdefault(game['id'],rows)
    def before(self,key,room=LOW):
        if room not in PUBLIC:raise ValueError('未知场次')
        sample=self.rows[room]
        rows=[e for k in sorted(sample) if k[:15]<key[:15] for e in sample[k]]
        return Rates(room,rows)

class Rates:
    def __init__(self,room,rows):
        self.room=room
        self.params={}
        for r in (2,3):
            c=PUBLIC[room];wins=sum(c.get(str(i),0) for i in range(r+1,5))
            public=wins+c.get(str(r),0)
            w=min(1.,8/max(1,public)) # public exports mix self and opponent openings
            data=[(v,roster) for k,v,roster in rows if k==r]
            n=len(data);survived=sum(v for v,_ in data)
            a=.5+w*wins+survived;b=.5+w*(public-wins)+n-survived
            base=a/(a+b)
            coef=np.zeros(ROLES);center=np.zeros(ROLES)
            # Shrunk log-odds effects (Gaussian prior, posterior mode).
            # The Beta estimate anchors the intercept. One record for each
            # actual opportunity, not three copies of its outcome.
            identified=[(v,features(roster)) for v,roster in data if roster]
            if identified:
                y,X=zip(*identified);X=np.stack(X)
                freq=X.sum(0);center=freq/freq.sum()
                exposure=np.count_nonzero(X,axis=0)
                X=X-X.sum(1,keepdims=True)*center
                X[:,exposure<3]=0
                prior=1/.35**2
                for _ in range(7):
                    p=1/(1+np.exp(-np.log(a/b)-X@coef))
                    precision=X.T@(X*(p*(1-p))[:,None])+prior*np.eye(ROLES)
                    coef+=np.linalg.solve(precision,X.T@(np.array(y)-p)-prior*coef)
            self.params[r]=a,b,base,n,survived,public,coef,center,(exposure if identified else np.zeros(ROLES))
    @lru_cache(48)
    def predict(self,roster=()):
        known=tuple(k for k in roster[:3] if type(k)==int and 1<=k<=ROLES)
        result={}
        for r in (2,3):
            a,b,base,n,survived,public,coef,center,exposure=self.params[r]
            visible=tuple(i for i in known if exposure[i-1]>=3)
            offset=float((features(visible)-len(visible)*center)@coef)
            p=1/(1+math.exp(-math.log(a/b)-offset))
            result[r]=dict(p=p,base=base,n=n,success=survived,public=public)
        return result

def path(value):
    # R1 has no early-final choice in this ruleset. Accept scalar input
    # for legacy callers and the explicit what-if overrides.
    if value is None:
        return DEFAULT_PATH
    return (1.,float(value),float(value)) if np.isscalar(value) else tuple(value)

def describe(rates,roster,manual=None):
    d=rates.predict(tuple(roster))
    p=path(manual) if manual is not None else (1.,d[2]['p'],d[3]['p'])
    return p,dict(room=rates.room,auto=manual is None,opponents=list(roster),
        p23=p[1],p34=p[2],both=p[1]*p[2],r2=d[2],r3=d[3])

DEFAULT_PATH=describe(Rates(LOW,[]),())[0]
