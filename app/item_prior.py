"""Online room statistics. A draw is a whole box, not a captured frame."""
from valuation.venue import venue_data
from game_rules import VENUES
from stock import ROOMS,LOW
from learning_gate import assess
from item_fingerprint import ITEMS,NAMES
from game_rules import CURRENT_FROM,current_match
from pathlib import Path
from functools import lru_cache
import numpy as np,json
P=Path(__file__).parent
BASE=json.loads((P/'initial_stock.json').read_text(encoding='utf8'))
if BASE['catalog']!=NAMES:raise ValueError('先验图鉴版本不匹配')
FITTED=json.loads((P.parent/"trained/priors.json").read_text(encoding="utf8"))["rooms"]
GRADES='CBASZ'
G=np.array([GRADES.index(t[0])for t in ITEMS])
DIR=8.
@lru_cache(3)
def reference(room):
    profiles=np.array(BASE['profiles'][room])
    freq=np.array(json.loads((P/'facts.json').read_text(encoding='utf8'))['weights'],float)
    price=np.array([t[4]for t in ITEMS],float)
    freq=np.sqrt(np.maximum(freq,1.e-4))*price**-.55
    if room in VENUES:
        freq=venue_data(room)[1]
    per_grade=freq/np.bincount(G,weights=freq)[G]
    mu=profiles.mean(0)[G]*per_grade
    chance=(1-(1-per_grade)**profiles[:,G]).mean(0)
    # Novel catalogue items and unobserved grades retain some support.
    return freq,per_grade,np.maximum(mu,.0001),np.clip(chance,.0001,.9999)

class Ledger:
    def __init__(self):
        self.data={}
        self.reviews={}
    def learn(self,x):
        key=x.get('id')
        if not key or key in self.data or not current_match(x):return
        slots,review=assess(x)
        self.reviews[key]=review
        if slots:
            excluded=frozenset(i for i,f in enumerate(review['fields']) if not f['price'])
            self.data[key]=(x['stock']['room'],slots,excluded)
    def before(self,key,room=LOW):
        if room not in ROOMS.values():raise ValueError('未知场次')
        games=[x['slots'] for x in BASE['games'] if x['room']==room and x.get('day','')>=CURRENT_FROM]
        public=len(games)
        masked={}
        for k,(r,slots,blocked) in list(self.data.items()):
            if k[:15]>=key[:15] or r!=room:continue
            if blocked:masked[len(games)]=blocked
            games.append(slots)
        return Prior(room,games,public,masked)

class Prior:
    def __init__(self,room,games,public,masked):
        self.room=room;self.n=len(games);self.public=public
        # Only grade-unambiguous complete inventories, once per earlier game.
        self.s_counts=tuple(sum(ITEMS[ids[0]][0]=='S' for ids in slots)
            for slots in games if all(ids and len({ITEMS[i][0] for i in ids})==1 for ids in slots))
        # Public boxes already appear in the venue profiles. Only append
        # earlier complete, unambiguous local boxes once per match.
        self.local_counts=tuple(tuple(sum(ITEMS[ids[0]][0]==g for ids in slots) for g in GRADES)
            for slots in games[public:] if slots and
            all(ids and len({ITEMS[i][0] for i in ids})==1 for ids in slots))
        freq,per_grade,mu,p0=reference(room)
        size=len(ITEMS)
        copies=np.zeros(size);certain=np.zeros(size,int);possible=np.zeros(size,int);boxes=np.zeros(size);seen=np.zeros(size,int)
        missing=np.zeros(size,int)
        seed=FITTED[room].get('stock')
        if seed and not public:
            self.public=seed['n']
            self.n+=self.public
            self.s_counts=tuple(seed['s'])+self.s_counts
            for target,key in [(copies,"copies"),(boxes,"boxes"),(certain,"yes"),(possible,"maybe"),(seen,"seen")]:
                target[:]=seed[key]
        for index,items in enumerate(games):
            blocked=masked.get(index,())
            if blocked:
                # Missing is not absence. Do not take negative evidence
                # about catalogue identities compatible with a blocked slot.
                shapes={(ITEMS[items[i][0]][0],*ITEMS[items[i][0]][2:4]) for i in blocked}
                unknown={i for i,(g,c,w,h,v) in enumerate(ITEMS) if (g,w,h) in shapes}
            hit=set();any_id=set();miss={}
            for pos,ids in enumerate(items):
                if pos in blocked:continue
                any_id.update(ids)
                if len(ids)==1:
                    hit.add(ids[0]);seen[ids[0]]+=1;copies[ids[0]]+=1
                else:
                    # Exchangeable alternatives with indistinguishable prices.
                    for i in ids:
                        copies[i]+=1/len(ids)
                        miss[i]=miss.get(i,1.)*(1-1/len(ids))
            if blocked:missing[list(unknown-any_id)]+=1
            for i in any_id:
                possible[i]+=1
                certain[i]+=int(i in hit)
                boxes[i]+=1. if i in hit else 1.-miss[i]
        self.positive=certain;self.possible=possible;self.seen=seen
        self.p=(DIR*p0+boxes)/(DIR+self.n-missing)
        self.bounds=np.array([(DIR*p0+k)/(DIR+self.n-missing) for k in (certain,possible)])
        self.partial=np.zeros(size,dtype=int)  # Backwards-compatible report field.
        # P(at least one) * E(copies | present). This matters for duplicates.
        conditional=(DIR*mu+copies)/(DIR*p0+boxes)
        means=self.p*conditional
        by_grade=np.bincount(G,weights=means)
        self.freq=means/by_grade[G]*np.bincount(G,weights=freq)[G]
        self.freq=np.where(np.bincount(G,weights=copies)[G]==0,freq,self.freq)
        # Settlement checks systematically miss crowded / animated grids.
        # Learn item identity given quality and dimensions. Do not let this
        # convenience sample rewrite the tier's packing or grade process.
        for shape in set((g,w,h) for g,c,w,h,v in ITEMS):
            ids=[k for k,(g,c,w,h,v) in enumerate(ITEMS) if (g,w,h)==shape]
            self.freq[ids]*=freq[ids].sum()/self.freq[ids].sum()
        self.ratio=self.freq/freq
    def show(self):
        rows=[dict(id=i,name=name,q=g,c=c,w=w,h=h,price=v,
                   p=round(float(self.p[i]),7),lo=round(float(self.bounds[0,i]),7),hi=round(float(self.bounds[1,i]),7),
                   yes=int(self.positive[i]),maybe=int(self.possible[i]),count=int(self.seen[i]),partial=int(self.partial[i]))
              for i,(name,(g,c,w,h,v)) in enumerate(zip(NAMES,ITEMS))]
        return dict(room=self.room,n=self.n,public=self.public,local=self.n-self.public,
                    partial=int(self.partial.sum()),rows=rows)
    def apply(self,bank):
        # Sample legal layouts and exact clue assignments from the common
        # proposal, then apply the conditional item prior once by importance
        # weighting. Changing the proposal would add unnecessary simulation
        # noise when a single item is learned. Bound leverage for small rooms.
        if self.room!=bank.room:
            raise ValueError('不能跨场次应用藏品先验')
        evidence=self.n+float(self.partial.sum())/40
        trust=evidence/(DIR+evidence)
        ratio=(1-trust)+trust*self.ratio
        bank.layout.s_counts=self.s_counts
        bank.layout.local_counts=self.local_counts
        if self.room==LOW and len(self.local_counts)>=8:
            # The public-room structural summary is a fallback for sparse
            # or missing local logs. Do not count the same cohort again.
            bank.layout.profiles=list(self.local_counts)
            bank.layout.local_counts=()
            bank.layout.s_counts=()
        bank.set_proxies(reference(self.room)[0]*ratio)
        bank.item_log_ratio=np.log(np.r_[ratio,1.])
        bank.prior_sample=(self.n,int(self.partial.sum()))
        bank.proxies.clear()

def archive(folder):
    from journal import NAME
    ledger=Ledger()
    for path in sorted((Path(folder)/'rounds').glob('*.json')):
        if not NAME.fullmatch(path.stem) or path.is_symlink():continue
        try:
            x=json.loads(path.read_text(encoding='utf8'))
            if x.get('id')==path.stem:ledger.learn(x)
        except (KeyError,ValueError,OSError,TypeError,AttributeError,IndexError):continue
    return ledger
