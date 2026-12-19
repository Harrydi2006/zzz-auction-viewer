"""Prequential correction for fully read round-four Miyabi auctions.

Use a single base forecast per previous game. No receipt participates in its
own estimate. Tilt only supported masses; all catalogue constraints survive.
"""
from contextvars import ContextVar
import numpy as np
from valuation.posterior import quantiles

# Scoped to an individual streamed component. Standalone estimates keep
# the normal thresholds. Apply before downstream weights on both machines.
pooled_price = ContextVar("pooled_price", default=False)

class Bias:
    def __init__(self):
        self.history={}
    def learn(self,game,s,y,partial=False):
        if not s or s.get('hero')!=2 or s.get('closed')!='CBA' or not s.get('tiles'):return
        if s.get('subsetNote') or s.get('unstable') or any(t.get('region') for t in s['tiles']):return
        q=s.get('baseQ') or s.get('q')
        if not isinstance(q,(list,tuple)) or len(q)!=4 or not all(type(x)==int for x in q):return
        if list(q)!=sorted(q) or q[0]==q[-1] or type(y)!=int or y==q[2]:return
        self.history.setdefault(game,(1 if y>q[2] else -1,.5 if partial else 1.))
    def predictive(self,key):
        # Beta(4,4) over the upper and lower halves; no hard 1.5x
        # ceiling. The posterior mean always retains both halves.
        obs=[self.history[k] for k in sorted(self.history) if k[:15]<key[:15]][-32:]
        return len(obs),sum(s*w for s,w in obs)/(8+sum(w for s,w in obs))
    def before(self,key):
        obs=[self.history[k] for k in sorted(self.history) if k[:15]<key[:15]][-32:]
        mass=sum(w for sign,w in obs)
        # Beta(4,4) prior on upper vs lower half. Shrink small samples,
        # limit either direction, and never multiply any tail more than 1.5x.
        tilt=sum(sign*w for sign,w in obs)/(8+mass) if len(obs)>=3 else 0.
        return len(obs),max(-.5,min(.5,tilt))

def adjust(p,history):
    n,calibration=history
    if n<3 or 'baseQ' in p or p.get('closed')!='CBA' or p.get('regions'):return
    v=p['v'];w=p['w'];q=p['q'];med=q[2]
    if q[0]==q[-1] or p.get('ess',0)<32 or p.get('layouts',0)<12:return
    edges=[0.,.5,1.];curve=[0.,(1-calibration)/2,1.]
    # Reweight equal prices together. This changes no item, geometry,
    # observed price, or zero-probability candidate.
    _,inverse=np.unique(v,return_inverse=True);inverse=inverse.ravel()
    amount=np.bincount(inverse,weights=w)
    cdf=np.r_[0.,amount.cumsum()]
    cdf[-1]=1.
    post=np.diff(np.interp(cdf,edges,curve))
    scale=np.divide(post,amount,out=np.zeros_like(post),where=amount>0)
    new=w*scale[inverse]
    delta=1-2*float(np.interp(.5,edges,curve))
    new/=new.sum()
    ess=round(1/float(new@new))
    mass=new.reshape(-1,12).sum(1)
    layouts=round(1/float(mass@mass))
    if ess<32 or layouts<12:return
    p.update(w=new,baseQ=list(q),q=quantiles(v,new,(.1,.25,.5,.9)),ess=ess,layouts=layouts,
             correction=dict(n=n,base=med,tilt=round(delta,4),curve=list(map(float,curve))))
    # Recompute the scan diagnostic with the new mass, not stale confidence.
    if p.get('scanGap') and 'scanHits' in p:
        p['scanGap']['innerCovered']=float(new[p['scanHits']].sum())


class RoomPrices:
    """Smooth importance correction from earlier public-room gross values.
    The structural prior supplies no extra votes in the local ledger.
    """
    def __init__(self):self.rows={}
    def learn(self,game,y,partial):
        if type(y)==int and y>0:self.rows.setdefault(game,(y,.5 if partial else 1.))
    def verified_before(self, game):
        return tuple(self.rows[k][0] for k in sorted(self.rows)
                     if k[:15] < game[:15] and self.rows[k][1] == 1.)

    def before(self,game):
        return tuple(self.rows[k] for k in sorted(self.rows) if k[:15]<game[:15])[-128:]

def price_prior(bank,p,obs,*,component=False):
    # A stream component is never shown alone. Its parent mixture must
    # independently meet the normal 32/12 thresholds before publication.
    min_ess,min_layouts=(10,5) if component else (32,12)
    if not p or len(obs)<3 or p.get('priorInfo') or p['ess']<min_ess or p.get('layouts',999)<min_layouts:return
    if p['q'][0]==p['q'][-1]:return
    if getattr(bank,'_prices',None) is None or bank._prices[0]!=obs:
        y,mass=np.array(obs,dtype=float).T
        n=mass.sum()
        # Estimate the bandwidth from measured gross values, shrinking
        # the variance back toward the public simulator for short streaks.
        empirical_var=np.average((y-np.average(y,weights=mass))**2,weights=mass)
        strength=len(bank.layout.profiles)
        bandwidth=max(1.,1.06*np.sqrt((strength*bank.total.var()+n*empirical_var)/(strength+n))*(strength+n)**(-.2))
        grid=np.arange(0,max(bank.total.max(),y.max())+bandwidth*6,5000.)
        def density(prices,weights):
            out=np.zeros_like(grid)
            for j in range(0,len(prices),256):
                z=(grid[:,None]-prices[j:j+256])/bandwidth
                out+=np.exp(-.5*z*z)@weights[j:j+256]
            return out
        base=density(bank.total,np.ones(len(bank.total))/len(bank.total))
        empirical=density(y,mass)
        mult=(strength+empirical/np.maximum(1.e-7,base))/(strength+n)
        bank._prices=(obs,grid,mult)
    _,grid,mult=bank._prices
    w=p['w']*np.interp(p['v'],grid,mult)
    w/=w.sum();ess=round(1/float(w@w))
    layouts=round(1/float(np.sum(w.reshape(-1,12).sum(1)**2))) if 'layouts' in p else None
    if ess<min_ess or (layouts is not None and layouts<min_layouts):return
    p.update(w=w,q=quantiles(p['v'],w,(.1,.25,.5,.9)),ess=ess,
             priorInfo=dict(n=len(obs),base=p['q'][2]))
    if layouts is not None:p['layouts']=layouts
    if 'scanHits' in p:p['scanGap']['innerCovered']=float(w[p['scanHits']].sum())
