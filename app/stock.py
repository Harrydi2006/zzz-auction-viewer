"""Settlement-only evidence, independent from the live posterior."""
from collections import Counter,deque
from pathlib import Path
import json,os,time
import numpy as np
from item_fingerprint import ITEMS,NAMES
from manifest import extract
from settlement import checked,good_pair
from grid_geometry import rect
ROOMS={20000:'大众场',250000:'新贵场',500000:'富豪场'}
LOW=ROOMS[20000]

def amount(obj):
    if obj.get('end') not in ('settle','round_reset'):return
    r=obj.get('receipt')
    if checked(r):return r['value']
    v=obj.get('valuation') or {}
    if (not r and v.get('source')=='stable_pair' and v.get('reason') in ('missing_net','unconfirmed')
        and v.get('frames',0)>=8 and v.get('spanMs',0)>=1200 and v.get('minConfidence',0)>=.84
        and good_pair(v.get('value'),v.get('cost'))):return v['value']

def compatible(t):
    return [i for i,(g,c,w,h,p) in enumerate(ITEMS)
            if (g,w,h)==(t.get('q'),t.get('w'),t.get('h'))
            and (not t.get('c') or t['c']==c) and (not t.get('price') or t['price']==p)]

def legacy(obj):
    inv=obj.get('inventory') or {}
    rows=[]
    for t in inv.get('items') or []:
        if t.get('gradeSource')!='settlement_color':continue
        pool=compatible(t)
        if t.get('artName'):
            pool=[i for i in pool if NAMES[i]==t['artName'] and ITEMS[i][-1]==t.get('artPrice')]
        row={k:t[k] for k in ('x','y','w','h','q','c','price') if k in t}
        if len(pool)==1:
            row.update(id=pool[0],source='oldArt' if t.get('artName') else 'tag' if t.get('price') else 'unique')
        rows.append(row)
    return dict(room=LOW,reason='仅有旧版轮廓记录，未保存结算格盘',items=rows,
                known=sum('id'in t for t in rows),legacy=True,frames=0,verified=False)

def reconcile(boards,room,gross):
    # Only reconcile visually supported alternatives. Never synthesize a box from the receipt.
    from collections import defaultdict
    groups=defaultdict(list)
    for b in boards:
        if b:groups[tuple(tuple(t[:5]) for t in b)].append(b)
    out=dict(room=room,frames=len(boards),items=[],known=0,verified=False)
    if not groups:return dict(out,reason='格盘未读清')
    group=max(groups.values(),key=lambda g:len(g))
    if len(group)<2 and len(groups)>1:return dict(out,reason='多帧轮廓不一致')
    rows=[];options=[]
    for ts in zip(*group):
        x,y,w,h,g=ts[0][:5]
        row=dict(x=x,y=y,w=w,h=h,q=g)
        rows.append(row)
        # Only labels with independent visual support in two observations.
        # A distant candidate may never be introduced to fit the total.
        evidence=defaultdict(list)
        for t in ts:
            if t[5]<.34:continue
            for j,s in t[-1]:
                if s>=.52 and t[-1][0][1]-s<=.06:evidence[j].append(s)
        possible=[(round(sum(sorted(v)[-2:])/2,4),j)for j,v in evidence.items() if len(v)>=2]
        possible.sort(reverse=True)
        if possible:
            row['sim']=possible[0][0]
            pool=[j for score,j in possible if score>=possible[0][0]-.045]
            if len(pool)==1 and sum(t[-1][0][0]==pool[0] for t in ts)>=2:
                row.update(id=pool[0],source='icon')
            else:row['options']=pool
        else:pool=[]
        options.append(pool)
    def total(row):return sum(ITEMS[i][4] for i in row)
    raw=[total(t[-1][0][0] for t in b)for b in group]
    out.update(items=rows,known=sum('id'in t for t in rows),agree=len(group),
               sum=raw[0] if len(set(raw))==1 else None)
    if room not in ROOMS.values():reason='加价档位未确认'
    elif not gross:reason='结算货值未核实'
    elif len(group)<2:reason='结算帧不足'
    elif not all(options):reason='存在图案冲突或遮挡'
    else:
        by_price=[]
        for pool in options:
            slots=defaultdict(list)
            for i in pool:slots[ITEMS[i][4]].append(i)
            by_price.append(slots)
        # Reject multiple price decompositions, even if one is more likely.
        paths={0:()}
        for slots in by_price:
            following={}
            for old,path in paths.items():
                for price in slots:
                    amount=old+price
                    if amount>gross:continue
                    following[amount]=None if path is None or amount in following else path+(price,)
            paths=following
            if len(paths)>2048:return dict(out,reason='近似图案组合过多')
        if gross not in paths:reason='逐件合计与货值不符'
        elif paths[gross] is None:reason='有多组单价满足货值'
        else:
            hits=0
            for row,slots,price in zip(rows,by_price,paths[gross]):
                candidates=slots[price]
                row['price']=price
                if len(candidates)==1:
                    if 'id' not in row:
                        row.update(id=candidates[0],source='amount+icon')
                        row.pop('options',None);hits+=1
                else:row['options']=candidates
            # Guard against fitting a receipt by many weak changes.
            if sum(len(slots)>1 and price!=next(iter(slots)) for slots,price in zip(by_price,paths[gross]))>2:
                return dict(out,known=sum('id'in t for t in rows),reason='多件图标存疑')
            out.update(verified=True,known=sum('id'in t for t in rows),sum=gross,resolved=hits)
            reason='全箱核对通过' if out['known']==len(rows) else '金额核对通过，同价近似图标保留候选'
    return dict(out,reason=reason)

def read_stock(boards,room,obj,records=None):
    """Retry failed receipts only. Never replace a verified static result."""
    gross=amount(obj)
    if records is None:records=[extract(pic) for pic in boards]
    original=reconcile(records,room,gross)
    if original['verified'] or not gross or room not in ROOMS.values() or len(boards)<2:
        return original
    from learning_gate import assess
    try:
        alternate=reconcile([extract(pic,poses=True) for pic in boards],room,gross)
    except (OSError,ValueError,KeyError,IndexError) as exc:
        # Preserve the static reading and the raw crops even if the
        # optional pose bank cannot be loaded.
        return dict(original,recoveryError=type(exc).__name__)
    if not alternate['verified']:
        return original
    slots,review=assess(dict(obj,stock=alternate))
    if not slots or review['status'] not in ('accepted','restricted'):
        return original
    alternate['recovery']='catalog+layout'
    return alternate


class Collection:
    def __init__(self):
        self.steps=Counter();self.low=False;self.venue=None;self.conflict=False
        self.crops=deque(maxlen=3);self.tick=-1
    def bid(self,step,confidence):
        if confidence>=.8 and step in ROOMS:self.steps[step]+=1
    def room(self):
        rooms={ROOMS[s] for s,n in self.steps.items() if n>=2}
        if self.conflict:return None
        if self.venue:rooms.add(self.venue)
        if self.low:rooms.add(LOW)
        return next(iter(rooms)) if len(rooms)==1 else None
    def sample(self,im,now):
        if now-self.tick<.14:return
        self.tick=now
        self.crops.append(im[129:358,393:667].copy())
    def finish(self,obj,folder):
        if not self.crops:return
        boards=list(self.crops)[::-1]
        room=self.room()
        records=[extract(pic) for pic in boards]
        stock=read_stock(boards,room,obj,records)
        obj['stock']=stock
        if os.getenv("AUCTION_SAVE_IMAGES")=="1" and len(boards)>=2 and room and sum(len(ts)>=3 for ts in records)>=2:
            try:
                root=Path(folder)/'boards'
                root.mkdir(exist_ok=True)
                if root.is_symlink():raise OSError()
                final=root/(obj['id']+'.npz')
                tmp=root/(obj['id']+'.npz.tmp')
                with tmp.open('xb') as f:
                    np.savez_compressed(f,frames=np.stack(boards),room=room)
                os.replace(tmp,final)
                stock['saved']=True
            except OSError:stock['saved']=False
        self.crops.clear()
def screenshot(path):
    f=path.parent/'boards'/(path.stem+'.npz')
    if f.is_symlink() or f.parent.is_symlink():return
    with np.load(f,allow_pickle=False) as z:
        x=z['frames']
        if x.dtype==np.uint8 and x.shape in ((2,229,274,3),(3,229,274,3)):return x[0]

def rerun(path,obj):
    with np.load(path,allow_pickle=False) as z:
        a=z['frames']
        if a.dtype!=np.uint8 or a.shape not in ((2,229,274,3),(3,229,274,3)):raise ValueError('格盘格式不符')
        return read_stock(a,str(z['room']),obj)

def validated(stock,gross):
    if not stock or not stock.get('verified') or stock.get('room')not in ROOMS.values() or not gross:return
    if stock.get('agree',0)<2 or stock.get('sum')!=gross:return
    mask=0;total=0;slots=[]
    for row in stock['items']:
        bits=rect(row['x'],row['y'],row['w'],row['h'])
        if mask&bits:return
        mask|=bits
        ids=[row['id']] if 'id'in row else row.get('options',[])
        if not ids or len(ids)!=len(set(ids)):return
        for i in ids:
            if type(i)!=int or not 0<=i<len(ITEMS):return
            g,c,w,h,v=ITEMS[i]
            if (g,w,h)!=(row['q'],row['w'],row['h']) or v!=ITEMS[ids[0]][4]:return
        total+=v;slots.append(ids)
    if total==gross:return slots

