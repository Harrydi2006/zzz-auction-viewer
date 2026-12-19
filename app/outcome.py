"""Visible HUD observations. No image storage and no inferred item IDs as labels."""
from pathlib import Path
import cv2 as cv
import numpy as np
import json,re,time
from item_fingerprint import Identity,locate
from collections import Counter

NAMES=json.loads(Path(__file__).with_name('names.json').read_text(encoding='utf8'))

def opener(im):
    # The yellow pushbutton on a left portrait is separate from the crown
    # next to the right-hand ranking. Require a unique icon and its silhouette.
    found=[]
    for seat,y in enumerate((75,150,226,302),1):
        b,g,r=np.moveaxis(im[y-10:y+10,77:98].astype('int16'),2,0)
        z=(r>145)&(g>97)&(b<125)&(r>b+100)&(g>b+46)
        if (65<=z.sum()<=145 and z[8:14,6:15].sum()>=32 and z[3:8,4:17].sum()>=3
            and z[14:18,3:18].sum()>=14 and z[:3].sum()<=3):
            found.append(seat)
    if len(found)==1:return found[0]

def badge_prices(im,ocr):
    h,s,v=cv.split(cv.cvtColor(im[102:360,360:704],cv.COLOR_BGR2HSV))
    mask=((h>15)&(h<28)&(s>150)&(v>210)).astype('uint8')
    _,_,stats,_=cv.connectedComponentsWithStats(mask)
    for a,b,w,d,count in stats:
        if not (32<w<84 and 12<=d<=21 and count>.33*w*d):continue
        x,y=int(a)+360,int(b)+102
        w,d=int(w),int(d)
        box=[(x+12,y-1,x+w+2,y+d-1),(x+13,y-1,x+w+2,y+d-2)]
        readings=[]
        for t,conf in ocr(im,box):
            t=t.replace('，',',').replace('.',',').strip()
            if conf>=.76 and re.fullmatch(r'[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{2,6}',t):
                readings.append(int(t.replace(',','')))
        if len(readings)==2 and readings[0]==readings[1] and readings[0]%50==0:
            yield (x+w/2,y+d,readings[0])

def visible_grade(hsv,t):
    x,y,w,h=(t[k] for k in ('x','y','w','h'))
    left=round(393+x*22.85);top=round(129+y*22.85)
    right=round(393+(x+w)*22.85);bottom=round(129+(y+h)*22.85)
    patch=hsv[top+2:bottom-2,left+2:right-2]
    ring=np.ones(patch.shape[:2],bool);ring[3:-3,3:-3]=False
    H,S,V=np.moveaxis(patch[ring],1,0)
    ok=(S>=53)&(V>=59)
    bands=[(64,88),(92,116),(126,150),(15,32),(0,8)]
    z=[float(np.mean(ok&(H>=a)&(H<=b))) for a,b in bands]
    j=int(np.argmax(z))
    if z[j]>.44 and z[j]-sorted(z)[-2]>.24:return 'CBASZ'[j]

class Inventory:
    def __init__(self):
        self.identity=Identity();self.hits=Counter();self.tags=Counter();self.rows={}
    def observe(self,im,tiles,items,ocr):
        if not tiles:return
        hsv=cv.cvtColor(im,cv.COLOR_BGR2HSV)
        tags=list(badge_prices(im,ocr))
        visible=[]
        for t in tiles:
            if not t.get('w') or t.get('region'):continue
            g=visible_grade(hsv,t)
            if not g or t.get('q') and t['q']!=g:continue
            x,y,w,h=(t[k] for k in ('x','y','w','h'))
            visible.append(dict(t,q=g))
            key=(x,y,w,h,g)
            self.hits[key]+=1
            allowed=[j for j,(q,c,a,b,v)in enumerate(items) if g==q and (w,h)==(a,b) and (not t.get('c') or c==t['c'])]
            if not allowed:continue
            for cx,cy,price in tags:
                if abs(cx-393-(x+w/2)*22.85)<4 and abs(cy-129-y*22.85)<5:
                    if any(items[j][-1]==price for j in allowed):self.tags[key,price]+=1
            if self.hits[key]<3:continue
            found=[cost for (who,cost),n in self.tags.items()if who==key and n>=2]
            row=dict(t,q=g,gradeSource='settlement_color',shapeSource='prior_board')
            if len(found)==1:
                row['price']=found[0]
                allowed=[j for j in allowed if items[j][-1]==found[0]]
            row['candidates']=len(allowed)
            if len(allowed)==1:row['candidateName']=NAMES[allowed[0]]
            self.rows[key]=row
        self.identity.read(im,visible,time.monotonic(),True)
        for k,row in self.rows.items():
            # Settlement is a fresh read, not a training label copied
            # from a live suggestion.
            row.pop('itemId',None)
            hit=self.identity.locked.get(k[:4])
            if hit and hit[0] in [j for j,(g,c,w,h,v) in enumerate(items) if
                    (g,w,h)==(k[4],k[2],k[3]) and (not row.get('c') or c==row['c'])
                    and ('price' not in row or v==row['price'])]:
                j=hit[0];row.update(artName=NAMES[j],artPrice=items[j][-1])
            else:
                row.pop('artName',None);row.pop('artPrice',None)
        if self.rows:
            return dict(items=list(self.rows.values()),artMatches=sum('artName' in t for t in self.rows.values()),priceTags=sum('price' in t for t in self.rows.values()),
                        knownOutlines=sum(bool(t.get('w')) and not t.get('region') for t in tiles),
                        completeVerified=False)

