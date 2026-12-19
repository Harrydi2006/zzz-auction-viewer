"""Static fields and the current highest bid. No action or timer recognition."""
import re
import cv2 as cv
import numpy as np

TOP=(683,117,760,140)


def current_price(im, read, rules):
    """Reject a clipped prefix, animation, blank or opening zero."""
    text,score=read(im,[TOP])[0]
    text=re.sub(r'\s','',text.replace('，',',').replace('.',','))
    if score<.82 or not re.fullmatch(r'(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{4,7})',text):
        return None
    price=int(text.replace(',',''))
    if not rules.legal_price(price):
        return None
    _,xs=np.where(im[121:138,686:758].min(2)>160)
    digits=len(str(price))
    if len(xs)<32 or not 7*digits-1<=int(xs.max()-xs.min()+1)<=10*digits+5:
        return None
    return price


FEE=(590,71,747,93)
STEPBOX=(615,334,699,358)
# Hold the stable part of each field to a pixel-level check. Small compression
# changes are allowed, but not translation, a digit change or progressive drift.
def unchanged(now,old):
    if now.shape!=old.shape:return False
    diff=cv.absdiff(now,old)
    if not np.any(diff):return True
    gray=cv.cvtColor(diff,cv.COLOR_BGR2GRAY)
    return int(gray.max())<68 and np.count_nonzero(gray>31)<=2 and gray.mean()<5.0

# Zero is unusually easy to miss in whole-line OCR. Check the amount glyph
# independently of the label. Reuse the packaged zero-field reference.
from pathlib import Path
from profile_mode import LOCAL
if not LOCAL:
    with np.load(Path(__file__).resolve().parents[1]/'models'/'regions.npz') as _data:
        ZERO=_data['zero'].copy()
def zero_fee(im):
    if LOCAL:return False,0.,0.
    region=im[67:98,644:724]
    _,score,_,(x,y)=cv.minMaxLoc(cv.matchTemplate(region,ZERO,cv.TM_CCOEFF_NORMED))
    match=region[y:y+21,x:x+67]
    glyph=float(cv.matchTemplate(match[:,24:41],ZERO[:,24:41],cv.TM_CCOEFF_NORMED)[0,0])
    trailing=np.count_nonzero(match[3:18,40:65].max(2)>115)
    ok=score>=.81 and glyph>=.79 and trailing<=1
    return bool(ok),round(score,3),round(glyph,3)

