"""Local-only timeline extraction. No settlements or prices in the menu scanner."""
import sys,json,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from scan import CACHE,path_for,cv,np,groups,stream
def base(bv):return CACHE/bv/'pre3'
def roi(im,box):
    x,y,r,b=box
    return im[y:b,x:r]
def img(bv,index):
    return cv.imread(str(base(bv)/(str(index)+'.jpg')))
def segments(bv):
    log=json.loads((CACHE/bv/'scan.json').read_text())['log']
    marks=[]
    for i,(t,a,b,c,d,e,h,k)in enumerate(log):
        peak=max(e,h,k)
        if d>.82 and c>.64:kind='end'
        elif peak>.555 and d<.834 and max(e,h,k)-sorted([e,h,k])[-2]>.028:kind=['buy','public','lot'][np.argmax([e,h,k])]
        else:continue
        if not marks or marks[-1]['kind']!=kind or i-marks[-1]['ix'][-1]>5:
            marks.append(dict(kind=kind,ix=[]))
        marks[-1]['ix'].append(i)
    return [a for a in marks if len(a['ix'])>=2 or a['kind']=='public']
def picks(a):
    ix=a['ix']
    if a['kind']=='end':return ix[:2]
    # Sample up to 3 candidates at the opening, one every 3s, and the closing screen.
    return sorted(set(ix[:3]+ix[3:-2:3]+ix[-2:]))
def cache(bv):
    folder=base(bv);folder.mkdir(exist_ok=True)
    seg=segments(bv)
    keys={i for a in seg for i in picks(a)}
    marker=folder/'ready.json'
    if marker.exists() and json.loads(marker.read_text())==sorted(keys):return
    for i,im in enumerate(stream(path_for(bv),1)):
        if i in keys:cv.imwrite(str(folder/(str(i)+'.jpg')),im,[cv.IMWRITE_JPEG_QUALITY,95])
    marker.write_text(json.dumps(sorted(keys)))
    print('frames ready',bv,flush=True)
if __name__=='__main__':
    for bv in sys.argv[1:]:cache(bv)
