"""Decode in one pass. Store only potential game frames, never send them to a model."""
import argparse,sys,subprocess,json,os,re,time
from pathlib import Path
import cv2 as cv,numpy as np
cv.setNumThreads(1)
HERE=Path(__file__).resolve().parent
W,H=852,480
REF=None
CACHE=Path(os.environ.get("AUCTION_CACHE", HERE.parents[2]/"local/cache" if HERE.parent.name=="viewer" else HERE.parents[1]/"cache"))
def path_for(bv):
    for root in (CACHE/"media",CACHE/'raw'):
        for p in root.rglob("*"+bv+"*"):
            if p.suffix in (".mp4",".mkv",".webm") and ".f30" not in p.name:return p
    raise FileNotFoundError(bv)
def setup():
    if not REF:raise RuntimeError('No training media configured')
    out=CACHE/'anchors';out.mkdir(exist_ok=True,parents=True)
    for s in (118,142,164,240,274,630):
        f=out/(str(s)+'.png')
        if not f.exists():
            subprocess.run(['ffmpeg','-loglevel','error','-ss',str(s),'-i',str(path_for(REF)),'-frames:v','1','-vf','scale=852:480',str(f)],check=True)
def ref(sec):
    # Only the fixed UI label regions are saved in the bundled model.
    with np.load(HERE/'models/regions.npz')as a:return a[str(sec)]
def crop(a,box):
    x,y,r,b=box
    return a[y:b,x:r]
def matcher(sec,roi,margin=5):
    x,y,r,b=roi
    rect=(x-margin,y-margin,r+margin,b+margin)
    patch=cv.cvtColor(crop(ref(sec),roi),cv.COLOR_BGR2GRAY)
    def match(a):
        s=cv.matchTemplate(crop(a,rect),patch,cv.TM_CCOEFF_NORMED)
        return float(np.max(s))
    return match
def stream(path,fps):
    cmd=['ffmpeg','-nostdin','-v','error','-threads','4','-i',str(path),'-an','-vf',f'fps={fps},scale=852:480:flags=bilinear','-pix_fmt','bgr24','-f','rawvideo','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE)as p:
        while True:
            buf=p.stdout.read(H*W*3)
            if not buf:break
            yield np.frombuffer(buf,dtype=np.uint8).reshape(H,W,3)
        if p.wait():raise RuntimeError('ffmpeg error')
def groups(a,dist=5):
    out=[]
    for i in a:
        if not out or i[0]-out[-1][-1][0]>dist:out.append([])
        out[-1].append(i)
    return out
def scan(bv,path,fps=1):
    root=CACHE/bv;root.mkdir(exist_ok=True,parents=True)
    stamp=[path.stat().st_size,path.stat().st_mtime_ns,fps,2]
    summary=root/'scan.json'
    if summary.exists()and json.loads(summary.read_text()).get('stamp')==stamp:
        return json.loads(summary.read_text())
    m={k:matcher(sec,box)for k,sec,box in [
       ('settle',274,(209,196,350,215)),('continue',630,(389,382,466,404)),
       ('bid',240,(522,330,793,357)),('final',240,(322,16,380,34)),
       ('buy',118,(465,16,516,34)),('public',142,(465,16,516,34)),('lot',164,(465,16,516,34))]}
    cols=list(m)
    log=[];tic=time.time()
    for i,x in enumerate(stream(path,fps)):
        t=(i+.5)/fps;g=cv.cvtColor(x,cv.COLOR_BGR2GRAY)
        scores=[round(f(g),3) for f in m.values()]
        a,b,c,d,e,h,k=scores
        if (a>.45 and b>.30)or a>.68 or (c>.59 and d>.52)or (h>.80 and h>max(e,k)+.04 and d<.87):
            cv.imwrite(str(root/(str(i)+'.jpg')),x,[cv.IMWRITE_JPEG_QUALITY,95])
        log.append([t,*scores])
    data=dict(stamp=stamp,fps=fps,bv=bv,seconds=len(log)/fps,columns=cols,log=log)
    summary.write_text(json.dumps(data,separators=(',',':')))
    print(bv,'seconds',len(log)/fps,'elapsed',round(time.time()-tic,1),flush=True)
    return data
def phase(d):
    out={k:[]for k in ('settle','bid','buy','public','lot')}
    for i,(t,a,b,c,k,e,h,g) in enumerate(d['log']):
        if (a>.45 and b>.30)or a>.68:out['settle'].append((t,i,a))
        elif c>.59 and k>.52:out['bid'].append((t,i,max(k,c)))
        elif max(e,h,g)>.68:
            idx=int(np.argmax([e,h,g]));out[('buy','public','lot')[idx]].append((t,i,max(e,h,g)))
    return {k:groups(v,3 if k=='settle'else 5)for k,v in out.items()}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("ids",nargs="*");p.add_argument("--init",action="store_true");p.add_argument("--fps",type=int,default=1)
    a=p.parse_args()
    if a.init:setup()
    for bv in a.ids:
        d=scan(bv,path_for(bv),a.fps);hits=phase(d)
        print(bv,[(k,len(v),sum(map(len,v))) for k,v in hits.items()],'peak',np.array(d['log']).max(0)[1:].round(2).tolist(),flush=True)
if __name__=="__main__":main()
