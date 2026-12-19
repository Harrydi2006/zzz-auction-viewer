"""Read only a few stable regions. Raw OCR stays in the local scratch folder."""
from scan import CACHE,REF,phase,groups,cv,np,json,time,crop,ref,Path
from collections import Counter
import os,re,sys
os.environ.setdefault('ORT_LOG_SEVERITY_LEVEL','3')
from rapidocr_onnxruntime import RapidOCR
# Coordinates in 852 x 480. No names, chat or identifiers.
RC=[(190,213,268,234),(287,213,365,234),(224,256,327,278)]
BC=[(675,117,761,140),(675,165,761,187),(650,71,717,92),(615,334,699,358),(609,399,714,418)]
def read(bv,i):
    return cv.imread(str(CACHE/bv/(str(i)+'.jpg')))
def ocr(engine,images):
    raw=engine.text_rec(images)[0]
    return [[t.strip(),round(float(s),3)]for t,s in raw]
def clean(t):
    return int(re.sub(r'[^0-9]','',t.replace('O','0').replace('o','0'))or -1)
def tag(im,win,loss):
    box=(346,65,461,115)
    a=crop(im,box).astype(float)
    w=np.mean(np.abs(a-crop(win,box)));l=np.mean(np.abs(a-crop(loss,box)))
    return round(float(l-w),2)
def identify(meta):
    # Detect the receipt independently, then locate the most recent terminal bid
    # phase. The prediction uses the single frozen observation, never later frames.
    receipts=phase(meta)['settle']
    bids=groups([(t,i,c)for i,(t,a,b,c,d,*_)in enumerate(meta['log'])if c>.59 and d>.52 and a<.55],9)
    stages=[];last=-1
    for z in receipts:
        t=z[0][0]
        if t<=last+3:continue
        rounds=[g for g in bids if len(g)>=3 and last<g[0][0]<t and -1<=t-g[-1][0]<14]
        g=rounds[-1]if rounds else []
        stages.append((g,z));last=z[-1][0]
    return stages
def stable(ids,limit):
    if len(ids)<=limit:return ids
    return [ids[i]for i in np.linspace(0,len(ids)-1,limit).astype(int)]
def prepare(bv,g,z):
    frames=sorted(z,key=lambda x:-x[2])[:3]
    win,loss=ref(274),ref(630);job=[];pics=[]
    for _,i,_ in frames:
        im=read(bv,i)
        for v in [1,2]:
            job.append(('settle',i,v,len(pics),tag(im,win,loss)))
            for b in RC:
                x=crop(im,b)
                if v==2:
                    x=cv.resize(x[1:-1],None,fx=3,fy=3,interpolation=cv.INTER_CUBIC)
                pics.append(x)
    if not g:return pics,job
    # Record a changed, stable bid once. Supplement beginning/end frames to
    # distinguish animation from a steady amount, even when uploader cuts.
    tail=[i for _,i,p in g if p>.72]or [i for _,i,p in g]
    changes=[];previous=None
    for i in tail:
        im=read(bv,i);a=cv.cvtColor(crop(im,BC[0]),cv.COLOR_BGR2GRAY)
        if previous is None or cv.absdiff(a,previous).mean()>5:
            changes.append(i);previous=a
    at=sorted(set(stable(changes,14)+stable(tail,7)+tail[:3]+tail[-3:]))
    for i in at:
        x=read(bv,i)
        job.append(('bid',i,1,len(pics),0))
        pics.extend([crop(x,b)for b in BC[:2]])
        if i in tail[:3]+tail[-2:]:pics.extend([crop(x,b) for b in BC[2:]])
    return pics,job
def extract(bv,engine):
    folder=CACHE/bv
    meta=json.loads((folder/'scan.json').read_text());stages=identify(meta)
    tic=time.time()
    for j,(g,z)in enumerate(stages):
        f=folder/('numeric-%04d.json'%j)
        if f.exists()and json.loads(f.read_text()).get('v')==2:continue
        pics,job=prepare(bv,g,z)
        words=ocr(engine,pics);events=[]
        for k,(kind,i,v,start,sign)in enumerate(job):
            end=job[k+1][3] if k+1<len(job)else len(words)
            events.append(dict(kind=kind,i=i,v=v,marker=sign,words=words[start:end]))
        data=dict(v=2,game=j+1,bv=bv,fps=meta['fps'],bid=[a[1]for a in g],settle=[a[1]for a in z],events=events)
        f.write_text(json.dumps(data,ensure_ascii=False))
    print(bv,len(stages),'receipts',sum(bool(g) for g,z in stages),'paired',round(time.time()-tic,1),'s',flush=True)
if __name__=='__main__':
    engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1,rec_batch_num=12)
    for bv in sys.argv[1:]:extract(bv,engine)

