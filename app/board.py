"""Train an inexpensive local color/border classifier from archived human labels.
No settlement frames, prices, role IDs, recorded actions or future frames are features.
"""
from scan import *
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
K=".?CBASZ"
def source():
    src=HERE.parents[2]/'selfplay/watch/replay-data.js' if HERE.parent.name=='viewer' else HERE.parent/'selfplay/watch/replay-data.js'
    rec=json.loads(src.read_text().split('globalThis.AuctionReplays=')[1].strip().rstrip(';'))['recordings']
    return [(r['id'].replace('?p=','_p'),g['game'],next(e['t']for e in g['steps']if e.get('board')),g['tiles'])for r in rec for g in r['games']]
def training_image(row):
    id,j,t,tiles=row
    path=CACHE/'teach'/(id+'-'+str(j)+'.jpg')
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','2','-ss',str(t),'-i',str(path_for(id)),'-frames:v','1','-vf','scale=852:480','-q:v','2',str(path)],check=True)
    return cv.imread(str(path))
def labels(tiles):
    out=np.zeros((10,12),dtype=int);idx=np.zeros_like(out)
    for n,t in enumerate(tiles,1):
        y,x=t['y'],t['x'];box=np.s_[y:y+(t.get('h')or 1),x:x+(t.get('w')or 1)]
        out[box]=K.index(t.get('q')or'?')+ (6 if t.get('w') else 0)
        idx[box]=n
    return out.ravel(),[(idx[:,:-1]==idx[:,1:])&(idx[:,:-1]>0),(idx[:-1]==idx[1:])&(idx[:-1]>0)]
def features(im,dx=0,dy=0):
    # The 12x10 occupancy area is separate from the price summary above it.
    img=im[105+dy:405+dy,118+dx:478+dx].astype(np.float32)
    cell=img.reshape(10,30,12,30,3).transpose(0,2,1,3,4).reshape(120,30,30,3)
    center=cell[:,5:25,5:25].reshape(120,-1,3)
    vals=[center.mean(1),center.std(1),np.percentile(center,[10,50,90],axis=1).transpose(1,0,2).reshape(120,-1)]
    for band in (cell[:,:6,4:-4],cell[:,-6:,4:-4],cell[:,4:-4,:6],cell[:,4:-4,-6:]):
        g=band.mean(-1).reshape(120,-1)
        vals.extend([np.stack([g.mean(1),g.std(1),g.min(1),g.max(1)],1)])
    def seam(im,ny,nx):
        lines=np.stack([im[:,x*30-5:x*30+5]for x in range(1,nx)],axis=1)
        X=lines.reshape(ny,30,nx-1,10,3).transpose(0,2,1,3,4).reshape(-1,30,10,3)[:,5:25]
        Y=X.mean(-1)
        return np.hstack([Y.mean(1),Y.std(1),Y.min(1),np.abs(X[:,:,0,:]-X[:,:,-1,:]).mean(1)])
    return np.hstack(vals).astype('float32'),[seam(img,10,12),seam(img.transpose(1,0,2),12,10).reshape(12,9,-1).transpose(1,0,2).reshape(108,-1)]
def fit(X,Y):
    x=np.vstack(X).astype("float32")
    y=np.concatenate(Y).ravel().astype(int)
    scale=np.maximum(x.std(0),5.)
    x=x/scale
    return dict(x=x,y=y,scale=scale)
def train(samples):
    cv.setRNGSeed(1458)
    xs=[];ys=[];ex=[];ey=[]
    for im,tiles in samples:
        y,links=labels(tiles)
        for dx,dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]:
            x,edges=features(im,dx,dy);xs.append(x);ys.append(y)
            ex.extend(edges);ey.extend([v.ravel()for v in links])
    return fit(xs,ys),fit(ex,ey)
def scores(m,x):
    u=x.astype("float32")/m["scale"];v=m["x"]
    norm=m.get('_norm')
    if norm is None:
        norm=(v*v).sum(1)[None,:];m['_norm']=norm
    # Exact feature equality, not a threshold. Never reuse a changed cell.
    # Keep a single frame of derived features, not the underlying image.
    old=m.get('_last')
    if old is not None and old[0].shape==u.shape:
        changed=np.any(old[0]!=u,axis=1)
        if not changed.any():return old[1]
        if changed.all():old=None
    else:old=None
    full=u
    if old is not None:u=u[changed]
    d=(u*u).sum(1)[:,None]+norm-2*(u@v.T)
    ii=np.argpartition(d,7,axis=1)[:,:7]
    weight=1/np.maximum(.001,np.take_along_axis(d,ii,axis=1))
    c=m["y"][ii]
    k=13 if m["y"].max()>1 else 2
    prob=(np.eye(k)[c]*weight[:,:,None]).sum(1)/weight.sum(1)[:,None]
    if old is not None:
        result=old[1].copy();result[changed]=prob;prob=result
    m['_last']=(full,prob)
    return prob
def predict(models,images):
    observations=[features(img)for img in images]
    p=np.mean([scores(models[0],x)for x,_ in observations],axis=0)
    edge=np.mean([scores(models[1],np.vstack(e))[:,1]for x,e in observations],axis=0)
    # Pool votes by color independently of outline status.
    prob=p[:,1:7]+p[:,7:13]
    ids=prob.argmax(1);q=prob.max(1)
    same=[edge[:110].reshape(10,11),edge[110:].reshape(9,12)]
    left=set(np.where((q>=.68)&(p[:,0]<.2))[0].tolist())
    ts=[];review=0
    while left:
        ix=min(left);left.remove(ix);group=[ix]
        for i in group:
            y,x=divmod(i,12)
            opts=[(i+1,same[0][y,x])if x<11 else (-1,0),(i+12,same[1][y,x])if y<9 else(-1,0)]
            for j,conf in opts:
                if j in left and ids[i]==ids[j] and conf>.69:
                    left.remove(j);group.append(j)
        y,x=divmod(ix,12);w=max(j%12 for j in group)-x+1;h=max(j//12 for j in group)-y+1
        if w*h!=len(group) or w*h>12:review+=1;continue
        quality=K[ids[ix]+1]
        item=dict(x=x,y=y)
        if quality!='?':item['q']=quality
        solid=float(p[group,7:].sum(1).mean())
        if w*h>1 or solid>.78:item.update(w=w,h=h)
        if len(item)>2:ts.append(item)
    return ts,review
def signature(t):return tuple(t.get(k)for k in ['x','y','q','w','h'])
def validation(models,rows):
    good=seen=actual=0;named=found=0;errors=[]
    for im,tiles in rows:
        estimates,_=predict(models,[im]);trues={signature(t)for t in tiles};pred={signature(t)for t in estimates}
        actual+=len(trues);seen+=len(pred);good+=len(trues&pred)
        named+=len([t for t in pred if t[2]])
        found+=sum(any(x[:3]==t[:3] for x in trues)for t in pred if t[2])
        if len(pred-trues)>1:errors.append(len(pred-trues))
    return {'exact':good,'read':seen,'labelled':actual,'color':found,'colorRead':named,'multipleErrors':len(errors)}
def build():
    rows=source()
    with ThreadPoolExecutor(3)as pool:photos=list(pool.map(training_image,rows))
    samples=list(zip(photos,[r[3]for r in rows]))
    trainset=samples[:-10];held=samples[-10:]
    m=train(trainset)
    print('calibration',validation(m,trainset),'reserved',validation(m,held))
    (CACHE/'board-check.json').write_text(json.dumps(validation(m,held)))
    np.savez_compressed(CACHE/'cells.npz',**m[0]);np.savez_compressed(CACHE/'edges.npz',**m[1])
if __name__=='__main__':build()
