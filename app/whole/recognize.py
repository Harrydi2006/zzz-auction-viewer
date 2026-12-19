"""Local OCR over fixed HUD regions, lexicon matching, temporal consensus."""
from frames import *
from vision import board,faces,SKILLS
from extract import RapidOCR,ocr,clean
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import re,unicodedata
from recognition.clue_amount import answer_from_lines, value
def norm(s):
    s=unicodedata.normalize('NFKC',s).replace('。','').strip()
    s=s.translate(str.maketrans(dict(zip("隨機擇顯級質價數單個總為類輪與佔標選應檔寶戰術裝備業飾訊資訊稀","随机择显级质价数单个总为类轮与占标选应档宝战术装备业饰讯资讯稀"))))
    for x in ['轮廊','轮席','轮腐','轮磨','轮康','轮扇','糖廓','糖磨','输廓','轮素','糖扇','轮糜']:s=s.replace(x,'轮廓')
    s=s.replace('完整资讯','完整信息').replace('音像档案','音像文件').replace('殊宝','珠宝').replace('品颗','品类').replace('品频','品类').replace('随糖','随机').replace('装品','藏品').replace('藏晶','藏品')
    s=re.sub('所有([ZASBC])藏品',r'所有\1级藏品',s)
    s=re.sub('[乙之2z](?=[级娠酒编极场])','Z',s)
    s=re.sub('5(?=[级娠编])','S',s)
    s=re.sub('([ABCZS])[级娠酒编极场]','\\1级',s)
    s=re.sub('[?？]','?',s)
    s=re.sub(r'[^0-9A-Z\u4e00-\u9fff?]','',s)
    return re.sub(r'一+$','',s)
lookup={int(k):norm(v)for k,v in json.loads((HERE/'lexicon.json').read_text(encoding='utf8')).items()}
def sim(a,b):return SequenceMatcher(None,a,b,autojunk=False).ratio()
@lru_cache(maxsize=10000)
def match(s):
    if len(s)<6:return None
    if re.match(r'所有.级藏品',s) and not re.match(r'所有[ZASBC]级藏品',s):return None
    if '为'in s and not '占格恰好为' in s:
        s=re.sub(r'为[\dABCZS?]+([件格]?)$',r'为?\1',s)
    if '平均单件'in s or '总价值'in s:
        s=re.sub('价值为.*$','价值为?',s)
    if '恰好为' in s and '格'in s and '平均'in s:s=s.split('平均')[0]+'平均单件价值为?'
    score=[]
    nums=re.findall(r'([1-6])(?:件|种|格)',s)
    quality=re.search(r'([ABCSZ])级',s)
    for key,title in lookup.items():
        if title==s:return key
        if quality and quality[0] not in title:continue
        if nums and nums!=re.findall(r'([1-6])(?:件|种|格)',title):continue
        if abs(len(s)-len(title))>max(6,len(s)*.42):continue
        v=sim(s,title)
        score.append((v,key))
    score.sort(reverse=True)
    if not score or score[0][0]<.78 or (len(score)>1 and score[0][0]-score[1][0]<.021):return None
    return score[0][1]
def crop(im,rect):
    return cv.resize(roi(im,rect),None,fx=3,fy=3,interpolation=cv.INTER_CUBIC)
def mark(im,n):
    a=im[139+96*n:197+96*n,742:805].astype('float32')
    return int(((a[:,:,1]>a[:,:,2]+40)&(a[:,:,1]>92)&(a[:,:,1]>a[:,:,0]+26)).sum())>330
def number(pair):
    n=clean(pair[0])
    if pair[1]>.55 and 0<=n<1000000 and n%1000==0:return n
def vote(a,atleast=1):
    c=Counter(v for v in a if v is not None);s=c.most_common()
    return s[0][0] if s and s[0][1]>=atleast and (len(s)==1 or s[0][1]>s[1][1])else None
def skill(s):
    s=norm(s)
    if len(s)<3:return None
    v=sorted([(sim(s,t),k)for k,t in SKILLS.items()],reverse=True)
    if v[0][0]>=.74 and v[0][0]>v[1][0]+.05:return v[0][1]
def parse_frame(im,words,kind,i):
    ro,sk,fee=words[:3];roundnum=re.search('[第弟]([1-4])回',norm(ro[0]))
    text=sk[0];pop=skill(text)
    cards=[]
    for j in range(1 if kind=='public'else 3):
        top,lower,pr=words[3+3*j:6+3*j]
        a=top[0]if top[1]>.50 else ''
        b=lower[0]if lower[1]>.57 else ''
        line=a+b if b and len(norm(a))>=13 and '。'not in a and len(norm(b))>=2 else a
        key=match(norm(line)) or match(norm(a))
        confirmed=mark(im,j)
        cards.append({'id':key,'price':number(pr),'given':confirmed,'value':answer_from_lines(a,b if line!=a else '',key)if confirmed or kind=='public' else None,'text':line[:45]})
    return dict(t=i+.5,round=int(roundnum[1])if roundnum else None,pop=pop,popText=text[:15],spent=number(fee),faces=faces(im),cards=cards)
def detect(engine,bv,seg):
    kind=seg['kind'];ix=picks(seg)
    if kind=='end':return []
    # Fixed budget per phase, independent of the recorder's final outcome.
    shots=[(i,img(bv,i))for i in ix if (base(bv)/(str(i)+'.jpg')).exists()]
    shots=[(i,x)for i,x in shots if x is not None]
    if not shots:return []
    boxes=[(320,14,385,40),(28,103,130,126),(643,72,746,92)]
    for j in range(1 if kind=='public'else 3):
        y=96*j
        boxes.extend([(598,109+y,809,130+y),(598,127+y,809,146+y),(640,173+y,700,196+y)])
    words=ocr(engine,[crop(im,b)for i,im in shots for b in boxes])
    return [parse_frame(im,words[j*len(boxes):(j+1)*len(boxes)],kind,i)for j,(i,im)in enumerate(shots)]
def recognize(engine,bv):
    folder=base(bv);out=folder/'timeline.json'
    if out.exists():return
    data=[]
    for seg in segments(bv):
        frames=detect(engine,bv,seg)
        if seg['kind']!='end'and not frames:continue
        data.append(dict(phase=seg['kind'],start=seg['ix'][0]+.5,finish=seg['ix'][-1]+.5,frames=frames))
    out.write_text(json.dumps(data,separators=(',',':'),ensure_ascii=False))
    print('timeline ready',bv,flush=True)
if __name__=='__main__':
    e=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1,rec_batch_num=24)
    for bv in sys.argv[1:]:recognize(e,bv)
