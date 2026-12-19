"""Lossless auction-board journal. Board, timer and selected gift-card crops only.
One independently recoverable SQLite file per match. No network operations."""
import json,os,re,shutil,sqlite3,threading,time,zlib
from queue import Queue,Empty,Full
from pathlib import Path
from contextlib import contextmanager,closing
import numpy as np

PHASES=('buy','pub','lot','bid','gift')
GIFT_SHAPE=(80,256,3)
SHAPE=(300,360,3)
N=300*360*3
RESERVE=2*1024**3
KEY_SPAN=48
NAME=re.compile(r'[0-9]{8}-[0-9]{6}-[0-9a-f]{8}')

def file_for(folder,game):
    if not NAME.fullmatch(game):raise ValueError('invalid game')
    parent=Path(folder)/'grids'
    path=parent/(game+'.sqlite3')
    if parent.is_symlink() or path.is_symlink() or getattr(parent,'is_junction',lambda:False)():
        raise ValueError('link')
    return path

def tag(state,out):
    a=state['observed']
    if out.get('error'):return '识别异常'
    if a.get('seam_gaps') and a.get('colour_gaps'):return '颜色不清、格线遮挡'
    if a.get('seam_gaps'):return '格线遮挡'
    if a.get('colour_gaps'):return '颜色不清'
    if a.get('disputed_rare'):return '稀有标记冲突'
    if a.get('skill_transition'):return '技能切换'
    if a.get('picker_open'):return '表情面板遮挡 · 保留已确认格盘'
    if a.get('retained_sticker'):return '表情遮挡 · 其余格盘未变'
    if a.get('unstable_grid') or state.get('issue'):
        return str(a.get('unstable_grid') or state['issue'])[:64]
    if a.get('unverified_rare') or a.get('deferred_marks') or out.get('subsetNote'):return '标记待核'
    if a.get('retained_during_highlight') or a.get('retained_boundaries'):return '高亮遮挡'
    if a.get('replaced_boundaries') or a.get('replaced_weak_marks'):return '轮廓变更'
    if out.get('mode')=='wait':return '等待读数'
    return ''

def suspect_cells(a):
    cells={int(n) for s in a.get('seam_gaps',[]) for n in s['cells']}
    cells.update(int(c['x']+12*c['y']) for c in a.get('colour_gaps',[]))
    return sorted(j for j in cells if 0<=j<120)

def shape_signature(ts):
    return sorted([[t.get(k) for k in ('x','y','w','h','q','c','region')] for t in ts],
                  key=lambda t:(t[1],t[0]))

def observed(reader):
    return dict(tiles=shape_signature(reader.current),closed=reader.skill.closed,
        issue=reader.issue,unstable=reader.audit.get('unstable_grid'),
        subset=reader.audit.get('verified_subset'),cells=suspect_cells(reader.audit),
        icons=sorted([list(k)+[int(v[0])] for k,v in reader.identity.locked.items()]))

class Writer:
    def __init__(self,folder,game):
        self.folder=Path(folder);self.game=game
        self.q=Queue(maxsize=80);self.stop=threading.Event()
        self.gift_last={}
        self.gift_count={}
        self.gift_saved=self.gift_dropped=0
        self.seen=0;self.saved=0;self.dropped=0;self.error=''
        self.worker=threading.Thread(target=self.run,name='AuctionBoardArchive',daemon=True)
        self.worker.start()
    def status(self):
        return dict(seen=self.seen,saved=self.saved,dropped=self.dropped,error=self.error,
                    giftSaved=self.gift_saved,giftDropped=self.gift_dropped)

    def gift(self,seq,ms,r,im,probe):
        # Record the failure path too. A missing title must not prevent capture.
        if (self.stop.is_set() or r not in (2,3,4) or im.shape!=(480,852,3)
                or im.dtype!=np.uint8 or probe.get("phase") not in ("idle","buy","lot","pub")):
            return
        status=probe.get("status","unknown")
        bucket=(r,status)
        limit=20 if status=="no_title" else 32
        if self.gift_count.get(bucket,0)>=limit:
            return
        interval=1200 if status=="no_title" else 500
        if ms-self.gift_last.get(bucket,-interval)<interval:
            return
        if self.q.qsize()>=60:
            self.gift_dropped+=1
            return
        try:
            # No player names, portrait strip, wallet, chat or desktop.
            patch=im[96:176,580:836].copy()
            self.q.put_nowait(("gift_crop",seq,ms,r,dict(probe),patch))
            self.gift_last[bucket]=ms
            self.gift_count[bucket]=self.gift_count.get(bucket,0)+1
        except Full:
            self.gift_dropped+=1

    def submit(self,seq,ms,phase,r,im,flag,cells,context):
        if phase not in PHASES or self.stop.is_set():return
        self.seen+=1
        if self.error:self.dropped+=1;return
        if im.dtype!=np.uint8 or im.shape!=(480,852,3):
            self.dropped+=1;return
        # No reference to the full window is kept by the queue.
        try:
            if not flag and self.q.qsize()>=64:raise Full
            pic=im[105:405,118:478].copy()
            clock=im[18:41,409:439].copy() if phase in ('buy','lot','bid') else None
            self.q.put_nowait((seq,ms,phase,r,flag,cells,context,pic,clock))
        except Full:self.dropped+=1
    def finish(self):
        self.stop.set()
        try:self.q.put_nowait(None)
        except Full:pass
        self.worker.join(2.5)
        if self.worker.is_alive():self.error='写入超时'
        if self.saved!=self.seen:self.dropped=max(self.dropped,self.seen-self.saved)
        return self.status()
    def run(self):
        try:
            f=file_for(self.folder,self.game)
            f.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            if shutil.disk_usage(f.parent).free<RESERVE:
                self.error='磁盘空间不足';return
            # Do not append a new session to an existing game, even after a crash.
            with f.open('xb'):pass
            with closing(sqlite3.connect(f,timeout=1,isolation_level=None)) as db:
                db.execute('PRAGMA journal_mode=WAL')
                db.execute('PRAGMA synchronous=NORMAL')
                db.execute('PRAGMA user_version=1')
                db.execute('CREATE TABLE frames(seq INTEGER PRIMARY KEY,ms INTEGER,phase TEXT,round_no INTEGER,flag TEXT,cells TEXT,ctx TEXT,base INTEGER,crc INTEGER,pixels BLOB)')
                db.execute('CREATE TABLE gift_cards(seq INTEGER PRIMARY KEY,ms INTEGER,round_no INTEGER,probe TEXT,crc INTEGER,pixels BLOB)')
                db.execute('CREATE TABLE clocks(seq INTEGER PRIMARY KEY,pixels BLOB)')
                last=None;key=0;previous=None;last_check=time.monotonic()
                while True:
                    try:item=self.q.get(timeout=.4)
                    except Empty:
                        if self.stop.is_set():break
                        continue
                    if item is None:break
                    if time.monotonic()-last_check>3:
                        if shutil.disk_usage(f.parent).free<RESERVE:
                            self.error='磁盘空间不足';return
                        last_check=time.monotonic()
                    if item[0]=="gift_crop":
                        _,seq,ms,r,probe,pic=item
                        db.execute("INSERT INTO gift_cards VALUES(?,?,?,?,?,?)",
                                   (seq,ms,r,json.dumps(probe),zlib.crc32(pic),zlib.compress(pic,1)))
                        self.gift_saved+=1
                        continue
                    seq,ms,phase,r,flag,cells,ctx,pic,clock=item
                    # Keyframes also start each phase, incident and gap in capture.
                    if (last is None or seq-key>=KEY_SPAN or previous[0]+1!=seq
                            or previous[1:3]!=(phase,r) or (flag and flag!=previous[3])):
                        key=seq
                        data=zlib.compress(pic,1)
                    else:
                        data=b'' if np.array_equal(pic,last) else zlib.compress(np.bitwise_xor(pic,last),1)
                    meta=json.dumps(ctx,ensure_ascii=False,separators=(',',':'),allow_nan=False) if ctx else None
                    db.execute('INSERT INTO frames VALUES(?,?,?,?,?,?,?,?,?,?)',
                        (seq,ms,phase,r,flag,json.dumps(cells),meta,key,zlib.crc32(pic),data))
                    if clock is not None:
                        db.execute('INSERT INTO clocks VALUES(?,?)',(seq,zlib.compress(clock,1)))
                    self.saved+=1
                    last=pic;previous=(seq,phase,r,flag)
        except Exception as e:
            self.error='格盘写入失败 · '+type(e).__name__

@contextmanager
def open_read(folder,game):
    path=file_for(folder,game)
    if not path.is_file():raise FileNotFoundError(game)
    with closing(sqlite3.connect(path.absolute().as_uri()+'?mode=ro',uri=True,timeout=.4))as db:
        db.execute('PRAGMA query_only=ON')
        if db.execute('PRAGMA user_version').fetchone()[0]!=1:raise ValueError('格盘版本不支持')
        yield db

def timeline(folder,game):
    try:
        with open_read(folder,game)as db:
            return [[seq,ms,phase,r,flag,json.loads(cells)] for seq,ms,phase,r,flag,cells in
                    db.execute('SELECT seq,ms,phase,round_no,flag,cells FROM frames ORDER BY seq')]
    except FileNotFoundError:return []

def decode(data):
    unpack=zlib.decompressobj()
    raw=unpack.decompress(data,N+1)
    if len(raw)!=N or not unpack.eof or unpack.unused_data:raise ValueError('无效格盘')
    return np.frombuffer(raw,dtype=np.uint8).reshape(SHAPE)

def frames(db,first=1,last=2147483647):
    start=db.execute('SELECT base FROM frames WHERE seq>=? ORDER BY seq LIMIT 1',(first,)).fetchone()
    if not start:return
    if start[0]<1:raise ValueError('无效起点')
    current=None;base=0;prev=-1
    for seq,ms,phase,r,flag,ctx,k,crc,data in db.execute(
            'SELECT seq,ms,phase,round_no,flag,ctx,base,crc,pixels FROM frames WHERE seq BETWEEN ? AND ? ORDER BY seq',(start[0],last)):
        if k==seq:
            current=decode(data);base=k
        elif current is None or prev+1!=seq or base!=k or not 0<seq-k<KEY_SPAN:
            raise ValueError('格盘帧链不完整')
        elif data:current=np.bitwise_xor(current,decode(data))
        if zlib.crc32(current)!=crc:raise ValueError('格盘校验失败')
        prev=seq
        if seq>=first:yield seq,ms,phase,r,flag,(json.loads(ctx) if ctx else None),current

def image(folder,game,seq):
    if type(seq)!=int or not 0<seq<=2147483647:raise ValueError('帧号无效')
    with open_read(folder,game)as db:
        for row in frames(db,seq,seq):return row[-1]
    raise LookupError('没有此帧')


def gift_cards(db):
    """Original timestamps. Older archives contain no card images."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gift_cards'").fetchone():
        return
    n=int(np.prod(GIFT_SHAPE))
    for seq,ms,r,probe,crc,payload in db.execute("SELECT * FROM gift_cards ORDER BY seq"):
        decoder=zlib.decompressobj()
        raw=decoder.decompress(payload,n+1)
        if len(raw)!=n or not decoder.eof or decoder.unused_data or zlib.crc32(raw)!=crc:
            raise ValueError("赠礼截图校验失败")
        yield seq,ms,r,json.loads(probe),np.frombuffer(raw,np.uint8).reshape(GIFT_SHAPE)


class SettlementImage:
    """Keep one original client image, independently of OCR and stock extraction."""
    def __init__(self):
        self.image = None
        self.previous = None
        self.best = None
        self.first = self.last = None

    def observe(self, stamp, small, client):
        # Called only for confirmed settlement UI while the WGC frame is valid.
        import cv2 as cv
        if self.last is not None and stamp - self.last < .12:
            return
        self.last = stamp
        if self.first is None:
            self.first = stamp
        board = cv.cvtColor(small[129:358,393:667], cv.COLOR_BGR2GRAY)
        stable = self.previous is not None and np.mean(cv.absdiff(board, self.previous) > 12) < .04
        self.previous = board
        # Prefer post-animation stable frames. Do not replace a clear
        # board with a transient fade; latest wins within the same tier.
        clarity = cv.Laplacian(board, cv.CV_32F).var()
        score = (stamp - self.first >= .35 and stable, stable, stamp)
        if self.best is not None and (score < self.best or clarity < self.sharpness * .65):
            return
        self.image = client.copy()
        self.best = score
        self.sharpness = clarity

    def save(self, folder, key):
        if self.image is None:
            return
        import cv2 as cv
        if not NAME.fullmatch(key):
            raise ValueError("invalid game")
        root = folder / "settlements"
        root.mkdir(exist_ok=True)
        if root.is_symlink() or shutil.disk_usage(root).free < RESERVE:
            raise OSError("settlement archive unavailable")
        dest = root / (key + ".png")
        if dest.exists():
            return
        # WGC is BGRA. Ignore the unused alpha channel, never rescale or redact RGB.
        ok, data = cv.imencode(".png", self.image[:, :, :3], [cv.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError("PNG encoding failed")
        tmp = dest.with_suffix(".png.tmp")
        with tmp.open("xb") as f:
            f.write(data)
        os.replace(tmp, dest)
        self.image = None
