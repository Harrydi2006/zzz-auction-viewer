"""Read-only recheck of archived grid recognition, with original timing and context.
Replays every earlier grid input for the selected frame. No window capture or actions.
"""
from pathlib import Path
import json,argparse,sys
from collections import Counter
import numpy as np
import cv2 as cv
import grid_archive as archive
from journal import ROOT,NAME

def rerun(reader,phase,ctx,pic):
    # Only the crop is real. The board reader never sees future tiles,
    # settlement data, or the recorded result as a substitute for recognition.
    frame=np.zeros((480,852,3),dtype=np.uint8)
    frame[105:405,118:478]=pic
    reader.options(ctx['role'],'auto')
    if ctx.get('refresh'):reader.refresh_grid()
    reader.phase=phase
    reader.hero=ctx['hero']
    reader.lastRound=ctx['previous']
    reader.room=ctx['room']
    reader.audit=dict(offers=ctx['offers'],spent=ctx['spent'])
    reader.facts={int(k):v for k,v in ctx['facts'].items()}
    reader.book.entries={tuple(k):{} for k in ctx['book']}
    reader.p={} if ctx['estimated'] else None
    if not ctx['cache']:reader.final_grid=None
    reader._prepare_grid(frame,ctx['r'],ctx['detected'],ctx['ref'],ctx['now'])
    return archive.observed(reader)

def replay(folder,game,focus=None,span=2000,export=None,compare=True):
    if not NAME.fullmatch(game):raise ValueError('invalid game')
    if focus is not None:
        t=next((row[1] for row in archive.timeline(folder,game) if row[0]==focus),None)
        if t is None:raise ValueError('没有此帧')
        begin=t-span;end=t+span
    else:begin=0;end=10**12
    if compare:
        from reader import Reader
        reader=Reader()
    if export is not None:
        export=Path(export);export.mkdir(exist_ok=False,parents=False)
    flags=Counter();changes=[];errors=[];total=0;tested=0;warmup=0;missing=0
    with archive.open_read(folder,game) as db:
        for seq,ms,phase,r,flag,ctx,crop in archive.frames(db):
            if ms>end:break
            result=None
            if compare and ctx:
                try:result=rerun(reader,phase,ctx,crop)
                except Exception as e:errors.append([seq,type(e).__name__])
            if ms<begin:
                warmup+=1;continue
            total+=1
            if flag:flags[flag]+=1
            if export is not None:
                (export/f'{seq:06d}_{ms:07d}_{phase}.png').write_bytes(cv.imencode('.png',crop)[1].tobytes())
            if compare:
                if not ctx or 'result' not in ctx:missing+=1;continue
                if result is None:continue
                tested+=1
                if result!=ctx['result']:
                    changes.append(dict(seq=seq,ms=ms,phase=phase,was=ctx['result'],now=result))
    return dict(game=game,frames=total,warmup=warmup,retested=tested,skipped=missing,
                flags=dict(flags),errors=errors,changed=len(changes),differences=changes)

def main():
    p=argparse.ArgumentParser(description='按日志局号复核 12×10 拍卖格盘')
    p.add_argument('game',nargs='?')
    p.add_argument('--root',type=Path,default=ROOT,help='日志目录，包含 grids 子目录')
    p.add_argument('--list',action='store_true')
    p.add_argument('--seq',type=int,help='以日志帧号为中心')
    p.add_argument('--around',type=float,default=2,help='前后各多少秒')
    p.add_argument('--export',type=Path,help='将选定格盘导出到新目录')
    p.add_argument('--verify-only',action='store_true',help='只解码并检查 CRC')
    p.add_argument('--full',action='store_true',help='输出识别差异详情')
    a=p.parse_args()
    if not 0<=a.around<=3600:p.error('时间范围无效')
    games=sorted((f.stem for f in (a.root/'grids').glob('*.sqlite3') if NAME.fullmatch(f.stem) and not f.is_symlink()),reverse=True)
    if a.list:
        for name in games:
            rows=archive.timeline(a.root,name)
            print(name,len(rows),dict(Counter(t[4] for t in rows if t[4])))
        return
    if not games:p.error('暂无拍卖格盘')
    result=replay(a.root,a.game or games[0],a.seq,int(a.around*1000),a.export,not a.verify_only)
    if not a.full:
        result['differentSeq']=[z['seq'] for z in result.pop('differences')[:30]]
    print(json.dumps(result,ensure_ascii=False))
    if result['errors']:sys.exit(2)
if __name__=='__main__':main()

