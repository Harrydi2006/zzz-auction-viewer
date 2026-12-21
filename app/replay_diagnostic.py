"""Offline only. Replay selected evidence, without opening or training on a local journal."""
import argparse
import json
from pathlib import Path
import sys
import time

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

from game_rules import CARDS, CATS, VENUES, txt
from grid_geometry import free_mask
from diagnostics import REASONS, FLAGS
from match_diagnostic import (FORMAT, LIMIT, CLOSED, SCENES, board, facts, number,
                              integer, choice, card_id, objects, PHASES)
from selection_evidence import Reveal

STAGES=dict(buy='选购',pub='公示',lot='线索竞拍',gift='赠礼',bid='终拍',settle='结算',idle='过渡',history='记录')


def load(path):
    with path.open('rb') as f:
        raw=f.read(LIMIT+1)
    if len(raw)>LIMIT:
        raise ValueError('诊断包过大')
    data=json.loads(raw)
    if type(data) is not dict or data.get('format')!=FORMAT:
        raise ValueError('诊断包格式不符')
    rows,inputs=data.get('frames'),data.get('inputs')
    if not (type(rows) is list and 0<len(rows)<=60000 and type(inputs) is list
            and 0<len(inputs)<=6000 and all(type(i) is dict for i in inputs)):
        raise ValueError('缺少有效帧或输入')
    prev=0
    for r in rows:
        if (type(r) is not dict or not integer(r.get('seq')) or r['seq']<=prev
                or integer(r.get('input'),len(inputs)-1) is None
                or type(r.get('flags')) is not list):
            raise ValueError('帧索引无效')
        prev=r['seq']
    return data


def request(item):
    room=choice(item.get('venue'),VENUES)
    tiles=board(item.get('tiles'))
    values=facts(item.get('facts'))
    closed=choice(item.get('closed'),CLOSED)
    if not room or item.get('conflict') or tiles is None or values is None or closed is None:
        raise ValueError('场次、线索或格盘缺失或冲突')
    free_mask(tiles)
    for k,v in values.items():
        if CARDS[int(k)]['args'][0] in (1,3) and integer(v,120) is None:
            raise ValueError('件数或占格不合法')
    cats=item.get('categories')
    if type(cats) is not list or len(cats)>6 or not all(c in CATS for c in cats):
        raise ValueError('品类错误')
    from valuation.service import Evidence
    evidence=Evidence.capture(closed,tiles,{int(k):v for k,v in values.items()},(0,0.),
        confirmed=item.get('confirmed') is True,
        reveal=Reveal(tuple(cats),item.get('randomGrades') is True),
        scene=choice(item.get('scene'),SCENES) or '')
    return room,evidence


def solve(item):
    from decision.opponents import Ledger as Opponents
    from item_prior import Ledger
    from infer import Bank
    from valuation.service import supported
    room,e=request(item)
    bank=Bank(room=room)
    Ledger().before('99999999-000000',room).apply(bank)
    market=Opponents(VENUES[room]).before('')
    start=time.perf_counter()
    post=e.estimate(bank,(),market,seed=259831)
    ms=round((time.perf_counter()-start)*1000,1)
    return ms, list(map(round,post['q'])) if supported(post) else None


def wait_span(rows):
    best=(0,None)
    start=None
    for r in rows:
        if not any(k in r['flags'] for k in ('board_pending','mean_pending')) or integer(r.get('t')) is None:
            start=None
            continue
        if start is None:
            start=r
        span=r['t']-start['t']
        if best[1] is None or span>best[0]:
            best=span,start
    return best


def show(x):
    return '未知' if x is None else str(x)


def analyze(data,seq=None,summary=False):
    frames,inputs=data['frames'],data['inputs']
    def item(r):
        return inputs[r['input']]
    def label(r):
        s=item(r)
        phase=STAGES.get(choice(s.get('phase'),PHASES),'未知')
        return f"#{r['seq']}  第{show(integer(s.get('round'),4))}轮 {phase}  +{show(integer(r.get('t')))} ms"
    def timing(r):
        return '  '.join(f'{k} {show(integer(r.get(f)))}' for k,f in
                         [('处理','ms'),('OCR','ocr'),('格盘','grid'),('估值调用','valuationCallMs'),('显示延迟','latency')])
    version=data.get('version')
    import re
    if not isinstance(version,str) or not re.fullmatch(r'v?\d{1,5}(?:\.\d{1,5}){0,2}',version):
        version='未知'
    print(f"原日志 {version}  共 {len(frames)} 帧，{len(inputs)} 组输入，跳过 {show(integer(data.get('skipped')))} 条")
    if data.get('status')!='ended':
        print('对局仍在写入或记录未正常结束，仅分析已保存部分。')
    seen=set()
    for r in frames:
        s=item(r)
        for c in objects(s.get('receipts'))+objects(s.get('offers')):
            k=card_id(c.get('id'))
            if not k or ('given' in c and not c.get('given')):
                continue
            rd=integer(c.get('sourceRound') or c.get('round') or s.get('round'),4)
            if (rd,k) not in seen:
                print(f"  #{r['seq']} 第{show(rd)}轮  {k} {txt(k)}")
                seen.add((rd,k))
    slow=max(frames,key=lambda r:integer(r.get('ms')) or 0)
    print('原机最慢帧',label(slow),timing(slow),'ms')
    jobs=[r for r in frames if type(r.get('sampling')) is dict and number(r['sampling'].get('meanJobMs')) is not None]
    if jobs:
        high=max(jobs,key=lambda r:r['sampling']['meanJobMs'])
        print('后台任务平均耗时峰值',label(high),high['sampling']['meanJobMs'],'ms')
    span,waiting=wait_span(frames)
    if waiting:
        print('连续等待估值最长的一段从',label(waiting),'开始，已观察到',span,'ms')
    if summary:
        return
    if seq is not None:
        selected=[r for r in frames if r['seq']==seq]
        if not selected:
            raise ValueError('没有该帧')
    else:
        candidates=[r for r in frames if choice(item(r).get('venue'),VENUES)
                    and item(r).get('phase') in ('buy','lot','pub','bid','gift')
                    and not item(r).get('conflict') and item(r).get('tiles') is not None
                    and item(r).get('facts') is not None and item(r).get('closed') is not None]
        if not candidates:
            print('没有足够的估值输入，保留时间线分析。')
            return
        selected=[max(candidates,key=lambda r:integer(r.get('ms')) or 0)]
        if waiting and waiting in candidates and waiting['input']!=selected[0]['input']:
            selected.append(waiting)
    print('重算使用当前版本、固定种子和默认先验，不含本机历史、画面识别和后台连续采样。')
    for r in selected:
        s=item(r)
        print(label(r),show(choice(s.get('venue'),VENUES)),timing(r),'ms')
        flags=[k for k in FLAGS if k in r['flags']]
        if flags or r.get('issue'):
            print('  状态',choice(r.get('issue'),REASONS) or '待核对',*flags)
        values=facts(s.get('facts'))
        if values is not None:
            print('  数值线索', '，'.join(f'{txt(int(k))} {v}' for k,v in values.items()) or '无')
        if s.get('confirmed') is None:
            print('  原日志未记录本帧估值确认标记，按未确认处理。')
        try:
            ms,q=solve(s)
            original=r.get('q')
            median=number(original[2]) if type(original) is list and len(original)==4 else None
            print(f'  本机重算 {ms} ms，原中位数 {show(median)}，重算中位数 {q[2] if q else "样本不足"}')
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,RuntimeError):
            print('  本帧输入不完整、冲突或无法求解，未得到重算值。')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('file',type=Path)
    parser.add_argument('--seq',type=int,help='指定帧序号')
    parser.add_argument('--summary',action='store_true',help='只看原机时间线')
    args=parser.parse_args()
    try:
        analyze(load(args.file),args.seq,args.summary)
    except (OSError,ValueError,KeyError,TypeError,RecursionError):
        sys.exit('无法读取该诊断包或帧序号，请检查文件和版本。')
