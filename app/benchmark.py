"""Manual single-process valuation reference. No match or local history as input."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

lock=threading.Lock()


def clean(value):
    if not isinstance(value,dict) or value.get('protocol')!='cpu-1':return {}
    keys=('medianMs','samplesPerSec','effectivePerSec')
    if not all(type(value.get(k)) in (int,float) and 0<=value[k]<=100000000 for k in keys):return {}
    return dict(protocol='cpu-1',**{k:value[k] for k in keys})


def measure():
    from infer import Bank
    from game_rules import WEALTHY
    from valuation.service import Evidence
    bank=Bank(room=WEALTHY.name)
    evidence=Evidence.capture('',[dict(x=0,y=0,w=2,h=2,q='A'),dict(x=2,y=0,w=1,h=1,q='B'),
                                  dict(x=3,y=0,w=2,h=1,q='C')],{8201:32},(0,0.))
    times=[]
    count=effective=0
    for i in range(6):
        start=time.perf_counter()
        p=evidence.estimate(bank,(),None,224,seed=259831+i,recover=False)
        elapsed=time.perf_counter()-start
        if i:
            times.append(elapsed)
            count+=len(p['v'])
            effective+=float(p['ess'])
    return dict(protocol='cpu-1',medianMs=round(1000*statistics.median(times),1),
                samplesPerSec=round(count/sum(times),1),effectivePerSec=round(effective/sum(times),1))


def run(log):
    if not lock.acquire(False):return {},409
    try:
        if log.file:return {},409
        original=log.id
        exe=Path(sys.executable)
        if exe.name.lower()=='pythonw.exe':
            exe=exe.with_name('python.exe')
        command=[str(exe),'-I','-B','-X','utf8',str(Path(__file__).resolve())]
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
            end=time.monotonic()+30
            while proc.poll() is None:
                if log.file or original!=log.id or time.monotonic()>end:
                    proc.kill()
                    return {},409 if log.file or original!=log.id else 504
                time.sleep(.1)
            if proc.returncode:return {},500
            result=clean(json.loads(proc.stdout.read()))
            if not result:return {},500
            if log.file or original!=log.id:return {},409
            log.benchmark=result
            return result,200
    except (OSError,ValueError):
        return {},500
    finally:
        lock.release()


if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    print(json.dumps(measure(),allow_nan=False))
