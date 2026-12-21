"""Windows native counters. All queries are read-only. No third-party imports."""
import ctypes as c
import os
import time

U = c.c_uint32
Q = c.c_uint64
H = c.c_void_p
ref = c.byref


class Reading(c.Structure):
    _fields_ = [('status', U), ('number', c.c_double)]


class Counters:
    def __init__(self):
        self.pdh = c.WinDLL('pdh')
        self.query = H()
        self.keys = {}
        if self.pdh.PdhOpenQueryW(None, 0, ref(self.query)):
            return
        paths = {
            'queue': r'\System\Processor Queue Length',
            'switches': r'\System\Context Switches/sec',
            'dpc': r'\Processor(_Total)\% DPC Time',
            'interrupt': r'\Processor(_Total)\% Interrupt Time',
            'pageIn': r'\Memory\Pages Input/sec',
            'commit': r'\Memory\% Committed Bytes In Use',
            'committed': r'\Memory\Committed Bytes',
            'limit': r'\Memory\Commit Limit',
            'diskWait': r'\PhysicalDisk(_Total)\Avg. Disk sec/Transfer',
            'diskQueue': r'\PhysicalDisk(_Total)\Current Disk Queue Length',
            'diskIO': r'\PhysicalDisk(_Total)\Disk Bytes/sec',
            'performanceLimit': r'\Processor Information(_Total)\% Performance Limit',
            'limitFlags': r'\Processor Information(_Total)\Performance Limit Flags',
            'frequency': r'\Processor Information(_Total)\Processor Frequency',
            'performance': r'\Processor Information(_Total)\% Processor Performance',
        }
        for n in range(os.cpu_count() or 0):
            paths[str(n)] = fr'\Processor Information(0,{n})\% Processor Time'
        for name,path in paths.items():
            counter = H()
            if not self.pdh.PdhAddEnglishCounterW(self.query,path,0,ref(counter)):
                self.keys[name] = counter
        self.pdh.PdhCollectQueryData(self.query)

    def read(self):
        if not self.keys or self.pdh.PdhCollectQueryData(self.query):
            return {}
        result = {}
        for name,h in self.keys.items():
            value = Reading()
            if not self.pdh.PdhGetFormattedCounterValue(h,0x200 | 0x8000,None,ref(value)):
                if value.status in (0,1) and 0<=value.number<1e20:
                    result[name] = round(value.number,7)
        result['logical'] = [result.pop(str(i),None) for i in range(os.cpu_count() or 0)]
        return result


class ProcessEntry(c.Structure):
    _fields_ = [('size',U),('usage',U),('pid',U),('heap',H),('module',U),
                ('threads',U),('parent',U),('priority',U),('flags',U),('exe',c.c_wchar*260)]


class ThreadEntry(c.Structure):
    _fields_ = [('size',U),('usage',U),('tid',U),('pid',U),('base',U),('delta',U),('flags',U)]


def entries(handle, entry, first, next_fn):
    row = entry()
    row.size = c.sizeof(row)
    fn = first
    while fn(handle,ref(row)):
        yield row
        row.size = c.sizeof(row)
        fn = next_fn


class ProcessTree:
    """Thread time deltas include only the viewer PID and its descendants."""
    def __init__(self):
        k = self.k = c.WinDLL('kernel32')
        for f in (k.CreateToolhelp32Snapshot,k.OpenThread,k.OpenProcess):
            f.restype = H
        self.last = {}
        self.at = None

    def read(self,pid):
        k = self.k
        snap = H(k.CreateToolhelp32Snapshot(2|4,0))
        if snap.value == H(-1).value:
            return {}
        try:
            parents = {r.pid:r.parent for r in entries(snap, ProcessEntry,
                        k.Process32FirstW,k.Process32NextW)}
            if pid not in parents:
                self.last.clear()
                return {}
            ids = {pid}
            while True:
                added = {i for i,p in parents.items() if p in ids and i not in ids}
                if not added:
                    break
                ids.update(added)
            current = {}
            skipped = 0
            for r in entries(snap, ThreadEntry,k.Thread32First,k.Thread32Next):
                if r.pid not in ids:
                    continue
                h = H(k.OpenThread(0x0800,0,r.tid))
                if not h:
                    skipped += 1
                    continue
                try:
                    start,stop,system,user = Q(),Q(),Q(),Q()
                    if k.GetThreadTimes(h,ref(start),ref(stop),ref(system),ref(user)):
                        current[r.pid,r.tid,start.value] = (system.value+user.value)/1e7
                    else:
                        skipped += 1
                finally:
                    k.CloseHandle(h)
        finally:
            k.CloseHandle(snap)
        now = time.monotonic()
        data = dict(processes=len(ids),threads=len(current),missed=skipped)
        if self.at and now>self.at:
            busy = {key:max(0,(value-self.last[key])/(now-self.at))
                    for key,value in current.items() if key in self.last}
            if busy:
                key = max(busy,key=busy.get)
                data.update(cores=round(sum(busy.values()),3),hot=round(busy[key]*100,1),
                            tid=key[1],pid=key[0],children=round(sum(
                            v for k,v in busy.items() if k[0]!=pid),3))
        self.last,self.at=current,now
        return data


class Nvidia:
    """First GPU from the locally installed driver, no process launch per tick."""
    def __init__(self):
        api = self.api = c.CDLL(os.path.join(os.environ['SystemRoot'],'System32','nvml.dll'))
        self.device = H()
        if api.nvmlInit_v2():
            raise OSError('NVML unavailable')
        if api.nvmlDeviceGetHandleByIndex_v2(0,ref(self.device)):
            api.nvmlShutdown()
            raise OSError('NVML unavailable')

    def read(self):
        out = {}
        def get(name,value,*params):
            fn = getattr(self.api,'nvmlDeviceGet'+name,None)
            return fn and fn(self.device,*params,ref(value))==0
        name = c.create_string_buffer(128)
        if not self.api.nvmlDeviceGetName(self.device,name,128):
            out['name']=name.value.decode(errors='replace')
        util = (U*2)()
        if get('UtilizationRates',util):
            out.update(usage=util[0],bus=util[1])
        mem = (Q*3)()
        if get('MemoryInfo',mem):
            out.update(total=mem[0]//1048576,used=mem[2]//1048576)
        for key,func,args,scale in [('sm','ClockInfo',(1,),1),('vramClock','ClockInfo',(2,),1),
                                    ('power','PowerUsage',(),1000),('cap','EnforcedPowerLimit',(),1000),
                                    ('temp','Temperature',(0,),1),('pstate','PerformanceState',(),1)]:
            v=U()
            if get(func,v,*args):
                out[key]=round(v.value/scale,2)
        flags=Q()
        if get('CurrentClocksEventReasons',flags) or get('CurrentClocksThrottleReasons',flags):
            out.update(powerCap=bool(flags.value & 4),thermal=bool(flags.value & 0x60),
                       slow=bool(flags.value & 8),flags=hex(flags.value))
        return out


def topology():
    # Windows CPU Set records have a variable stride. Offsets below are
    # Group, LogicalProcessorIndex, CoreIndex, EfficiencyClass, AllFlags.
    fn = c.windll.kernel32.GetSystemCpuSetInformation
    size = U()
    fn(None,0,ref(size),None,0)
    buf=c.create_string_buffer(size.value)
    if not fn(buf,size,ref(size),None,0):
        return []
    rows=[]
    pos=0
    raw=buf.raw
    while pos+20<=size.value:
        stride=int.from_bytes(raw[pos:pos+4],'little')
        if stride<20:
            break
        if not any(raw[pos+4:pos+8]) and not any(raw[pos+12:pos+14]):
            rows.append([raw[pos+14],raw[pos+15],raw[pos+18],raw[pos+19]&1])
        pos+=stride
    return rows


class Recorder:
    """One independent, best-effort hardware timeline per live match."""

    def __init__(self, folder, game, tick, version):
        import threading
        self.path = folder / "performance" / (game + ".jsonl")
        self.tick, self.version = tick, version
        self.frame = None
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.run, name="match-performance", daemon=True)
        self.thread.start()

    def mark(self, seq, phase, rd, ms, audit, model):
        b = audit.get("sampling") or {}
        self.frame = dict(seq=seq, phase=phase, round=rd, frameMs=ms,
                          transition=bool(audit.get("transition")),
                          modelBatches=(model.get("progress") or {}).get("batches"),
                          sampling=b)

    def run(self):
        import json
        from contextlib import ExitStack, suppress
        try:
            self.path.parent.mkdir(exist_ok=True)
            with ExitStack() as stack:
                out = stack.enter_context(self.path.open("x", encoding="utf8", buffering=1))
                sources = {}
                with suppress(Exception):
                    tree = ProcessTree()
                    sources["app"] = lambda: tree.read(os.getpid())
                with suppress(Exception):
                    pdh = Counters()
                    if pdh.query:
                        stack.callback(pdh.pdh.PdhCloseQuery, pdh.query)
                        sources["os"] = pdh.read
                with suppress(Exception):
                    nv = Nvidia()
                    stack.callback(nv.api.nvmlShutdown)
                    sources["gpu"] = nv.read
                header = dict(game=self.path.stem, version=self.version, event="start", at=time.time())
                with suppress(Exception):
                    header["topology"] = topology()
                print(json.dumps(header), file=out)
                while not self.stop.is_set():
                    start = time.monotonic()
                    row = dict(self.frame or {}, event="sample", t=round((start-self.tick)*1000))
                    for key, read in sources.items():
                        try:
                            row[key] = read()
                        except Exception as e:
                            row[key+"Error"] = type(e).__name__
                    row["costMs"] = round(1000*(time.monotonic()-start),1)
                    print(json.dumps(row, allow_nan=False, separators=(",",":")), file=out)
                    self.stop.wait(2)
        except Exception as e:
            self.error = type(e).__name__
