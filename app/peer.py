"""Loopback only. The existing user SSH session transports data, never Python objects."""

import base64
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
import secrets
import socket
import sys
import threading
import time
import zlib

APP = Path(__file__).resolve().parent
MAX_WORKERS = 10
LIMIT = 2**21
STRIDE = 7919
# Windows starts at 3000001 and advances by STRIDE. Separate residue forever.
FIRST = 3003960


def fingerprint():
    from viewer_version import VERSION

    h = hashlib.sha256(VERSION.encode())
    for p in sorted(APP.rglob("*"), key=lambda p: p.as_posix()):
        if p.suffix in (".py", ".json", ".npz") and p.is_file():
            h.update(p.relative_to(APP).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def plain(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def encode(obj):
    return (
        json.dumps(obj, default=plain, separators=(",", ":"), allow_nan=False).encode()
        + b"\n"
    )


def record_fault(path, stage, exc, **fields):
    """Bounded diagnostics. Never log tokens, job data or exception messages."""
    try:
        if path.exists() and path.stat().st_size > 256 * 1024:
            path.replace(path.with_suffix(".previous"))
        with path.open("ab") as log:
            log.write(encode(dict(at=time.time(), stage=stage, error=type(exc).__name__,
                                  errno=getattr(exc, "errno", None), **fields)))
    except OSError:
        pass


class FrameTooLarge(ValueError):
    pass


class TruncatedFrame(EOFError):
    pass


def read(f):
    line = f.readline(LIMIT + 1)
    if not line:
        raise EOFError()
    if len(line) > LIMIT:
        raise FrameTooLarge()
    if not line.endswith(b"\n"):
        raise TruncatedFrame()
    return line


def freeze(x):
    return tuple(map(freeze, x)) if isinstance(x, list) else x


def describe(job):
    _, ev, b, prices, market, menu = job
    # Reconstruct only the numerical priors actually available at this turn.
    # Replace match names with order-preserving local indices.
    rows = None
    if market is not None and menu:
        ids = {k: i for i, k in enumerate(sorted(set(k for k, _ in market.rows)))}
        rows = [
            (
                ids[k],
                {
                    f: t[f]
                    for f in (
                        "price",
                        "mean",
                        "stage",
                        "own",
                        "reply",
                        "next",
                        "linked",
                    )
                    if f in t
                },
            )
            for k, t in market.rows
        ]
    return dict(
        room=b.room,
        integerBid=bool(menu == "first" and getattr(b,"integer_bid",False)),
        streamSignature=getattr(b, "stream_signature", None),
        evidence=[ev.closed, ev.tiles, ev.facts, ev.bias, ev.confirmed, ev.reveal],
        scene=getattr(ev, "scene", ""),
        cluePaths=getattr(b, "clue_paths", ()) if menu else (),
        boxLaw=getattr(b,"box_law",None),
        pressure=getattr(b,"pressure",None),
        pressureRedraw=getattr(b,"pressure_redraw",True),
        hybrid=getattr(b,"hybrid_rows",None),
        empirical=(b.empirical_prior.v, b.empirical_prior.scale)
                  if hasattr(b, "empirical_prior") else None,
        jointTemperature=getattr(b,"joint_temperature",False),
        sizeFreq=b.layout.freq if hasattr(b, "_size_base") else None,
        profiles=b.layout.profiles,
        counts=getattr(b.layout, "local_counts", ()),
        s=getattr(b.layout, "s_counts", ()),
        tail=getattr(b, "tail_history", None),
        ratio=getattr(b, "item_log_ratio", None),
        prior=getattr(b, "prior_sample", None),
        shapes=list(b.shape_value.items()) if menu else [],
        prices=prices,
        rows=rows,
        menu=menu,
    )


def restore(data, generation):
    import numpy as np
    from game_rules import VENUES, WEALTHY, NEWCOMER_RULES
    from valuation.bank import Bank
    from valuation.service import Evidence
    from selection_evidence import Reveal
    from decision.opponents import Model
    from decision.venue_market import NewcomerMarket, WealthyMarket

    room = data["room"]
    if room not in VENUES:
        raise ValueError("unknown venue")
    b = Bank(room=room)
    b.integer_bid = data.get("integerBid") is True and data.get("menu") == "first"
    b.stream_signature = freeze(data.get("streamSignature"))
    if data.get("pressure") is not None:
        from valuation.pressure import bind
        bind(b, data["pressure"])
        b.pressure_redraw = data.get("pressureRedraw", True) is True
    if data.get("boxLaw") is not None:
        law=data["boxLaw"]
        if room != WEALTHY.name or law["room"] != room:
            raise ValueError("box prior venue mismatch")
        b.box_law=law
    b.clue_paths = freeze(data.get("cluePaths", ()))
    if room == WEALTHY.name and data.get("empirical") is not None:
        from valuation.empirical import Empirical
        b.empirical_prior = Empirical(*data["empirical"])
    if room==WEALTHY.name and data.get("hybrid") is not None:
        b.hybrid_rows=freeze(data["hybrid"])
    if data.get("sizeFreq") is not None:
        from copy import copy
        rate = np.asarray(data["sizeFreq"], dtype=float)
        if (room != WEALTHY.name or rate.shape != b.layout.freq.shape
                or not np.all(np.isfinite(rate)) or np.any(rate < 0) or not rate.sum()):
            raise ValueError("invalid size prior")
        b.joint_temperature = room == WEALTHY.name and data.get("jointTemperature") is True
        b._size_base = b.layout
        b.layout = copy(b.layout)
        b.layout.freq = rate
    b.layout.profiles = list(freeze(data["profiles"]))
    b.layout.local_counts = freeze(data["counts"])
    b.layout.s_counts = freeze(data["s"])
    b.tail_history = freeze(data["tail"])
    if data["ratio"] is not None:
        b.item_log_ratio = np.array(data["ratio"], float)
        b.prior_sample = freeze(data["prior"])
    if data["shapes"]:
        b.shape_value = {k: np.array(a, dtype=np.int64) for k, a in data["shapes"]}
    closed, tiles, facts, bias, confirmed, reveal = freeze(data["evidence"])
    scene = data.get("scene", "")
    if not isinstance(scene, str):
        raise ValueError("invalid calibration stage")
    if scene:
        from valuation.scene_live import PROFILES
        if room != WEALTHY.name or scene not in PROFILES:
            raise ValueError("invalid calibration stage")
    ev = Evidence(closed, tiles, facts, bias, confirmed, Reveal(*reveal), scene)
    model = None
    if data["rows"] is not None:
        cls = {WEALTHY.name: WealthyMarket, NEWCOMER_RULES.name: NewcomerMarket}.get(
            room, Model
        )
        model = cls(data["rows"])
    return generation, ev, b, freeze(data["prices"]), model, freeze(data["menu"])


def pack(result):
    import numpy as np

    part,quotes=result
    if len(part) == 1 and not quotes:
        return [part[0]]
    evidence = []
    if isinstance(part[-1],dict) and "logEvidence" in part[-1]:
        evidence = [part[-1]]
        part = part[:-1]
    sig, v, w, ds, ls, c=part[:6]
    buf = np.asarray(v, "<i8").tobytes() + np.asarray(w, "<f8").tobytes() + c.tobytes()
    if len(part)>6:
        buf+=np.asarray(part[6],"<f8").tobytes()
    return [
        sig,
        len(v),
        ds,
        ls,
        quotes,
        base64.b64encode(zlib.compress(buf, 1)).decode(),
    ]+list(part[7:])+evidence


def unpack(payload, ids, *, require_prior=False):
    import numpy as np

    if len(payload) == 1:
        sig = freeze(payload[0])
        if (not require_prior or not isinstance(sig, tuple) or len(sig) != 13
                or not isinstance(sig[0], str) or sig[-1] is not False):
            raise ValueError("invalid prior rejection")
        hash(sig)
        return (sig,), {}
    evidence=()
    if isinstance(payload[-1],dict) and "logEvidence" in payload[-1]:
        z=payload[-1]["logEvidence"]
        if type(z) not in (float,int) or not -10000 < z < 10000:
            raise ValueError("invalid batch evidence")
        evidence=({"logEvidence":float(z)},)
        payload=payload[:-1]
    sig, n, ds, ls, quotes, data = payload[:6]
    if len(payload) not in (6,7,8) or (len(payload)>=7 and not isinstance(payload[6],str)):
        raise ValueError("invalid paired result")
    width=29 if len(payload)>=7 else 21
    sig = freeze(sig)
    if (
        type(n) != int
        or not 0 < n <= 200000
        or len(sig) != 13
        or not isinstance(sig[0], str)
    ):
        raise ValueError("invalid header")
    hash(sig)
    if bool(evidence) != sig[0].endswith(("/mass-smc","/mass-dp")):
        raise ValueError("batch evidence and solver mismatch")
    if not isinstance(sig[3], (bool, type(None))) or not all(
        type(sig[i]) is bool for i in (1, 6, 7, 8, 9, 10, 11, 12)
    ):
        raise ValueError("invalid flags")
    if not (0 < ds <= 1.000001 and 0 < ls <= 1.000001):
        raise ValueError("invalid moments")
    dec = zlib.decompressobj()
    raw = dec.decompress(base64.b64decode(data, validate=True), width * n + 1)
    if not dec.eof or dec.unused_data or len(raw) != width * n:
        raise ValueError("invalid array size")
    v = np.frombuffer(raw, "<i8", n)
    w = np.frombuffer(raw, "<f8", n, n * 8)
    c = np.frombuffer(raw, "u1", 5 * n, n * 16).reshape(5, n)
    if (
        v.min() < 0
        or v.max() > 10**10
        or not np.isfinite(w).all()
        or w.min() <= 0
        or abs(w.sum() - 1) > 1e-7
    ):
        raise ValueError("invalid posterior")
    q = {}
    for key, (cap, why, meta) in quotes.items():
        k = int(key)
        if k not in ids or not isinstance(why, str) or not math.isfinite(cap):
            raise ValueError("invalid quote")
        if meta is not None and not isinstance(meta, dict):
            raise ValueError("invalid precision")
        if meta and not math.isfinite(meta.get("pairedDelta", cap)):
            raise ValueError("invalid gain")
        if meta and "_capTable" in meta:
            prob, delta, table = meta["_capTable"]
            table = np.asarray(table,float)
            if (table.ndim != 2 or table.shape[1]!=121 or not 4<=table.shape[0]<=205
                    or not np.isfinite(table).all() or table[0].min()<0
                    or not np.isclose(table[0].sum(),1.) or not 0<=prob<=1
                    or not math.isfinite(delta)):
                raise ValueError("invalid cap table")
            meta["_capTable"]=(prob,delta,table)
        if meta and "_countPolicy" in meta:
            tables = {
                int(stage): np.array(a, float)
                for stage, a in meta["_countPolicy"].items()
            }
            if any(
                a.ndim != 2 or a.shape[1] != 121 or not np.isfinite(a).all()
                for a in tables.values()
            ):
                raise ValueError("invalid count policy")
            meta["_countPolicy"] = tables
        q[k] = cap, why, meta
    part=(sig,v,w,ds,ls,c)
    if width==29:
        base=np.frombuffer(raw,"<f8",n,n*21)
        if not np.isfinite(base).all() or base.min()<=0 or abs(base.sum()-1)>1e-7:
            raise ValueError("invalid control weights")
        part+=(base,payload[6])
        if len(payload) == 8:
            meta = payload[7]
            if (not isinstance(meta, dict) or meta.get("mode") not in ("shadow", "on")
                    or any(type(meta.get(k)) is not int or not 0 <= meta[k] <= 10**10
                           for k in ("base", "proposed"))):
                raise ValueError("invalid price preference")
            part += (dict(mode=meta["mode"], base=meta["base"], proposed=meta["proposed"]),)
    return part+evidence,q


class Link:
    """A bounded, independent queue. No network I/O on recognition or sampling threads."""

    def __init__(self, stream, path):
        self.stream = stream
        self.path = Path(path)
        self.inbox = Queue(32)
        self.stop = threading.Event()
        self.last = 0
        self.limit = 0
        self.resources = {}
        self.serial = 0
        self.session = secrets.token_hex(16)
        self.error = None
        self.stage = "listen"
        self.drops = 0
        self.last_fault = None
        self.thread = threading.Thread(target=self.run, daemon=True, name="mac-link")
        self.thread.start()

    def failure(self, exc):
        self.error = type(exc).__name__
        self.drops += 1
        self.last_fault = dict(at=time.time(), stage=self.stage, error=self.error)
        record_fault(self.path.with_suffix(".events"), self.stage, exc, drops=self.drops)

    def run(self):
        entry = None
        try:
            digest = fingerprint()
            token = secrets.token_hex(32)
            with socket.socket() as server:
                server.bind(("127.0.0.1", 0))
                server.listen(1)
                server.settimeout(0.5)
                entry = encode(dict(port=server.getsockname()[1], token=token))
                tmp = self.path.with_suffix(".tmp")
                tmp.write_bytes(entry)
                os.replace(tmp, self.path)
                while not self.stop.is_set():
                    try:
                        sock, _ = server.accept()
                    except socket.timeout:
                        continue
                    try:
                        with sock, sock.makefile("rb") as f:
                            self.stage = "auth"
                            sock.settimeout(8)
                            auth = json.loads(read(f))
                            if (
                                not secrets.compare_digest(auth["token"], token)
                                or auth["digest"] != digest
                            ):
                                raise ValueError("version")
                            self.connected(sock, f, auth.get("heartbeat") == 1)
                    except Exception as exc:
                        self.failure(exc)
                    finally:
                        self.last = 0
        except Exception as exc:
            self.failure(exc)
        finally:
            try:
                if entry and self.path.read_bytes() == entry:
                    self.path.unlink()
            except Exception:
                pass

    def connected(self, sock, f, heartbeat=False):
        previous = None
        outstanding = set()
        s = self.stream

        def send(response):
            self.stage = "send"
            if heartbeat:
                response["gameActive"] = bool(getattr(s, "game_active", False))
            data = encode(response)
            if len(data) > LIMIT:
                raise FrameTooLarge()
            sock.sendall(data)

        while not self.stop.is_set():
            self.stage = "receive"
            request = json.loads(read(f))
            if heartbeat and request.get("ping") is True:
                self.last = time.monotonic()
                send({"pong": True})
                continue
            self.stage = "request"
            self.limit = max(0, min(MAX_WORKERS, int(request["limit"])))
            data = request.get("resources") or {}
            reason = data.get("reason")
            self.resources = dict(reason=reason) if isinstance(reason, str) and len(reason)<=24 else {}
            for field in ("load", "own", "idlePct", "pMs", "eMs", "windowMs"):
                val = data.get(field)
                if type(val) in (int, float) and 0 <= val <= 1000000:
                    self.resources[field] = val
            self.last = time.monotonic()
            self.error = None
            req = s.request
            latest = getattr(s, "latest", None)
            if (
                not req
                or (not req[1] and req[2] != "first")
                or (req[2] == "first" and latest and latest[0] == req[3][0])
                or self.last - s.last > 1
                or not self.limit
                or not getattr(s, "peer_enabled", True)
            ):
                previous = None
                outstanding.clear()
                send({})
                continue
            job = req[3]
            stamp = self.session + "-" + str(job[0])
            response = {"stamp": stamp, "seeds": []}
            if previous != stamp or request.get("stamp") != stamp:
                outstanding.clear()
                self.stage = "describe"
                response["job"] = describe(job)
                previous = stamp
            else:
                for seed, payload in request.get("results", []):
                    if type(seed) is not int or seed not in outstanding:
                        continue
                    outstanding.remove(seed)
                    # The sender retired every seed in this frame. Even if
                    # the inbox fills, release the rest or slots leak forever.
                    if req[2] == "first":
                        # Only replay issued seeds. Never trust a peer price.
                        if type(payload) is bool:
                            try:
                                self.inbox.put_nowait((job[0], (seed, payload)))
                            except Full:
                                pass
                        continue
                    if payload is None or self.inbox.full():
                        continue
                    self.stage = "unpack"
                    result = unpack(payload, job[-1][1] if job[-1] else (),
                                    require_prior=isinstance(req[1], tuple) and req[1][-1])
                    try:
                        self.inbox.put_nowait((job[0], result))
                    except Full:
                        continue
            while len(outstanding) < self.limit and not self.inbox.full():
                seed = FIRST + STRIDE * self.serial
                self.serial += 1
                outstanding.add(seed)
                response["seeds"].append(seed)
            if s.request is not req:
                response = {}
            send(response)

    def drain(self, generation):
        for _ in range(8):
            try:
                stamp, result = self.inbox.get_nowait()
            except Empty:
                break
            if generation == stamp:
                yield result

    def status(self):
        return dict(
            connected=time.monotonic() - self.last < 4 and bool(self.last),
            limit=self.limit,
            resources=self.resources,
            error=self.error, drops=self.drops, lastFault=self.last_fault,
        )


def relay(path):
    # Invoked via the user's SSH account. No listener on the LAN.
    stage = "endpoint"
    try:
        entry = json.loads(Path(path).read_bytes())
        stage = "loopback"
        with socket.create_connection(("127.0.0.1", entry["port"]), timeout=6) as sock:
            f = sock.makefile("rb")
            stage = "handshake"
            auth = json.loads(read(sys.stdin.buffer))
            sock.sendall(encode(dict(token=entry["token"], digest=auth["digest"],
                                     heartbeat=auth.get("heartbeat"))))
            while True:
                stage = "ssh-input"
                data = read(sys.stdin.buffer)
                stage = "viewer-exchange"
                sock.sendall(data)
                response = memoryview(read(f))
                stage = "ssh-output"
                while response:
                    written = sys.stdout.buffer.write(response)
                    if not written:
                        raise BrokenPipeError()
                    response = response[written:]
                sys.stdout.buffer.flush()
    except (OSError, EOFError, ValueError, KeyError) as exc:
        record_fault(Path(path).with_suffix(".relay.events"), stage, exc)
        raise SystemExit(1) from None


if __name__ == "__main__":
    relay(sys.argv[1])
