"""Bounded public report. Never serialize a reader, journal, OCR string or traceback."""
import time
from pathlib import Path

from profile_mode import ART

PHASES = ("buy", "lot", "pub", "gift", "bid", "settle", "history", "idle")
FLAGS = ("grid_refresh", "picker_open", "skill_transition", "unstable_grid",
         "seam_gaps", "colour_gaps", "verified_subset", "deferred_marks",
         "unverified_rare", "disputed_rare", "picture_error", "mean_pending",
         "board_pending", "stream_error", "value_conflict")
REASONS = (
    "一条轮廓覆盖多件藏品", "新旧轮廓尺寸冲突", "正在确认新轮廓和品类",
    "同一藏品的品质或品类待核对", "尺寸与物品表不符，重新读取轮廓",
    "有标记与轮廓不符", "部分轮廓颜色不清", "格线被遮挡，等待完整轮廓",
    "符合当前线索的样本太少，暂停估价", "新格盘已读，正在计算货值",
    "均价已读，正在核对可行组合", "尚未读稳轮次", "正在等候线索卡片",
    "已知藏品与图鉴冲突", "轮廓与图鉴冲突", "已知稀有藏品与本轮技能不一致",
)
MODULES = ("reader.py", "desktop_core.py", "desktop.py", "grid.py", "contours.py",
           "evidence.py", "overlays.py", "item_fingerprint.py", "clue_feedback.py",
           "bank.py", "service.py", "box_stream.py", "vision.py", "cards.py")


def error_info(exc):
    kind = type(exc).__name__
    result = dict(type=kind if kind in ("TypeError", "KeyError", "IndexError", "ValueError",
        "AttributeError", "RuntimeError", "FileNotFoundError", "OSError", "MemoryError",
        "ZeroDivisionError", "OverflowError", "AssertionError", "ImportError") else "other")
    tb = exc.__traceback__
    while tb:
        name = Path(tb.tb_frame.f_code.co_filename).name
        if name in MODULES:
            result.update(module=name, line=tb.tb_lineno)
        tb = tb.tb_next
    return result


def clue_id(reader):
    clue = reader.clue
    return clue if type(clue) is int and 1000 <= clue <= 16999 else None


def summary(reader, view):
    a = reader.audit
    phase = reader.phase
    rd = a.get("round") or reader.lastRound
    clue = clue_id(reader)
    reason = reader.issue or a.get("unstable_grid") or view.get("reason")
    runtime = view.get("gridRuntime") or a.get("grid_runtime")
    state = dict(runtime=runtime if runtime in ("cuda", "numpy-cpu") else None,
                 role="miyabi" if reader.hero == 2 else "general" if reader.hero else "unknown",
                 phase=phase if phase in PHASES else "unknown",
                 round=rd if type(rd) is int and 1 <= rd <= 4 else None,
                 clue=clue,
                 received=(phase, rd, clue) in reader.book.entries,
                 mode=view.get("mode") if view.get("mode") in ("read","wait","go","pass","stop","done") else "other",
                 tiles=len(reader.current), pictureCandidates=len(reader.identity.boxes),
                 pictureFrames=len(a.get("picture_frames") or ()),
                 locked=len(reader.identity.locked), disputed=bool(reader.grid_disputed),
                 estimate=bool(view.get("q")), calculated=bool(reader.p),
                 flags=[k for k in FLAGS if a.get(k)])
    if reason in REASONS:
        state["reason"] = reason
    elif reader.issue:
        state["reason"] = "other"
    return state


class Diagnostics:
    """One writer. The UI can export even while recognition is blocked."""
    def __init__(self):
        self.started = self.finished = self.error = None
        self.recent = ()
        self.match = self.elapsed = self.error_at = None

    def begin(self):
        self.started = time.monotonic()

    def failed(self, exc):
        self.error = error_info(exc)
        self.error_at = time.monotonic()

    def finish(self, rounds, view):
        now = time.monotonic()
        self.elapsed = round(1000*(now-self.started)) if self.started is not None else None
        self.finished = now
        self.started = None
        if not rounds.active:
            return
        if rounds.match != self.match:
            self.match = rounds.match
            self.recent = ()
        state = summary(rounds.reader, view)
        if self.recent and self.recent[-1][0] == state:
            self.recent = self.recent[:-1] + ((state, self.recent[-1][1]+1),)
        else:
            self.recent = self.recent[-4:] + ((state, 1),)

    def report(self, worker, packet):
        now = time.monotonic()
        def age(t):
            return None if t is None else max(0, round(1000*(now-t)))
        stream = worker.stream
        reader = worker.rounds.reader
        stage = getattr(reader, "diagnostic_stage", None)
        started = self.started
        return dict(iconMatching=ART, active=worker.rounds.active,
                    readerAlive=worker.thread.is_alive(), solverAlive=stream.thread.is_alive(),
                    solverError=bool(stream.error), frameAgeMs=age(packet[0] if packet else None),
                    resultAgeMs=age(self.finished), lastReadMs=self.elapsed, busyMs=age(started),
                    inFlightClue=clue_id(reader) if started is not None and stage in
                    ("grid","valuation","display","journal") else None,
                    stage=stage if started is not None and stage in
                    ("phase","read","grid","valuation","display","journal") else None,
                    lastError=self.error, errorAgeMs=age(self.error_at), recent=[dict(s, frames=n) for s,n in self.recent])
