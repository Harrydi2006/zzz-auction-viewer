"""Yield offline tests to real games. No process discovery or suspension."""

import json
import os
import plistlib
import sys
import time
from pathlib import Path


def source():
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"]) / "AuctionViewerStandalone/native/status.json"
    if sys.platform == "darwin":
        plist = Path.home() / "Library/LaunchAgents/local.auctionviewer.sampler.plist"
        if plist.exists():
            folder = Path(plistlib.loads(plist.read_bytes())["WorkingDirectory"])
            return folder / "game.json"
    return None


def busy():
    try:
        path = source()
        if path is None:
            return False
        if path.name == "game.json":
            # Pre-heartbeat workers only publish a coarse service status.
            if not path.exists():
                status = path.with_name("status.json")
                if not status.exists():
                    return True
                old = json.loads(status.read_bytes())
                return old.get("state") != "idle" or int(old["version"][1:]) >= 116
            state = json.loads(path.read_bytes())
            return state.get("active") is not False or time.time() - state["at"] > 4
        if not path.exists():
            return path.parent.exists()
        state = json.loads(path.read_bytes())
        return state.get("state") != "closed" and state.get("active") is not False
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        plistlib.InvalidFileException,
    ):
        return True


def wait_idle(check=busy, grace=4.0, interval=0.35):
    if not check():
        return False
    print(
        "Game active or status unavailable. Pausing offline test.",
        file=sys.stderr,
        flush=True,
    )
    since = None
    while True:
        time.sleep(interval)
        if check():
            since = None
        elif since is None:
            since = time.monotonic()
        elif time.monotonic() - since >= grace:
            print(
                "Game idle. Resuming offline test. Discard interrupted timings.",
                file=sys.stderr,
                flush=True,
            )
            return True


def protect_sampling():
    """Only enable in a benchmark interpreter, including its spawned workers."""
    from valuation import work

    wait_idle()
    work.background_gate = wait_idle
