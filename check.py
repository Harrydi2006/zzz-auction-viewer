"""Local smoke tests using only packaged templates. Never connects to the game."""

import os
import sys
import tempfile
from pathlib import Path


def check():
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "app"))
    import numpy as np
    import reader, journal, details
    from scan import ref
    from game_rules import VENUES
    from decision.final import ceiling, break_even
    from item_prior import Ledger
    from manifest import refs
    from decision.bid_ev import auction
    from decision.opponents import Ledger as Opponents
    from recognition.legacy import board

    with tempfile.TemporaryDirectory() as tmp:
        log = journal.Journal(tmp)
        log.begin()
        assert not log.failed and log.settlement_image is None
        log.finish("manual")
    r = reader.Reader()
    assert r.stage(np.zeros((480, 852, 3), dtype=np.uint8)) == "idle"
    for sec, phase in zip(
        [118, 142, 164, 240, 274, 630], ["buy", "pub", "lot", "bid", "settle", "settle"]
    ):
        assert r.stage(ref(sec)) == phase
    board([ref(118)])
    assert len(refs()) == 355
    assert len(details.page()) > 1000
    assert len(r.ocr(ref(118), [(465, 16, 516, 34)])) == 1
    print("OCR, panel, stage templates and catalogue OK")
    for room, rules in VENUES.items():
        b = reader.Bank(room=room)
        Ledger().before("99999999-000000", room)
        p = reader.Evidence.capture("", [], {}, (0, 0.0)).estimate(
            b, (), Opponents(rules).before("")
        )
        assert np.isclose(p["w"].sum(), 1)
        bid = ceiling(float(p["v"] @ p["w"]), rules)
        assert bid and rules.legal_price(bid) and 0 <= break_even(p, bid, 0, rules) <= 1
        policy = auction(
            p, 0, min(rules.max_bid, rules.start + 20 * rules.increment), 3
        )["policy"]
        assert policy and all(
            not d["bid"] or rules.legal_price(d["bid"]) for d in policy.values()
        )
        print("Venue OK", rules.increment, bid, len(policy))
    if os.name == "nt":
        import desktop, tkinter as tk

        root = tk.Tk()
        root.withdraw()
        strip = desktop.Strip(root, lambda *args: None)
        strip.compact("Self-test", False)
        assert strip.photo is not None
        root.destroy()
        print("Native overlay render OK")


if __name__ == "__main__":
    import hashlib

    base = Path(__file__).resolve().parent
    for line in (base / "assets.sha256").read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        path = base / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise SystemExit("Missing or changed resource: " + name)
    if "--assets" not in sys.argv:
        check()
