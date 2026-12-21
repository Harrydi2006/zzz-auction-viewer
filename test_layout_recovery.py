"""Recovery retains price evidence, closed grades, geometry and cancellation."""

from unittest.mock import patch

import numpy as np
from game_rules import ITEMS, WEALTHY
from valuation.bank import Bank
from valuation.layout_check import packed
from valuation.ordered import SearchExhausted
from valuation.service import Evidence, supported
from valuation.work import Cancelled, obsolete


ROOM = WEALTHY.name
C, B, A, S = [
    next(j for j, (g, c, w, h, p) in enumerate(ITEMS) if g == q and w == h == 1)
    for q in "CBAS"
]


def recovery():
    bank = Bank(room=ROOM)
    tiles = [dict(x=0, y=0, w=1, h=1, q="C"), dict(x=1, y=0, w=1, h=1, q="B")]
    e = Evidence.capture("CB", tiles, {8202: 1}, (0, 0.0))
    assert e.confirmed
    ids = np.tile(np.array([C, B, A, S], np.uint16), (120, 1))
    result = dict(
        source=Bank(ids, room=ROOM),
        at=np.tile(np.arange(4), (120, 1)),
        w=np.ones(120) / 120,
        layouts=10,
        ess=120,
        ordered=True,
    )
    for error in (SearchExhausted("limit"), dict(ess=3), None):
        with patch("valuation.service.compute", side_effect=[error, result]) as solve:
            obs = Evidence.capture("CB", tiles, {}, (0, 0.0))
            p = obs.estimate(bank, (), None)
            assert p["layoutRecovery"] and supported(p) and obs.confirmed
            assert [call.kwargs["confirmed"] for call in solve.call_args_list] == [
                True,
                False,
            ]
    with patch(
        "valuation.service.compute", side_effect=[SearchExhausted("limit"), result]
    ) as solve:
        assert e.estimate(bank, (), None)["layoutRecovery"] == "limit"
        a, b = solve.call_args_list
        assert a.args[1:4] == b.args[1:4] and a.kwargs["seed"] == b.kwargs["seed"]
    for failure in (ValueError("clue conflict"), Cancelled()):
        with patch("valuation.service.compute", side_effect=failure) as solve:
            try:
                e.estimate(bank, (), None)
            except type(failure):
                pass
            else:
                raise AssertionError("swallowed error")
            assert solve.call_count == 1
    with patch(
        "valuation.service.compute",
        side_effect=[SearchExhausted("limit"), dict(result, at=result["at"] + 1)],
    ):
        try:
            e.estimate(bank, (), None)
        except SearchExhausted:
            pass
        else:
            raise AssertionError("invalid recovery geometry")
    token = obsolete.set(lambda: True)
    try:
        with patch(
            "valuation.service.compute", side_effect=SearchExhausted("limit")
        ) as solve:
            try:
                e.estimate(bank, (), None)
            except Cancelled:
                pass
            else:
                raise AssertionError("recovery after cancellation")
            assert solve.call_count == 1
    finally:
        obsolete.reset(token)


def empty_partition():
    from valuation.neutral import partition

    # Two six-cell price pivots cover 12 of the remaining 15 A cells.
    # No random choices remain. Only the exactly satisfied case is legal.
    assert partition([], {}, {2: 3}, [0] * 5, [], 0.7, None) == 0
    assert partition([], {}, {2: 0}, [0] * 5, [], 0.7, None) == 0.7
    assert partition([], {}, {}, [0] * 5, [], 0.7, None) == 0.7


def geometry():
    # Both 64-bit words, zero-weight invalid rows, padding, and overflow.
    ids = np.full((3, 98), C, dtype=np.uint16)
    ids[:, -1] = len(ITEMS)
    at = np.tile(np.arange(98, dtype=np.int16), (3, 1))
    at[:, -1] = -1
    p = dict(source=Bank(ids, room=ROOM), at=at, w=np.array([0.4, 0.6, 0.0]))
    at[2, :] = 0
    assert packed(p)
    for bad in (0, 96, 97, 120, -1):
        at[0, 64] = bad
        assert not packed(p)
    at[0, 64] = 64
    assert packed(p)
    p["w"] = np.zeros(3)
    assert not packed(p)


def stream():
    from types import SimpleNamespace
    import box_stream

    bank = Bank(room=ROOM)
    e = Evidence.capture("CB", [dict(x=0, y=0, w=1, h=1, q="C")], {}, (0, 0.0))
    ids = np.tile(np.array([C, A, S], np.uint16), (120, 1))
    p = dict(
        source=Bank(ids, room=ROOM),
        at=np.tile(np.arange(3), (120, 1)),
        w=np.ones(120) / 120,
        layouts=10,
        ess=120,
        ordered=True,
    )
    job = (19, e, bank, (), None, "first")
    with patch.object(box_stream, "epoch", SimpleNamespace(value=19), create=True):
        with patch(
            "valuation.service.compute", side_effect=[SearchExhausted("limit"), p]
        ) as solve:
            recovered = box_stream.sample(job, 38121, 224)
            assert recovered["layoutRecovery"] == "limit"
            assert [x.kwargs["n"] for x in solve.call_args_list] == [224, 224]
            assert [x.kwargs["seed"] for x in solve.call_args_list] == [38121, 38121]
        with patch("valuation.service.compute", return_value=p) as solve:
            assert box_stream.sample(job, 38121, 224) is p
            assert solve.call_count == 1 and "layoutRecovery" not in p
    assert not hasattr(bank, "stream_retry")
    with patch("valuation.service.compute", return_value=None) as solve:
        assert e.estimate(bank, (), None, recover=False) is None
        assert solve.call_count == 1


if __name__ == "__main__":
    recovery()
    empty_partition()
    geometry()
    stream()
    print("Confirmed layout recovery and empty grade partition OK")
