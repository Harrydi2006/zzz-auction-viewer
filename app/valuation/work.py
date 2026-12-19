"""Cooperative deadlines scoped to a single optional refinement thread."""
import os
from contextvars import ContextVar
from time import monotonic

obsolete = ContextVar("obsolete", default=None)


# Only the offline benchmark entry points install this hook. The live
# sampler never reads game status or sleeps on its cancellation path.
background_gate = None
if os.getenv("AUCTION_OFFLINE_TEST") == "1":
    from game_guard import wait_idle
    background_gate = wait_idle
_next_check = 0.0


class Cancelled(Exception):
    """No partial sample or cache entry should be published."""


def checkpoint():
    global _next_check
    if background_gate is not None and monotonic() >= _next_check:
        background_gate()
        _next_check = monotonic() + 0.25
    check = obsolete.get()
    if check is not None and check():
        raise Cancelled
