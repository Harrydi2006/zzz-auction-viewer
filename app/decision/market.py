"""Public-room price anchors. Parameters are hypotheses, not game odds."""
import numpy as np
import json
from game_rules import P
# Post-adjustment price anchors for cold starts only. A last-visible bid
# is never logged as a confirmed reply or counted as an additional game.
_seed=json.loads((P.parent/"trained/priors.json").read_text(encoding="utf8"))["rooms"]["大众场"]
MARKET=np.repeat(*np.asarray(_seed["prices"],dtype=int).T)
CENTER=float(np.median(MARKET))
WIDTH=max(60000.,float(MARKET.std()))

def willingness(anchor,estimate,value,stage,attention):
    """A bounded value reaction on top of the room's absolute price scale.

    Rivals have noisy estimates of their own. On R2 the common signal is
    crude; a rare high draw should not also hand them its exact price.
    Late information can make them more sensitive. A separate tail in
    the planner allows occasional bids unrelated to the merchandise.
    """
    late=np.clip((np.asarray(stage)-2)*.5,0.,1.)
    public=CENTER+np.clip(estimate-CENTER,-2*WIDTH,2*WIDTH)
    # Proxy the information shared with others by only a fraction of our
    # signal. A smooth response keeps an expensive box from moving every
    # opponent's budget up by the full increase in item prices.
    signal=.30*public+.70*CENTER
    seen=signal+(.14+.60*late)*(value-signal)
    limit=WIDTH*(1.25+late)
    return anchor+attention*limit*np.tanh((seen-anchor)/limit)
