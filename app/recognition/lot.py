"""The green badge also appears on a pending bid. Keep it out of the receipts."""

from game_rules import CARDS


class Lot:
    def __init__(self):
        self.round = None
        self.prices = {}
        self.last = {}
        self.baseline = None
        self.payment = None
        self.result = None
        self.solo = None
        self.labels = None
        self.opening = {}
        self.uncertain = False
        self.leading = None
        self.over = None

    def observe(self, r, offers, spent, previous, book, audit):
        if self.round != r:
            self.__init__()
            self.round = r
            self.baseline = previous if previous is not None else spent
        labels = tuple(c["id"] for c in offers)
        live = labels == self.labels and all(labels) and len(set(labels)) == 3
        self.labels = labels
        paid = spent is not None and self.baseline is not None and spent > self.baseline
        marked = [(i, c) for i, c in enumerate(offers) if c["given"] and c["id"]]
        new_payment = (spent, labels, marked[0][0]) if paid and len(marked) == 1 else None
        solo = (
            (marked[0][0], marked[0][1]["id"])
            if len(marked) == 1 and sum(map(bool, labels)) == 1
            else None
        )
        for i, c in enumerate(offers):
            key = i, c["id"]
            if not c["id"]:
                continue
            price = c.get("price")
            if c["given"]:
                # A public reveal can persist under the new heading.
                carried = (
                    c.get("source") == "pub" or ("pub", r, c["id"]) in book.entries
                ) and key not in self.prices
                # For a number card, the written answer is itself a receipt.
                # A visual card needs repeated higher spend, or a repeated
                # isolated result plus the corresponding increase.
                answer = CARDS[c["id"]]["f"] == 8 and c.get("amount") is not None
                paid_result = new_payment and (
                    new_payment == self.payment or solo == self.solo == key
                )
                if not carried and (answer or paid_result):
                    self.result = key
                if carried or self.result == key:
                    c["price"] = None
                    continue
                c.update(given=False, pending=True)
                audit["lot_pending"] = i + 1
                self.leading = (key, price or self.prices.get(key))
                self.over = None
            # Button changes alone never identify the bidder. A new
            # price after a recommendation may be our own bid.
            if price and all(labels) and len(set(labels)) == 3:
                initial = self.opening.setdefault(key, price)
                if price > initial:
                    self.uncertain = True
            if price and key in self.prices and price < self.prices[key]:
                # A price never ticks backwards in a single lot. Withdraw
                # the action while digits are moving, without caching the dip.
                c["price"] = None
                audit["lot_retry"] = i + 1
            elif price and live and not c.get("pending") and self.last.get(key) == price:
                # Accept a rising button immediately after two agreeing
                # crops. Only use a repeated value as the monotonic floor.
                self.prices[key] = price
            self.last[key] = c.get("price")
        if self.result:
            self.leading = None
        if self.leading and not marked:
            key, old = self.leading
            i, token = key
            price = offers[i].get("price") if live and labels[i] == token else None
            # Losing the badge by itself may just be a dark frame. Require
            # a higher repeated quote as well before releasing the slot.
            if old and price and price > old and self.over == price:
                self.leading = None
                self.uncertain = False
                self.opening = {
                    (j, o["id"]): o["price"] for j, o in enumerate(offers) if o.get("price")
                }
            self.over = price
        if self.leading:
            audit["lot_lock"] = self.leading[0][0] + 1
        if self.uncertain and not self.result:
            audit["lot_owner_unknown"] = True
        self.payment = new_payment
        self.solo = solo
        audit["lot_live"] = live
        return live

    def publish(self, view, audit):
        """Do not redirect a possibly leading player to another card."""
        slot = audit.get("lot_lock") or audit.get("lot_pending")
        if not slot and not audit.get("lot_owner_unknown"):
            return view
        # A rising price alone censors ownership, not the relative value
        # of the offers. Retain a conditional ranking, never a click or
        # a spend instruction. An actual badge takes precedence.
        preferred = view.get("slot")
        passing = view.get("mode")=="pass"
        for k in ("slot", "lotOffer", "lotLimit"):
            view.pop(k, None)
        if view.get("partialPrices") and not slot:
            view.update(mode="read", lotWatch=True, reason="仅比较已报价卡 · 已领拍勿换卡")
            return view
        view.update(
            mode="read", lotWatch=True, title="核对线索报价", reason="等候三张价格读全"
        )
        if slot:
            view.pop("partialSlot", None)
            view.update(
                lotPending=slot, title=f"第 {slot} 张 · 竞价中", reason="等待确认，勿重复出价或切换"
            )
            if self.leading and self.labels and self.labels[slot - 1] == self.leading[0][1]:
                view["lotLimit"] = view["cards"][slot - 1].get("budget")
        elif view.get("lotUncertain"):
            view.update(title="收益未定",reason="报价在误差范围内 · 已领拍勿加")
        elif preferred and not view.get('partial') and audit.get("lot_live"):
            view.update(lotPriority=preferred,title=f"未领拍优先第 {preferred} 张",
                        reason="按上限减当前报价排序 · 已领拍勿换卡")
        elif passing and not view.get('partial'):
            view.update(lotSkip=True,title="三张均不跟",reason="当前报价已达到各自上限")
        elif (audit.get("lot_live") and not audit.get("lot_retry")
              and len(view.get("cards", ())) == 3 and all(c.get("fee") for c in view["cards"])):
            view.update(lotOwnerUnknown=True, title="领拍状态待确认",
                        reason="三张报价已读 · 已领拍勿加价或换卡")
        return view
