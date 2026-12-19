"""Read only the numbered badge, not a portrait, the opener button or the other bidders."""

import cv2 as cv
import numpy as np


def badge(im, x, y, r):
    patch = im[y - r : y + r + 1, x - r : x + r + 1]
    h, s, v = cv.split(cv.cvtColor(patch, cv.COLOR_BGR2HSV))
    lit = (s >= 115) & (v >= 114)
    masks = [
        (h < 8) | (h >= 170),
        (h >= 8) & (h < 30),
        (h >= 126) & (h < 166),
        (h >= 92) & (h < 122),
    ]
    votes = [int((lit & m).sum()) for m in masks]
    n = max(votes)
    seat = votes.index(n) + 1
    # Red self badge contains a white silhouette. Reject colour washes,
    # transition frames and mixtures of two seats.
    if (
        n < (30 if seat == 1 else 47) * (r / 7) ** 2
        or n > 0.79 * lit.size
        or sum(votes) - n > n * 0.32
    ):
        return None
    if seat == 1 and np.count_nonzero((s < 85) & (v > 145)) < 6:
        return None
    mask = lit & masks[seat - 1]
    yy, xx = np.nonzero(mask)
    if abs(xx.mean() - r) > 2.6 or abs(yy.mean() - r) > 2.6:
        return None
    return seat


def zero(im, dy):
    # Red countdown panel with a white 0 and one central, tall hole.
    roi = im[116 + dy : 176 + dy, 529:579]
    b, g, r = cv.split(roi)
    if np.count_nonzero((r > 120) & (g < 105) & (b < 110)) < 800:
        return False
    contours, tree = cv.findContours(
        (roi.min(2) > 145).astype("uint8"), cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE
    )
    for i, c in enumerate(contours):
        x, y, w, h = cv.boundingRect(c)
        if not (9 <= x <= 17 and 15 <= y <= 25 and 22 <= w <= 33 and 30 <= h <= 43):
            continue
        child = int(tree[0, i, 2])
        if child >= 0:
            a, b, u, v = cv.boundingRect(contours[child])
            if (
                7 <= u <= 18
                and 17 <= v <= 30
                and abs(a + u / 2 - 26) < 4
                and abs(b + v / 2 - 38) < 5
            ):
                return True
    return False


def observe(im, phase):
    if im.shape[:2] != (480, 852):
        return {}
    if phase == "lot":
        return dict(
            leaders=[badge(im, 609, 161 + dy, 7) for dy in (0, 96, 192)],
            zero=[zero(im, dy) for dy in (0, 96, 192)],
        )
    return {}


class BidTape:
    """Retain bounded digit crops only until the settlement writer runs."""

    def __init__(self):
        self.crops = {}
        self.badges = {}
        self.decoded = {}
        self.current = None

    def observe(self, im, price):
        if not price or im.shape != (480, 852, 3):
            return {}
        patches = tuple(im[y-9:y+10,769:788].tobytes() for y in (129,176,223,271))
        self.current = patches
        if len(self.badges)<1024:
            self.badges.setdefault(patches,len(self.badges))
        tile = im[399:418,609:714].tobytes()
        if len(self.crops) < 256:
            self.crops.setdefault(tile, len(self.crops))
        return dict(price=price, ranksKey=self.badges.get(patches), attemptsKey=self.crops.get(tile))

    def leader(self, patches):
        for patch in patches:
            if patch not in self.decoded:
                image = np.frombuffer(patch,np.uint8).reshape(19,19,3)
                self.decoded[patch] = badge(image,9,9,9)
        ranks = [self.decoded[patch] for patch in patches]
        return ranks[0] if ranks[0] and ranks.count(ranks[0]) == 1 else None

    def leaders(self):
        return [self.leader(patches) for patches in self.badges]

    def decode(self):
        import re
        from .legacy import RapidOCR, ocr
        if not self.crops:
            return []
        engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, rec_batch_num=12)
        crops = list(self.crops)
        result = []
        for i in range(0,len(crops),12):
            parts = [cv.resize(np.frombuffer(t,np.uint8).reshape(19,105,3),None,
                               fx=3,fy=3,interpolation=cv.INTER_CUBIC) for t in crops[i:i+12]]
            words = ocr(engine,parts)
            if len(words)!=len(parts):
                return []
            for text, score in words:
                match = re.search(r"(?<!\d)([0-5])\s*$", text)
                result.append(int(match[1]) if match and score>.74 else None)
        return result
