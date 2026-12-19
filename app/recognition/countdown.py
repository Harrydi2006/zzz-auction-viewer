"""Menu clock, read from the timer digits in a normalized frame."""

import re

import numpy as np

CLOCK = ((410, 20, 438, 38), (409, 18, 439, 41))


def eight(pixels):
    """A centered single digit with two enclosed, vertically aligned holes."""
    from scan import cv
    votes=0
    for level in (150, 175, 195):
        mask=(pixels>level).astype(np.uint8)
        contours,hierarchy=cv.findContours(mask,cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        roots=[i for i,h in enumerate(hierarchy[0]) if h[3]<0 and cv.boundingRect(contours[i])[3]>=7]
        if len(roots)!=1:
            continue
        i=roots[0]
        x,y,w,h=cv.boundingRect(contours[i])
        if not (5<=w<=13 and 9<=h<=18 and abs(x+w/2-pixels.shape[1]/2)<=3):
            continue
        holes=[cv.boundingRect(contours[j]) for j,v in enumerate(hierarchy[0]) if v[3]==i]
        if len(holes)==2:
            (a,b,c,d),(e,f,g,k)=sorted(holes,key=lambda z:z[1])
            if abs(a+c/2-e-g/2)<=2 and b+d/2<y+h/2<f+k/2 and f-b>=3:
                votes+=1
    return votes>=2


def zero_digit(pixels):
    """Centered single zero, with two sides and an open middle across rows."""
    if pixels.shape!=(20,24):
        return False
    votes=0
    for level in (105,145,185):
        mask=pixels>level
        if mask[3:17,[2,3,4,19,20,21]].sum()>=4:
            continue
        # A tall central hole distinguishes 0 from 6/8/9. Check both caps
        # as well to exclude two separate strokes during a transition.
        middle=mask[7:12]
        if (mask[3:6,10:15].sum()>=8 and mask[13:16,10:15].sum()>=8
                and middle[:,11:13].sum()<=1
                and middle[:,7:11].any(1).all() and middle[:,14:18].any(1).all()):
            votes+=1
    return votes>=2


class Countdown:
    def __init__(self):
        self.last = None
        self.at = None
        self.pending = None
        self.last_read = None
        self.verified = None
        self.patch = None
        self.result = None

        self.source="missing"

    def observe(self, im, ocr, now, *, menu=False):
        # Avoid running OCR on repeated frames or the animated ring.
        pixels=im[19:39,412:436].max(axis=2)
        patch = pixels[2:18,1:23] > 122
        # Zero only withdraws actions. Never synthesize a positive digit
        # from elapsed time. A later extension still needs confirmation.
        if zero_digit(pixels):
            if self.last!=0:self.at=now
            self.last=self.result=0
            self.last_read=self.verified=now
            self.patch=patch.copy()
            self.pending=None
            self.source="zero"
            return 0
        if (
            self.last_read is not None
            and now - self.last_read < 0.10
            and self.patch is not None
            and np.array_equal(patch, self.patch)
        ):
            return self.result
        if (
            self.result is not None
            and self.patch is not None
            and np.count_nonzero(patch != self.patch) < 4
            and now - self.at < 1.20
        ):
            self.verified = now
            return self.result
        if menu and self.last_read is not None and now-self.last_read<(.14 if self.pending else .25):
            if self.patch is not None and np.count_nonzero(patch!=self.patch)>=4:
                self.result=None
                self.source="missing"
            return self.result
        self.last_read = now
        self.patch = patch.copy()
        # A single centered digit leaves the outer columns empty.
        # Keep a wide vote even on singletons so clipping a 1 cannot
        # silently turn 18 or 10 into an actionable 8 or 0.
        ink=pixels[3:17]>145
        single=ink[:,7:17].sum()>=12 and ink[:,[2,3,4,19,20,21]].sum()<4
        boxes=(CLOCK[0],(416,20,433,38)) if single else CLOCK
        words = ocr(im, boxes)
        self.source="digits" if single else "ocr"
        # A clock gap is not itself a reading. Require both pixel topology
        # and two frames, and never contradict a confident numeric result.
        if (single and self.last==9 and now-self.at<2.3 and
                not any(q>=.78 and s.strip().isdigit() for s,q in words)
                and eight(pixels)):
            words=[("8",.9)]
            self.source="glyph"
        result=self.confirm(words,now)
        if result is None:self.source="missing"
        return result

    def confirm(self, words, now):
        readings = [
            int(s.strip())
            for s, q in words
            if q >= 0.78
            and re.fullmatch(r"[0-9]{1,2}", s.strip())
            and int(s.strip()) <= 30
        ]
        self.result = None
        if not readings or len(set(readings)) != 1:
            self.pending = None
            return
        val = readings[0]
        jump = self.at is not None and (
            val > self.last or self.last - val > int(now - self.at) + 2
        )
        repeated = (
            self.pending is not None
            and self.pending[0] == val
            and 0 < now - self.pending[1] < 0.5
        )
        self.pending = (val, now)
        if (jump or len(readings) < 2) and not repeated:
            return
        if self.last != val:
            self.at = now
            self.last = val
        if now - self.at > 1.45:
            return
        self.result = val
        self.verified = now
        return val
