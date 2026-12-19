def classify(im, engine, ocr, crop):
    """No stored screen templates. Require independent headings for each phase."""
    import re

    boxes = (
        (322, 16, 380, 34),
        (461, 13, 521, 37),
        (209, 196, 350, 215),
        (389, 382, 466, 404),
    )
    key = tuple(im[y:b, x:r].tobytes() for x, y, r, b in boxes)
    cached = getattr(engine, "_stage_cache", None)
    if cached and cached[0] == key:
        return cached[1]
    a, b, c, d = [
        re.sub(r"\s", "", s) if q >= 0.75 else ""
        for s, q in ocr(engine, [crop(im, box) for box in boxes])
    ]
    phase = "idle"
    if "盲盒价值" in c and "下一步" in d:
        phase = "settle"
    elif a == "最终拍卖":
        phase = "bid"
    elif re.search(r"第[1-4]回合", a):
        phase = {"线索购买": "buy", "公共线索": "pub", "线索拍卖": "lot"}.get(b, "idle")
        if phase == "idle":
            # A wider crop can include adjacent text. Retry a tighter crop
            # only with an independently confirmed round header.
            ((title, confidence),) = ocr(engine, [crop(im, (465, 16, 516, 34))])
            if confidence >= 0.75:
                phase = {"线索购买": "buy", "公共线索": "pub", "线索拍卖": "lot"}.get(
                    title.strip(), "idle"
                )
    engine._stage_cache = (key, phase)
    return phase
