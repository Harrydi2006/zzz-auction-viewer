"""Marginals for a priced board. No resampling, calibration or clue reads."""

import numpy as np
from game_rules import GRADES, ITEMS
from grid_geometry import H, W, packed_prefix, rect, sealed_rectangles

from .posterior import quantiles


def describe(post, tiles):
    """Only a fully observed and ordered reveal has exact interior semantics."""
    if not post.get("ordered"):
        raise ValueError("未确认完整格盘，不能生成封闭空洞结论")
    bank, w = post["source"], post["w"]
    parts = [np.where(bank.q == i + 1, bank.v, 0).sum(1) for i in range(len(GRADES))]
    if not np.array_equal(sum(parts)[w > 0], post["v"][w > 0]):
        raise ValueError("近似小计不支持按品质拆分")
    area = bank.area
    mass = w.reshape(-1, 12).sum(1)
    visible = {t["x"] + W * t["y"] for t in tiles}
    mask = sum(rect(t["x"], t["y"], t["w"], t["h"]) for t in tiles)
    holes = list(sealed_rectangles(mask))
    counts = [np.zeros(h[2] * h[3] + 1) for h, bits in holes]
    fields = {g: np.zeros(W * H) for g in GRADES if g not in post["closed"]}
    for row, (ids, locations, wt) in enumerate(
        zip(bank.ids[::12], post["at"][::12], mass)
    ):
        if not wt:
            continue
        occ = mask
        pieces = []
        for idx, pos in zip(ids, locations):
            if pos < 0 or pos in visible:
                continue
            g, _, width, height, _ = ITEMS[idx]
            bits = rect(int(pos) % W, int(pos) // W, width, height)
            if bits & occ:
                raise ValueError("候选物品重叠")
            occ |= bits
            pieces.append(bits)
            while bits:
                cell = bits & -bits
                fields[g][cell.bit_length() - 1] += wt
                bits ^= cell
        if not packed_prefix(occ) or occ.bit_count() != area[row * 12]:
            raise ValueError("未连续摆放")
        for bucket, (_, hole) in zip(counts, holes):
            bucket[sum(bool(bits & hole) for bits in pieces)] += wt
    total = sum(fields.values())
    seen = np.array([bool(mask & (1 << i)) for i in range(W * H)])
    occupied = 1 - np.bincount(area, weights=w, minlength=W * H + 1).cumsum()[:-1]
    if not np.allclose(total + seen, occupied, atol=1e-8):
        raise ValueError("占格边际概率异常")
    rare = parts[3] + parts[4]

    def qs(v):
        return quantiles(v, w, (0.1, 0.5, 0.9))

    return {
        "summary": {
            "q": qs(post["v"]),
            "mean": round(float(w @ post["v"])),
            "z": float(w @ (bank.n[4] > 0)),
            "s": qs(parts[3]),
            "rare": qs(rare),
            "rareCount": qs(bank.n[3] + bank.n[4]),
            "occupied": qs(area),
            "accepted": len(mass),
            "minimum": post["minGapItems"],
            "effective": round(1 / float(mass @ mass), 1),
        },
        "field": {k: v.round(5).tolist() for k, v in fields.items()},
        "holes": [
            {
                "x": x,
                "y": y,
                "w": width,
                "h": height,
                "pmf": bucket[1:].round(7).tolist(),
            }
            for ((x, y, width, height), _), bucket in zip(holes, counts)
        ],
        "series": {"box": post["v"], "rare": rare, "s": parts[3], "z": parts[4]},
        "area": mask.bit_count(),
        "counts": [sum(t["q"] == g for t in tiles) for g in post["closed"]],
        "end": mask.bit_length(),
        "inner": mask.bit_length() - mask.bit_count(),
    }
