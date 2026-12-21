"""Build runtime tables from the fitted models or a compatible user catalogue."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

TRAINED = Path(__file__).resolve().parent / "trained"


def default_catalogue():
    with np.load(TRAINED / "now59a.npz", allow_pickle=False) as m:
        data = []
        for i in range(355):
            h, w = divmod(int(m["end"][m["size"][i]]) - 1, 12)
            data.append(
                [
                    GRADES[m["zs"][i]],
                    str(m["cats"][m["cat"][i]]),
                    w + 1,
                    h + 1,
                    int(m["price"][i]),
                ]
            )
    return data


GRADES = "CBASZ"
CATS = "战术装备 工业物资 珠宝饰品 音像文件 收藏纪念 日用服饰".split()
SIGNATURE = "16bd5b886f3b5990e4a27ad8193c2d5c78ab42e7c3bbc238fbd0d4d4519bb16f"
ROOMS = ("大众场", "新贵场", "富豪场")
CUT = "20261206"


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()


def catalogue(path):
    if path is not None and path.stat().st_size > 4_000_000:
        raise ValueError("图鉴文件过大")
    rows = (
        default_catalogue()
        if path is None
        else json.loads(path.read_text(encoding="utf-8-sig"))["items"]
    )
    names = json.loads((TRAINED / "names.json").read_text(encoding="utf8"))
    items = []
    for r in rows:
        if isinstance(r, list):
            items.append(r)
        else:
            h, w = map(int, re.split("[x×X]", r["size"]))
            items.append([r["rarityLabel"], r["category"], w, h, r["price"]])
    if len(names) != len(items) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("藏品名称与图鉴不匹配")
    if hashlib.sha256(encode(items)).hexdigest() != SIGNATURE:
        raise ValueError("图鉴的品质、品类、宽高、价格或排列顺序与当前模型不符")
    return items, names


def clues():
    cards = []
    words = {}

    def add(k, fields, label):
        cards.append(dict(id=k, f=k // 1000, args=fields, label=label))
        words[str(k)] = label

    fields = [
        "",
        "轮廓",
        "品质",
        "品质和轮廓",
        "完整信息",
        "品类",
        "轮廓和品类",
        "轮廓品质和品类",
        "品质和品类",
    ]
    for i in (1, 2):
        add(1000 + i, [i], "显示所有藏品的" + fields[i])
    for j, f in enumerate((4, 2, 1, 3, 5, 6, 7, 8)):
        for n in range(1, 7):
            add(2000 + j * 100 + n, [f, n], f"随机显示{n}件藏品的" + fields[f])
    for i, g in enumerate(GRADES, 1):
        add(3000 + i, [3, i], f"显示所有{g}级藏品的轮廓")
    for i in (1, 2):
        add(5000 + i, [8, i], f"随机选择{i}种品类显示所选品类全部藏品的品质")
    add(5004, [4, 1], "随机选择1种品类显示该品类的所有藏品的完整信息")
    cats = ["", *[(s + "类" if s != "工业物资" else s) for s in CATS]]
    cats[6] = "服饰日用类"
    for i, n in enumerate((3, 1, 5, 4, 2, 6), 1):
        add(7000 + i, [6, n, 1, 1], "显示" + cats[n] + "藏品的轮廓")
    add(8001, [6, 1], "本场藏品的最高品质为?")
    add(8002, [7, 1], "所有藏品占格每格的均价为?")
    add(8106, [3, 6, 1], "随机1件最高品质藏品的占格数为?格")
    add(8201, [1, 1], "所有藏品的总数量为?件")
    for i, g in enumerate(GRADES, 1):
        s = "所有" + g + "级藏品的"
        if i > 1:
            add(8100 + i, [3, 2, i], s + "总占格数为?格")
        add(8201 + i, [1, 2, i], s + "总数量为?件")
        add(8300 + i, [2, 2, i], s + "总价值为?")
        if i >= 3:
            add(8499 + i, [5, 2, i], s + "平均单件价值为?")
    for i, n in enumerate((1, 3, 4, 5, 6, 2)):
        add(8306 + i, [2, 3, n], cats[n] + "藏品的总价值为?")
    for i in range(1, 7):
        add(8508 + i, [5, 3, i], cats[i] + "藏品的平均单件价值为?")
    for k, n in zip((8515, 8516, 8518, 8519), (1, 2, 4, 6)):
        add(k, [5, 5, n], f"所有占格恰好为{n}格的藏品其平均单件价值为?")
    for i, (scope, order) in enumerate(
        [
            ("最高品质", [1, 4]),
            ("占格最多", [1, 2, 4, 3, 5, 6, 7, 8]),
            ("最高价值", [4, 1, 2, 3, 5, 6, 7, 8]),
        ]
    ):
        if i < 2:
            add(8401 + i, [2, 6 + i, 1], "随机1件" + scope + "藏品的价值为?")
        for j, f in enumerate(order, 1):
            add(
                14000 + i * 1000 + j,
                [f, 1],
                "随机显示1件" + scope + ("的" if f == 4 else "") + "藏品的" + fields[f],
            )
    if len(words) != 121:
        raise ValueError("线索规则不完整")
    return sorted(cards, key=lambda c: c["id"]), words


def build(path, root):
    items, names = catalogue(path)

    def save(name, data):
        p = root / "app" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(encode(data))

    cards, words = clues()
    roles = [
        dict(skill=i, name=n)
        for i, n in enumerate(
            "妮可 星见雅 艾莲 薇薇安 叶瞬光 赛维里安 佩洛伊斯 蕾米埃尔 挽昼 卡芙卡 菲欧妮 南宫羽".split(),
            1,
        )
    ]
    save(
        "facts.json",
        dict(items=items, clues=cards, roles=roles, weights=[1] * len(items)),
    )
    (root / "app/names.json").write_bytes((TRAINED / "names.json").read_bytes())
    save("whole/lexicon.json", words)
    import shutil

    prior = json.loads((TRAINED / "priors.json").read_text(encoding="utf8"))
    for n in (
        "models/position_pressure.npz",
        "models/regions.npz",
        "models/cells.npz",
        "models/edges.npz",
        "whole/vectors.npz",
        "models/contour_v2.npz",
        "models/now59a.npz",
        "models/contour_cuda.ptx",
        "models/weight.ptx",
        "valuation/auction_cpu.dll",
    ):
        dest = root / "app" / n
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(TRAINED / dest.name, dest)
    public = prior["rooms"][ROOMS[0]]
    prices = np.repeat(*np.array(public["prices"], int).T)
    np.savez_compressed(
        root / "app/low.npz",
        cut=CUT,
        freq=public["freq"],
        gross=public["gross"],
        occupancy=public["occupancy"],
        closes=prices,
    )
    profiles = {ROOMS[0]: public["profiles"]}
    for room, tag in zip(ROOMS[1:], ("newcomer", "wealthy")):
        stats = prior["rooms"][room]
        counts = np.array(stats["centres"])
        n = len(counts)
        rng = np.random.default_rng(n)

        # Recover representative rows from fitted conditional moments and marginal quantiles.
        predicted = np.column_stack([np.ones(n), counts]) @ stats["beta"]
        predicted += rng.multivariate_normal([0, 0], stats["cov"], size=n)
        area = np.maximum(np.rint(predicted[:, 0]).clip(1, 120), counts.sum(1))
        values = np.repeat(*np.array(stats["bins"]).T)
        gross = values[predicted[:, 1].argsort().argsort()]
        rows = np.column_stack([counts, area, gross]).astype(int).tolist()
        profiles[room] = counts.tolist()
        save(
            "valuation/" + tag + ".json",
            dict(room=room, cut=CUT, days={CUT: n}, jointRows=rows, trained=True),
        )
        save("decision/" + tag + "_closes.json", stats["market"])
    save(
        "initial_stock.json",
        dict(
            catalog=names,
            cut=CUT,
            publicDay=CUT,
            games=[],
            profiles=profiles,
            trained=True,
        ),
    )
    save("reach_counts.json", prior["reach"])


def build_zip(source, root):
    """Use only matching data members. Do not extract paths or import code from a supplied archive."""
    import io
    import sys
    import zipfile
    from pathlib import Path

    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
    from icon_vectors import BG, catalog_features, embedding, feature

    with zipfile.ZipFile(source) as z:
        names = z.namelist()
        index = [n for n in names if n.split("/")[-1] == "auction-catalog.json"]
        if len(index) != 1:
            raise ValueError("需要唯一的 auction-catalog.json")

        def member(name):
            if names.count(name) != 1 or z.getinfo(name).file_size > 4000000:
                raise ValueError("图鉴条目缺失、重复或过大")
            return z.read(name)

        meta = root / "input.json"
        meta.write_bytes(member(index[0]))
        build(meta, root)
        items, labels = catalogue(meta)
        meta.unlink()
        prefix = index[0][: -len("auction-catalog.json")]
        folders = [
            prefix + s for s in ("android/app/src/main/assets/img/items/", "items/")
        ]
        folder = next(
            (
                f
                for f in folders
                if any(n.startswith(f) and n.endswith(".webp") for n in names)
            ),
            None,
        )
        if not folder:
            return
        chips = []
        for i, (g, *_) in enumerate(items):
            with Image.open(
                io.BytesIO(member(folder + str(i) + ".webp")), formats=["WEBP"]
            ) as im:
                if im.width > 1024 or im.height > 1024 or im.n_frames != 1:
                    raise ValueError("不支持的图标尺寸或帧数")
                a = np.array(
                    im.convert("RGBA").resize((16, 16), Image.Resampling.BOX),
                    dtype=np.float32,
                )
                alpha = a[:, :, 3:4] / 255
                chips.append(alpha * a[:, :, 2::-1] + (1 - alpha) * BG[g])
    chips = np.array(chips)
    out = root / "app/models"
    out.mkdir(exist_ok=True)
    first = embedding(chips)
    second = feature(chips)
    if not np.all(np.linalg.norm(first, axis=1) > 0.95):
        raise ValueError("图标特征为空")
    np.savez_compressed(out / "fingerprints.npz", vectors=first, index=labels)
    np.savez_compressed(out / "items23.npz", vec=second, names=labels)
    for g in "SZ":
        ids = np.array([i for i, row in enumerate(items) if row[0] == g])
        x, y = catalog_features(chips[ids])
        np.savez_compressed(
            out / (g.lower() + "_catalog.npz"),
            ids=ids,
            names=np.array(labels)[ids],
            first=x,
            second=y,
        )
