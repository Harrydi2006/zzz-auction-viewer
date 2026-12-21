"""Offline resource selection. No recursive search, remote fetch or archive extraction."""

import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FULL = {
    n: h
    for h, n in (
        line.split("  ", 1)
        for line in (ROOT / "assets.sha256").read_text().splitlines()
    )
}
LOCAL = {n for n in FULL if n.endswith(".json") or n == "app/low.npz"}
BUNDLED = {
    n
    for n in FULL
    if Path(n).name
    in ("position_pressure.npz", "weight.ptx", "regions.npz", "vectors.npz", "cells.npz", "edges.npz", "now59a.npz", "contour_v2.npz", "auction_cpu.dll", "contour_cuda.ptx")
}
LOCAL.update(BUNDLED)
TRAINED = {
    n: h
    for h, n in (
        line.split("  ", 1)
        for line in (ROOT / "trained.sha256").read_text().splitlines()
    )
}


def verify_models():
    if not valid(ROOT, TRAINED):
        raise ValueError("模型校验未通过，请重新解压安装包")


ICONS = {
    "app/models/" + name + ".npz"
    for name in ("items23", "fingerprints", "s_catalog", "z_catalog")
}
STAMP = ROOT / "local-assets.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def valid(folder, table):
    return all(
        (folder / n).is_file()
        and not (folder / n).is_symlink()
        and digest((folder / n).read_bytes()) == h
        for n, h in table.items()
    )


def mode():
    verify_models()
    if not STAMP.exists() and valid(ROOT, FULL):
        return "full"
    if STAMP.exists():
        d = json.loads(STAMP.read_text("ascii"))
        if (
            set(d) in (LOCAL, LOCAL | ICONS)
            and d["app/names.json"] == TRAINED["trained/names.json"]
            and all(d[n] == FULL[n] for n in BUNDLED)
            and valid(ROOT, d)
            and not any((ROOT / n).exists() for n in FULL.keys() - set(d))
        ):
            return "icons" if ICONS.issubset(d) else "local"
    raise ValueError("资源缺失、混用或已更改。请在新的解压目录重新安装。")


def copy_pack(source, stage):
    def save(n, data):
        if digest(data) != FULL[n]:
            raise ValueError("资源校验失败 " + n)
        dest = stage / n
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data)

    if source.is_dir():
        if source.name == "app":
            source = source.parent
        for n in FULL:
            p = source / n
            if p.is_symlink() or p.stat().st_size > 8_000_000:
                raise ValueError("无效资源 " + n)
            save(n, p.read_bytes())
    else:
        with zipfile.ZipFile(source) as z:
            names = z.namelist()
            for n in FULL:
                if names.count(n) != 1 or z.getinfo(n).file_size > 8_000_000:
                    raise ValueError("资源缺失或重复 " + n)
                save(n, z.read(n))


def prepare(source):
    verify_models()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        local = source is None or source.suffix.lower() == ".json"
        catalog_zip = False
        if not local and source.is_file():
            with zipfile.ZipFile(source) as z:
                catalog_zip = "app/facts.json" not in z.namelist()
        if local or catalog_zip:
            from local_data import build, build_zip

            if catalog_zip:
                build_zip(source, stage)
            else:
                build(source, stage)
            local = True
            expected = (
                LOCAL | ICONS if (stage / "app/models/items23.npz").exists() else LOCAL
            )
            if any((ROOT / n).exists() for n in FULL.keys() - expected):
                raise ValueError("检测到已有模型，请在新目录创建本地版")
            table = {n: digest((stage / n).read_bytes()) for n in expected}
            (stage / STAMP.name).write_text(
                json.dumps(table, sort_keys=True), encoding="ascii"
            )
        else:
            copy_pack(source, stage)
            table = FULL
        if not valid(stage, table):
            raise ValueError("资源不完整")
        for n in table:
            target = ROOT / n
            if target.resolve() != target:
                raise ValueError("不支持链接目录")
        for n in table:
            dest = ROOT / n
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / n, dest)
        if local:
            os.replace(stage / STAMP.name, STAMP)
        else:
            STAMP.unlink(missing_ok=True)
        return mode()


def select():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    try:
        print("Verified:", mode())
        return
    except ValueError:
        pass
    from app.viewer_version import VERSION
    for name in (
        f"AuctionViewer-{VERSION}-Resources-PRIVATE.zip",
        f"AuctionViewer-{VERSION}-Windows-PRIVATE.zip",
        "auction-catalog.json",
        "zzz-auction-main.zip",
    ):
        p = ROOT / name
        if p.is_file():
            return p
    if STAMP.exists() or any((ROOT / n).exists() for n in FULL):
        raise ValueError("资源不完整或被改动。请在全新目录解压，避免覆盖已有安装。")
    return "default"


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    try:
        path = select()
        if path is not None:
            print("Verified:", prepare(None if path == "default" else path))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as e:
        raise SystemExit(
            "Setup failed: " + (str(e) if type(e) == ValueError else type(e).__name__)
        )
