"""Build the single-file Windows installer from an audited git tree and clean runtime."""

import os, subprocess, shutil, sys, hashlib, tempfile, zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
runtime, geos, target = (Path(arg).resolve() for arg in sys.argv[1:])
with tempfile.TemporaryDirectory() as tmp:
    stage = Path(tmp)
    shutil.copyfile(root / "packaging/launcher.go", stage / "launcher.go")
    shutil.copyfile(runtime, stage / "runtime.zip")
    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            "--output",
            str(stage / "viewer.zip"),
            "HEAD",
        ],
        cwd=root,
        check=True,
    )
    with zipfile.ZipFile(stage / "viewer.zip", "a") as z:
        assert not any(
            "PRIVATE" in n or n.endswith((".sqlite3", ".jsonl", ".env"))
            for n in z.namelist()
        )
        z.writestr(zipfile.ZipInfo("packaging/geos-3.14.1.tar.bz2"), geos.read_bytes())
    subprocess.run(
        [
            "go",
            "build",
            "-trimpath",
            "-buildvcs=false",
            "-ldflags=-s -w",
            "-o",
            str(target),
            "launcher.go",
        ],
        cwd=stage,
        env=dict(os.environ, GOOS="windows", GOARCH="amd64", CGO_ENABLED="0"),
        check=True,
    )
print(hashlib.sha256(target.read_bytes()).hexdigest(), target.name)
