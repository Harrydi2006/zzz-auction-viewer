"""Run in a fresh Windows build folder with only the pinned private Python and wheels."""

import hashlib
import json
from pathlib import Path
import zipfile

root = Path("python")
files = []
for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    name = p.relative_to(root).as_posix()
    if any(
        x in p.parts
        for x in ("__pycache__", "Scripts", "include", "libs", "ensurepip", "pip")
    ):
        continue
    if "pip-" in name and ".dist-info" in name:
        continue
    if p.suffix.lower() in (".pyc", ".pdb") or p.name.startswith(
        "opencv_videoio_ffmpeg"
    ):
        continue
    if p.name in ("direct_url.json", "RECORD", "INSTALLER", "REQUESTED"):
        continue
    files.append((name, p))

with zipfile.ZipFile("runtime.zip", "w") as z:
    for name, p in files:
        data = p.read_bytes()
        for value in (str(Path.cwd()), str(Path.home())):
            for enc in ("utf-8", "utf-16le"):
                if value.lower().encode(enc) in data.lower():
                    raise ValueError(name)
        z.writestr(
            zipfile.ZipInfo("runtime/" + name), data, compress_type=zipfile.ZIP_DEFLATED
        )
print(len(files), Path("runtime.zip").stat().st_size)
Path("wheels.sha256").write_text(
    "".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n"
        for f in sorted(Path("wheels").glob("*.whl"))
    ),
    encoding="ascii",
)
