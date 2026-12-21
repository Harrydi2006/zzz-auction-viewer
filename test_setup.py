"""Regression checks without game data, network or Windows."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import local_data
import setup_assets as setup


class Setup(unittest.TestCase):
    def test_rules(self):
        cards, labels = local_data.clues()
        self.assertEqual(len(cards), 121)
        self.assertEqual({str(c["id"]) for c in cards}, set(labels))
        self.assertEqual(next(c["args"] for c in cards if c["id"] == 8519), [5, 5, 6])

    def test_reject_bad_catalogue(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "wrong.json"
            p.write_text(json.dumps({"items": [["B", "x", 1, 1, 0]]}))
            with self.assertRaises(ValueError):
                local_data.build(p, Path(tmp))
            self.assertFalse((p.parent / "app").exists())

    def test_verified_members_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pack = base / "input.zip"
            files = {"app/data.json": setup.digest(b"example")}
            with zipfile.ZipFile(pack, "w") as z:
                z.writestr("app/data.json", b"example")
                z.writestr("../unexpected.py", b"bad")
                z.writestr("app/desktop.py", b"bad")
            with patch.object(setup, "FULL", files):
                setup.copy_pack(pack, base / "out")
                self.assertFalse((base / "unexpected.py").exists())
                self.assertFalse((base / "out/app/desktop.py").exists())
                self.assertTrue(setup.valid(base / "out", files))
                files["app/data.json"] = setup.digest(b"corrupted")
                with self.assertRaises(ValueError):
                    setup.copy_pack(pack, base / "rejected")

    def test_phases(self):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
        import numpy as np
        from recognition.local_stage import classify

        def predict(frame, engine):
            return classify(
                frame,
                engine,
                lambda e, images: e.words if len(images) == 4 else [e.words[1]],
                lambda a, box: None,
            )

        from types import SimpleNamespace

        for labels, expected in [
            (("第1回合", "线索购买", "", ""), "buy"),
            (("第3回合", "线索拍卖", "", ""), "lot"),
            (("", "公共线索", "", ""), "idle"),
            (("最终拍卖", "", "", ""), "bid"),
            (("", "", "盲盒价值", "下一步"), "settle"),
        ]:
            frame = np.zeros((480, 852, 3), np.uint8)
            for conf in (0.5, 0.99):
                engine = SimpleNamespace(words=[(s, conf) for s in labels])
                self.assertEqual(
                    predict(frame, engine), expected if conf > 0.75 else "idle"
                )

    def test_default_pack(self):
        setup.verify_models()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            local_data.build(None, root)
            app = root / "app"
            self.assertEqual(
                {f.relative_to(root).as_posix() for f in app.rglob("*") if f.is_file()},
                setup.LOCAL,
            )
            self.assertEqual(setup.digest((app/"names.json").read_bytes()), setup.TRAINED["trained/names.json"])
            for model in ("names.json","models/items23.npz","models/fingerprints.npz",
                          "models/s_catalog.npz","models/z_catalog.npz","models/z_poses.npz"):
                self.assertEqual(setup.TRAINED["trained/"+Path(model).name], setup.FULL["app/"+model])
            seed = json.loads((app / "initial_stock.json").read_bytes())
            self.assertEqual(seed["games"], [])
            self.assertEqual(
                [len(seed["profiles"][room]) for room in local_data.ROOMS],
                [31, 50, 392],
            )
            for n in setup.BUNDLED:
                self.assertEqual(setup.digest((root / n).read_bytes()), setup.FULL[n])
            self.assertEqual(len(json.loads((app / "names.json").read_bytes())), 355)
