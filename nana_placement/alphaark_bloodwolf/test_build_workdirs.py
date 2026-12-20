"""构建中断时仅清理本次创建的工作目录，不触碰旧目录。"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import build_p2_sh_env as p2
import build_relocatable_sh_env as base


class TestBuildWorkdirs(unittest.TestCase):
    def test_interrupted_build_owns_only_its_unique_workdir(self):
        for module, old_path in ((base, r"E:\aa_bw_build"), (p2, r"E:\aa_bw_build_p2")):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as root:
                legacy = Path(root) / "existing"
                legacy.mkdir()
                sentinel = legacy / "keep.txt"
                sentinel.write_text("keep", encoding="utf-8")
                workdirs = []

                def prepare(_src, work):
                    self.assertEqual(work.parent, Path(root))
                    self.assertTrue(work.is_dir())
                    workdirs.append(work)
                    (work / "partial").write_bytes(b"partial")
                    raise RuntimeError("interrupted")

                # 即使旧版固定目录回归，测试也只会访问隔离的临时目录。
                def sandbox_path(path):
                    return legacy if str(path) == old_path else Path(path)

                with (mock.patch.object(tempfile, "tempdir", root),
                      mock.patch.object(base, "WS", anchor=root),
                      mock.patch.object(module, "Path", sandbox_path),
                      mock.patch.object(base, "prepare", prepare),
                      mock.patch.object(sys, "argv", ["build"])):
                    for _ in range(2):
                        with self.assertRaisesRegex(RuntimeError, "interrupted"):
                            module.main()
                        self.assertFalse(workdirs[-1].exists())
                        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
                self.assertNotEqual(workdirs[0], workdirs[1])
