"""Install the optional, user-supplied ArkHarness v0.7.0 Windows x64 assets.

Only the exact upstream Core package and data are extracted. Neither executable
paths nor Python modules are taken from an arbitrary archive member list.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from zipfile import BadZipFile, ZipFile

from .solo20_adapter import SOLO20_SPECS, _file_sha256, inspect_solo20_onnx, solo20_dir


RUNTIME_DIR = "arkharness-0.7.0"
CORE_PACKAGES = "runtime/Lib/site-packages"
GAME_DATA = "static/data/act3autochess-v3_1_2"
SOURCE = "engines/alpha-ark"
_IMPORT_LOCK = Lock()

# ArkStrongholdRL/ArkHarness v0.7.0 Windows portable, SHA-256
# b9800b2a9901540f1d62d0283e8405af500ffeaf02605ef245ed159f610424ef
# Core 0.4.3 is byte-identical to the project's Windows abi3 wheel.
FILES = {
    "LICENSE": "230184f60bae2feaf244f10a8bac053c8ff33a183bcc365b4d8b876d2b7f4809",
    "NOTICE": "46b94fd42884bfe3db7daabb8e050b39a63f08e3f436c814ac83b8b41899dd9c",
    "engines/alpha-ark/LICENSE": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
    "engines/alpha-ark/NOTICE.md": "303887461474ea59bcc81dbb9685eebcf2b9b128cc92c92b98a568d900c9cb9a",
    "engines/alpha-ark/data/pool/diy_pool.json": "19989669fc7e6ffe1c2c94316adc7720dfe2f0301901c1844e0400ece9f78a00",
    "engines/alpha-ark/data/simdata_v3_1_2_diy_p1.json": "ae006c6e57c06eea905b1aa53d5a56616d87c3c76ad71ec282b17f24307e2a97",
    "engines/alpha-ark/engine/diy_v3_1_2_all.json": "b8981079d23e66e981c0ec6bcbc3982e78f69c29c4270221ff393e01bd902bd5",
    "engines/alpha-ark/engine/tables_v3_1_2.json": "036d2e2ea17a72a6e736a7f4c5fb995cdf5d7d3d569fb053c0174c588ac5abcf",
    "engines/alpha-ark/training/econ/versions/v3_1_2/cycle_dps2.json": "b76fa6364b5332274355510998608b74a150ab8c796052e214324113a71e0e80",
    "engines/alpha-ark/training/econ/versions/v3_1_2/full/vocab.json": "ce87e41ddfaeb39729cf972c4d293b4b73d4248c85b316d6c35b4fade92a0b16",
    "engines/alpha-ark/training/econ/versions/v3_1_2/loadout.json": "d8d3dda0defd87616d34131576fa15e1fa5ac2a719ed73611bb35dae2efb7f89",
    "engines/alpha-ark/training/econ/versions/v3_1_2/rates.json": "265d855e0767b422ccf273552aa5092b2d81e0c3fbd28821bf00eb5161175fab",
    "engines/alpha-ark/training/econ/versions/v3_1_2/rates_skillref.json": "ddefdfea337baefb02b18e5d05308c0a70c960f52a2beadfce5d904d3bf7c63c",
    "engines/alpha-ark/training/econ/versions/v3_1_2/rates_user.json": "19aca24b068396b3be5b3cf8bd6702a88fe4cc12b7e9f35bab2d4561ae1e43c2",
    "engines/alpha-ark/training/econ/versions/v3_1_2/zones.json": "8b95a1a9f0f460ef738da60925dfb42deedb7a5fae48b56dbdb5f6702c81e637",
    "runtime/Lib/site-packages/arkguardrl_core-0.4.3.dist-info/licenses/LICENSE": "230184f60bae2feaf244f10a8bac053c8ff33a183bcc365b4d8b876d2b7f4809",
    "runtime/Lib/site-packages/arkguardrl_core-0.4.3.dist-info/licenses/NOTICE.md": "8b629604f8d0371f27ff4944875c517b6326e7437145563bfe65fd39fbd6c0bc",
    "runtime/Lib/site-packages/arkguardrl_core/__init__.py": "c583e5ce26db23fa98b165bfab43923e1be8b9d43770e7e15cafb3e256d17894",
    "runtime/Lib/site-packages/arkguardrl_core/_act3.pyd": "e31bd76d6a43a29ab08e3ad4bf64303865c7b9e65a9f28a24a6ec1ed33b307ee",
    "runtime/Lib/site-packages/arkguardrl_core/act3.py": "8b1baa0ba4424b406305eb38bb7a2bfbb32db1c277ebb605bb637433560e89fa",
    "runtime/Lib/site-packages/arkguardrl_core/live.py": "467bd5d0ca43443ee34b4031d3853e22ddab75d4e4db0a09a1f6b45d87f65bd8",
    "static/data/act3autochess-v3_1_2/backups.json": "bfc69d8ab6784bbcab2b7268911f0b04ce9b989bd4882381c769a99408d3c39e",
    "static/data/act3autochess-v3_1_2/bands.json": "a56f5195e7bc9d589519ae081d7910f3ab3aad77fc839db8073beabf33347ad3",
    "static/data/act3autochess-v3_1_2/bonds.json": "706ead12644efdccc0a84bc804891a172f3529a4f431895920a18186e9b0659b",
    "static/data/act3autochess-v3_1_2/bosses.json": "de7fcc46666ba37fcb82b3e895cad66924bef4764cd553867e26c01755024f59",
    "static/data/act3autochess-v3_1_2/chess.json": "9ca4358b164b2f830f7ff1995066e5a14a2f206f1cf8fd50d3655b2c35485690",
    "static/data/act3autochess-v3_1_2/choices.json": "9d22ed016d670a64d0a0ec0757acbac5f1dc0d523ae59f6ec9d61ff2fe87e230",
    "static/data/act3autochess-v3_1_2/config.json": "a321e8b1530b4c753463b10f42a508ef3b956bfe858b569f179e848df992f9c6",
    "static/data/act3autochess-v3_1_2/effects.json": "0c604601612a5d2fed7a4ff739f38023d7db671fec09eb5c3befbacbf7211b3c",
    "static/data/act3autochess-v3_1_2/enemies.json": "59c9cdff2448a7e58213facf2d77947037027ebc50e2f43f31fa9b049711f1cb",
    "static/data/act3autochess-v3_1_2/factions.json": "4078ff1a5d0e3460bd5ba36d1aae3074950773e60be5812fae55277f22ac5645",
    "static/data/act3autochess-v3_1_2/garrisons.json": "d5fd7bc0fa506141444617cafbeb80dc25b805f378f04351d667ca070860227f",
    "static/data/act3autochess-v3_1_2/items.json": "eeffb455924f2972d30501b86fe99e66d48036c72f8e29746f3660c43991e9ad",
    "static/data/act3autochess-v3_1_2/stages.json": "9d4e6135d392155dd3d95594e7f9e6a424a001583b833561b27f6ad24c147435",
    "static/data/act3autochess-v3_1_2/tokens.json": "598eccbe98ec554267b66912c8cbf3453ac6e5bc51d595a5aa4797193a31664e",
    "static/data/act3autochess-v3_1_2/tuning.json": "931253292844e51327e5273197dc03fb425bc966b65cb496f1f55f26832da3fd",
    "static/data/act3autochess-v3_1_2/waves.json": "183868a348fb1d8bcf96d316ac26ffc88b532db10a3a158f5361a11667e8430a"
}


def _verified_tree(base: Path) -> bool:
    # Core's package directory is added to sys.path in the isolated worker.
    # Include parent directories in the check and reject unlisted modules,
    # bytecode and links before importing anything from the bundle.
    expected_dirs = {parent for filename in FILES for parent in Path(filename).parents}
    pending = [base]
    while pending:
        path = pending.pop()
        info = path.lstat()
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            return False
        rel = path.relative_to(base)
        if stat.S_ISDIR(info.st_mode):
            if rel not in expected_dirs:
                return False
            pending.extend(path.iterdir())
        elif not stat.S_ISREG(info.st_mode) or rel.as_posix() not in FILES:
            return False
    return all(_file_sha256(base / name) == digest for name, digest in FILES.items())


def runtime_ready(root: Path, *, verify: bool = False) -> bool:
    base = solo20_dir(root) / RUNTIME_DIR
    try:
        if verify:
            return _verified_tree(base)
        return base.is_dir() and all((base / name).is_file() for name in FILES)
    except OSError:
        return False


def _install_bundle(src: Path, stage: Path, stack: ExitStack) -> list[dict]:
    archive = None
    if src.is_file():
        archive = stack.enter_context(ZipFile(src))
        prefix = "ArkHarness/" if "ArkHarness/NOTICE" in archive.namelist() else ""
    elif (src / "ArkHarness" / "NOTICE").is_file():
        src = src / "ArkHarness"

    def read_member(name):
        try:
            if archive:
                with archive.open(prefix + name) as fh:
                    data = fh.read(64 * 1024 * 1024 + 1)
            else:
                with (src / name).open("rb") as fh:
                    data = fh.read(64 * 1024 * 1024 + 1)
        except (FileNotFoundError, KeyError) as exc:
            raise ValueError(f"ArkHarness 便携包不完整，缺少 {name}") from exc
        if len(data) > 64 * 1024 * 1024:
            raise ValueError(f"文件过大：{name}")
        return data

    for name, expected in FILES.items():
        data = read_member(name)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"上游文件 {name} 校验失败，请使用 ArkHarness v0.7.0 Windows x64 原版。")
        target = stage / RUNTIME_DIR / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    weights = []
    for spec in SOLO20_SPECS.values():
        file = stage / spec.filename
        file.write_bytes(read_member("models/solo20/" + spec.filename))
        weights.append(inspect_solo20_onnx(file))
    return weights


def import_solo20_assets(src: Path, root: Path) -> list[dict]:
    """Validate every selected file before publishing any changes."""
    src, dst = Path(src).resolve(strict=True), solo20_dir(root)
    dst.mkdir(parents=True, exist_ok=True)
    with _IMPORT_LOCK, TemporaryDirectory(dir=dst) as tmp, ExitStack() as stack:
        stage = Path(tmp)
        bundled = src.suffix.lower() == ".zip" or (
            src.is_dir() and ((src / "engines").is_dir() or (src / "ArkHarness").is_dir())
        )
        if bundled:
            try:
                rows = _install_bundle(src, stage, stack)
            except BadZipFile as exc:
                raise ValueError("ArkHarness ZIP 文件损坏") from exc
        else:
            files = sorted(src.glob("*.onnx")) if src.is_dir() else [src]
            if not files or len(files) > len(SOLO20_SPECS):
                raise ValueError("请选择 1–7 份 Solo20 权重的目录，或完整的 ArkHarness v0.7.0 包。")
            rows = []
            for file in files:
                info = inspect_solo20_onnx(file)
                target = stage / info["filename"]
                if target.exists():
                    raise ValueError(f"重复的盟约权重：{info['bond_name']}")
                target.write_bytes(file.read_bytes())
                if _file_sha256(target) != info["sha256"]:
                    raise ValueError(f"导入期间文件发生变化：{file.name}")
                rows.append(info)
        # All files stay on this volume. Restore prior files on a failed rename.
        targets = [r["filename"] for r in rows]
        if bundled and not runtime_ready(root, verify=True):
            targets.insert(0, RUNTIME_DIR)
        old = stage / "previous"
        old.mkdir()
        replaced = []
        try:
            for name in targets:
                if (dst / name).exists():
                    (dst / name).replace(old / name)
                replaced.append(name)
                (stage / name).replace(dst / name)
        except OSError:
            for name in reversed(replaced):
                if (dst / name).exists():
                    (dst / name).replace(stage / name)
                if (old / name).exists():
                    (old / name).replace(dst / name)
            raise
        for row in rows:
            path = dst / row["filename"]
            row.update(path=str(path), size_bytes=path.stat().st_size)
            if bundled:
                row["source_path"] = str(src)
        return rows
