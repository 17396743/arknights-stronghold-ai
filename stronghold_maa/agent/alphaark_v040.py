"""Official AlphaArk v0.4.0 data-only profile. One process for both play modes."""
from __future__ import annotations

import atexit
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from . import engine_profiles as profiles
from .alphaark_runtime import AlphaArkError, AlphaArkRuntime
from .model_registry import ALPHAARK_V040_ID as ID

ROOT = Path(__file__).resolve().parents[1] / "models" / ID
MANIFEST_SHA256 = "1d24c4a4b1f79292c1c9e0b9897b03f1b46103ab0da06b05b146b195630dd446"
VERSION = {"econ": "0.4.0", "placement": "0.3.0", "scorer": "prepfin"}


@lru_cache(maxsize=4)
def _verify(files: tuple) -> None:
    for path, digest, signature in files:
        profiles._check_digest.__wrapped__(path, digest, signature)


def check(*, root: Path = ROOT, force: bool = False, members=None) -> dict:
    profiles.validate_engine(force=force)
    manifest = root / "manifest.json"
    if not profiles._plain(root) or not profiles._plain(root.parent) or profiles._signature(manifest)[0] > 16384:
        raise AlphaArkError("AlphaArk 0.4.0 模型路径或清单无效")
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise AlphaArkError("AlphaArk 0.4.0 清单不匹配，请重新安装官方模型")
    expected = json.loads(raw)["sha256"]
    if members is not None:
        allowed = {f"{ID}/{n}": d for n, d in expected.items()}
        allowed[f"{ID}/manifest.json"] = MANIFEST_SHA256
        if members != allowed:
            raise AlphaArkError("AlphaArk 0.4.0 模型库条目与固定清单不一致")
    # No per-model executables. Check directories as well as leaves for junctions.
    for folder in {p for n in expected for p in Path(n).parents}:
        if not profiles._plain(root / folder):
            raise AlphaArkError(f"模型目录不能使用链接 {folder}")
    legacy = root / profiles.OLD_RUNNER
    if legacy.exists() or legacy.is_symlink():
        raise AlphaArkError("AlphaArk 0.4.0 只使用工作台的统一引擎")
    files = tuple((root / n, d, profiles._signature(root / n)) for n, d in expected.items())
    (_verify.__wrapped__ if force else _verify)(files)
    if (root / profiles.PROFILE).read_bytes() != profiles.descriptor(ID):
        raise AlphaArkError("AlphaArk 0.4.0 引擎配置不匹配")
    return dict(VERSION)


def library_item(root: Path) -> dict:
    """Build the local registry entry exclusively from the pinned release."""
    check(root=root, force=True)
    entries = json.loads((root / "manifest.json").read_bytes())["sha256"]
    files = {f"{ID}/{name}": sha for name, sha in entries.items()}
    files[f"{ID}/manifest.json"] = MANIFEST_SHA256
    return dict(adapter="alphaark", version="0.4.0", play_mode="both",
                name="AlphaArk · v0.4.0（经济与叠层摆位）",
                description="六层经济网络，支持单人和联机备战换人、叠层摆位及 GenRS5 路线特征。", files=files)


def status(root: Path) -> dict:
    if root.resolve() != ROOT.resolve() or not (root / "manifest.json").is_file():
        return {"available": False, "error": "未安装 AlphaArk 0.4.0"}
    try:
        return {"available": True, "error": "", **check(root=root)}
    except (OSError, RuntimeError, ValueError) as exc:
        return {"available": False, "error": str(exc)}


class _SharedRuntime(AlphaArkRuntime):
    coop = False
    rain = False

    def _assets(self):
        if not self.rain:
            return super()._assets()
        from . import rain040, weight_bank
        spec = rain040.runtime_weights(self._root.parents[1])
        return self._weights.enter_context(weight_bank.mount(self._root, spec))

    def _launch_spec(self, expected_version):
        argv, expected = super()._launch_spec(expected_version)
        if self.coop:
            argv.insert(3, "--coop")
        return argv, {**expected, "coop": self.coop}

    def for_mode(self, coop, op, state, *, rain=False):
        # Both the layer table and the economic network are process constants.
        # Switch them under the same lock, including when reusing a cached brain.
        with self._lock:
            if (self.coop, self.rain) != (coop, rain):
                self.close()
                self.coop, self.rain = coop, rain
            return super().request(op, state)


_worker = _SharedRuntime(root=ROOT, checker=check, expected_version=VERSION)
atexit.register(_worker.close)


@dataclass(frozen=True)
class Runner:
    coop: bool
    rain: bool = False

    def request(self, op: str, state: dict | None = None) -> dict:
        return _worker.for_mode(self.coop, op, state, rain=self.rain)

    def close(self):
        _worker.close()
