"""Pinned, data-only V23 placement weights from JayziLi/siracusa-ai (CC BY-NC 4.0).

See live/model.json and live/scripts/ops15/live/places.mjs at REVISION.
The checkpoint is never unpickled. Only this exact export has the validated
tensor storage order and schema shared with the two upstream GenRS files.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import struct
import zipfile

from . import model_catalog as catalog
from .model_catalog import digest, require
from .engine_profiles import _plain

REVISION = "e2fac1ba31b8ca6428cb7bc213f12292f289c4b4"
SOURCE = f"https://raw.githubusercontent.com/JayziLi/siracusa-ai/{REVISION}/model/placement"
GEN3 = "376d2d6e879d7b94acdc08a62d9e81a45f0f8e2256072d79bf0a6eff6555bcd9"
TOLD = "ead5fbc5806c9a1b676021ca54b74155e4fc23bdb6c593b9ae0f4cd33398417c"
CHECKPOINT = "dfbade1cc0185401dff04fa437979e1262fe87aaf2413f540ea0f7d40cb69d30"
LEAD = "ce669c3ea31c4748e69c66cc4dfa74dd2faafff0d4ad0518a9ae79145a24fac1"
LEADERS = {"placement/told1.genrs": TOLD, "placement/lead2.genrs": LEAD}
LIMIT = 10 * 1024 * 1024
# Data files in the verified runtime-community-siracusa.zip. Existing installs
# can obtain just the missing networks, without fetching a legacy executable.
RULE_TABLES = {
    "data/gain.json": "e186c899f1aecc455203e37f874a0c1eaaea6adeed5f6ef2e9d47f417e75d548",
    "runner_data/diy.json": "02d0ab1ecb0b93813855147ca6c0a6edcad5050e491fb8a5e6e00db97fe5997b",
    "runner_data/loadout.json": "2fbe94ded6bca24aabca5c1c4ad4ed8eb788213e6a1ec30461378f0fea1bbb57",
    "runner_data/tables.json": "ab01f7a413577776633d6d8a5b0ed1e067fabe67efdc1bc1e33f6ca256597a01",
    "runner_data/victoria/diy.json": "9382996c6c567681d01eb8540fde5af6c3e2479504c822e19f261a5e1e8fe662"
}


def export_lead(raw: bytes, told: bytes) -> bytes:
    """Repack the 95 little-endian float32 storages, preserving stage/epoch."""
    require(hashlib.sha256(raw).hexdigest() == CHECKPOINT and
            hashlib.sha256(told).hexdigest() == TOLD, "叙拉古首领摆位来源校验失败")
    size, = struct.unpack_from("<Q", told, 8)
    header = told[16:16 + size].replace(b'"stage": "rl", "epoch": 500', b'"stage": "critic", "epoch": 300')
    data = bytearray(told[:8] + struct.pack("<Q", len(header)) + header)
    with zipfile.ZipFile(BytesIO(raw)) as z:
        require(z.read("lead2/byteorder") == b"little", "lead2 字节序不匹配")
        for i, (_, shape, offset) in enumerate(json.loads(header)["tensors"]):
            block = z.read(f"lead2/data/{i}")
            require(len(data) == 16 + len(header) + offset * 4 and len(block) == math.prod(shape) * 4,
                    "lead2 张量尺寸不匹配")
            data.extend(block)
    require(hashlib.sha256(data).hexdigest() == LEAD, "lead2 转换结果不匹配")
    return bytes(data)


def _source(path: Path, expected: str) -> bytes:
    require(_plain(path) and path.is_file() and path.stat().st_size <= LIMIT,
            f"叙拉古摆位文件无效 {path.name}")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"叙拉古摆位摘要不符 {path.name}")
    return raw


def prepare(model: Path, caches, *, offline: bool, report, objects=None) -> bool:
    """Only stage inside the install transaction. Never write to a download cache."""
    folder = model / "placement"
    require(_plain(folder) and digest(folder / "gen3.genrs") == GEN3, "叙拉古普通回合摆位版本不匹配")
    sources = [p for p in caches if p.is_dir() and _plain(p)]
    def find(name, sha):
        for p in [folder / name, *[base / name for base in sources]]:
            if p.exists() or p.is_symlink():
                return _source(p, sha)
        if objects and objects.is_dir() and _plain(objects) and (objects / sha).is_file():
            return _source(objects / sha, sha)
        return None

    told = find("told1.genrs", TOLD)
    lead = find("lead2.genrs", LEAD)
    pt = None if lead else find("lead2.pt", CHECKPOINT)
    if offline and not (told or lead or pt):
        report("旧离线目录只有 gen3，未安装叙拉古首领摆位")
        return False

    def fetch(name, sha):
        require(not offline, f"离线目录缺少叙拉古摆位 {name}")
        report(f"补全叙拉古首领摆位 {name}")
        temp = folder / (name + ".download")
        require(not temp.exists() and not temp.is_symlink(), "摆位下载目标已存在")
        try:
            catalog.download_community(f"{SOURCE}/{name}", temp, LIMIT, lambda _n: None)
            return _source(temp, sha)
        finally:
            temp.unlink(missing_ok=True)

    told = told or fetch("told1.genrs", TOLD)
    lead = lead or export_lead(pt or fetch("lead2.pt", CHECKPOINT), told)
    for file, data in (("told1.genrs", told), ("lead2.genrs", lead)):
        dest = folder / file
        if not dest.exists():
            with dest.open("xb") as out:
                out.write(data)
    return True
