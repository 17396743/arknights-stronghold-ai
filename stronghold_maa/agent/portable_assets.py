"""Single-copy, data-only model assets in a portable release."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from .model_catalog import _safe_path, digest, require
from .model_registry import WEIGHT_COMPAT_IDS
from .runtime import file_lock

MARKER = "packed-v1"


def layout(active: dict) -> dict[str, tuple[str, list[str]]]:
    """Derive every path locally from validated DB entries. Never read paths from a marker."""
    from .weight_bank import paths

    names = defaultdict(list)
    preferred = {}
    for key, item in sorted(active.items()):
        labels = {}
        if key in WEIGHT_COMPAT_IDS:
            econ, place = paths(key)
            meta = econ.removesuffix(".bin") + ".json"
            labels = {econ: "economy", meta: "economy", place: "placement"}
            if key == "siracusa_v23":
                from .siracusa_placement import LEADERS
                labels.update(dict.fromkeys(LEADERS, "placement"))
        for rel, sha in item["files"].items():
            require(isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{64}", sha),
                    "预装模型摘要无效")
            require(isinstance(rel, str) and _safe_path(rel) and rel.startswith(key + "/")
                    and not rel.lower().endswith((".exe", ".dll")),
                    "预装模型路径无效")
            names[sha].append("models/" + rel)
            inner = rel.removeprefix(key + "/")
            if inner in labels:
                preferred.setdefault(sha, f"weights/{labels[inner]}/{key}/{Path(inner).name}")
    plan = {}
    for sha, files in sorted(names.items()):
        members = sorted(files)
        source = preferred.get(sha, members[0])
        plan[sha] = (source, [x for x in members if x != source] + ["model_library/objects/" + sha])
    return plan


def _signature(plan: dict) -> bytes:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest().encode()


def package_files(root: Path, active: dict) -> dict[str, Path]:
    result = {}
    plan = layout(active)
    for sha, (source, _) in plan.items():
        path = root / "model_library/objects" / sha
        require(path.is_file() and digest(path) == sha, "预装模型对象损坏")
        result["stronghold_maa/" + source] = path
    marker = root / "model_library" / MARKER
    marker.write_bytes(_signature(plan))
    result["stronghold_maa/model_library/" + MARKER] = marker
    return result


def _checked_path(root: Path, rel: str) -> Path:
    from .model_store import _plain

    p = root
    for part in Path(rel).parts:
        p /= part
        require(_plain(p), "预装数据目录不能使用链接")
    return p


def _materialize(src: Path, dst: Path, sha: str) -> None:
    if dst.exists():
        require(dst.is_file() and digest(dst) == sha, "已存在不同的模型文件，已停止以保留本机数据")
        return
    dst.parent.mkdir(exist_ok=True, parents=True)
    try:
        os.link(src, dst)
    except OSError:
        # FAT/exFAT: share no data blocks. Complete a verified temporary copy first.
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            copy = Path(tmp) / "weight"
            shutil.copyfile(src, copy)
            require(digest(copy) == sha and not dst.exists(), "预装文件复制失败")
            copy.rename(dst)


def prepare(store) -> None:
    """First run only. Interrupted work can resume without resetting a user's settings."""
    marker = store.home / MARKER
    if not marker.exists():
        return
    from .model_store import _plain

    require(_plain(store.home) and _plain(marker) and marker.is_file() and _plain(store.db)
            and store.db.is_file(), "预装模型登记信息缺失")
    with file_lock(store.home / "writer.lock", timeout=90):
        if not marker.exists():
            return
        with store.connect() as db:
            plan = layout(store.active(db))
        require(marker.stat().st_size == 64 and marker.read_bytes() == _signature(plan),
                "预装模型登记与当前版本不一致，请完整解压到新目录")
        for sha, (source, targets) in plan.items():
            src = _checked_path(store.root, source)
            require(src.is_file() and digest(src) == sha, f"预装模型文件缺失或损坏 {source}")
            for name in targets:
                _materialize(src, _checked_path(store.root, name), sha)
        marker.unlink()
