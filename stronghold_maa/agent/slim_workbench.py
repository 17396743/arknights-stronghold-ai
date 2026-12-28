"""工作台磁盘体检和模型文件去重。

统计按卷和文件编号去重。仅处理同卷、摘要一致的大型模型文件。
硬链接共享写入，编辑权重前应先还原独立副本。
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory
from typing import Any


MIN_DEDUP_BYTES = 512 * 1024  # 512 KB 以上大文件才参与去重

# 允许参与硬链接去重的只读静态扩展名（绝不触碰用户配置、日志、数据库或源码）
DEDUP_ALLOWED_SUFFIXES = frozenset({
    ".exe", ".bin", ".genrs", ".onnx", ".json", ".npz", ".pt", ".safetensors",
})

# PySide6 中仅用于 QtWebEngine DevTools 调试的冗余文件（正常使用零依赖）
QT_DEBUG_PATTERNS: tuple[str, ...] = (
    "resources/qtwebengine_devtools_resources.debug.pak",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _plain_path(path: Path, *, directory: bool = False) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return False
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    return kind(st.st_mode) and not getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


def _is_plain_file(path: Path) -> bool:
    return _plain_path(path)


def _plain_tree(root: Path, folder: Path) -> bool:
    current = root
    for component in folder.relative_to(root).parts:
        current /= component
        if not _plain_path(current, directory=True):
            return False
    return True


def _walk_files(folder: Path):
    # os.walk(..., followlinks=False) can still enter Windows junctions.
    if not _plain_path(folder, directory=True):
        return
    for root, dirs, files in os.walk(folder):
        parent = Path(root)
        dirs[:] = [d for d in dirs if _plain_path(parent / d, directory=True) and not d.startswith(".slim-")]
        for filename in files:
            path = parent / filename
            if _is_plain_file(path):
                yield path


def _physical_dir_bytes(folder: Path) -> int:
    """按文件节点 (st_dev, st_ino) 去重统计目录实际物理磁盘占用字节数。"""
    if not folder.exists():
        return 0
    seen_inodes: set[tuple[int, int]] = set()
    total = 0
    for p in _walk_files(folder):
        try:
            st = p.lstat()
        except OSError:
            continue
        key = (int(st.st_dev), int(st.st_ino))
        if key[1] != 0:
            if key in seen_inodes:
                continue
            seen_inodes.add(key)
        total += int(st.st_size)
    return total


def _iter_model_dedup_candidates(maa_root: Path) -> list[Path]:
    """扫描 models/ 与 model_library/objects/ 中允许去重的大型静态文件。"""
    candidates: list[Path] = []
    models_dir = maa_root / "models"
    objects_dir = maa_root / "model_library" / "objects"

    if _plain_tree(maa_root, objects_dir):
        candidates.extend(p for p in objects_dir.iterdir() if _is_plain_file(p)
                          and len(p.name) == 64 and all(c in "0123456789abcdef" for c in p.name))
    candidates.extend(p for p in _walk_files(models_dir) if p.suffix.lower() in DEDUP_ALLOWED_SUFFIXES)
    return candidates


def _find_duplicate_groups(maa_root: Path) -> list[dict[str, Any]]:
    """找出物理上仍为多份独立拷贝（不同 inode）但 SHA-256 相同的重复文件组。"""
    by_size: dict[int, list[Path]] = defaultdict(list)
    for p in _iter_model_dedup_candidates(maa_root):
        try:
            sz = int(p.lstat().st_size)
        except OSError:
            continue
        if sz >= MIN_DEDUP_BYTES:
            by_size[sz].append(p)

    groups: list[dict[str, Any]] = []
    for sz, paths in by_size.items():
        if len(paths) < 2:
            continue
        by_hash: dict[str, list[Path]] = defaultdict(list)
        for p in paths:
            try:
                digest = _sha256(p)
                if p.parent == maa_root / "model_library" / "objects" and digest != p.name:
                    continue
                by_hash[digest].append(p)
            except OSError:
                continue
        for sha, same_paths in by_hash.items():
            # 按 (st_dev, st_ino) 分组，仅统计真正占用多份磁盘空间的独立 inode
            inode_reps: dict[tuple[int, int], list[Path]] = defaultdict(list)
            for p in same_paths:
                try:
                    st = p.lstat()
                    inode_reps[(int(st.st_dev), int(st.st_ino))].append(p)
                except OSError:
                    continue
            if len(inode_reps) < 2:
                continue
            # 优先以 model_library/objects/ 中的对象文件作为规范母本
            objects_dir = (maa_root / "model_library" / "objects").resolve()
            ordered = sorted(
                same_paths,
                key=lambda x: (0 if x.resolve().parent == objects_dir else 1, str(x)),
            )
            try:
                primary = ordered[0].lstat()
                waste = sz * sum(
                    device == primary.st_dev and inode != primary.st_ino and len(files) == files[0].lstat().st_nlink
                    for (device, inode), files in inode_reps.items()
                )
            except OSError:
                continue
            groups.append({
                "sha256": sha,
                "size_bytes": sz,
                "copies": len(same_paths),
                "distinct_inodes": len(inode_reps),
                "waste_bytes": waste,
                "canonical": ordered[0],
                "paths": ordered,
            })
    groups.sort(key=lambda g: g["waste_bytes"], reverse=True)
    return groups


def _find_qt_debug_files(workspace_root: Path) -> list[Path]:
    site = workspace_root / "runtime" / "python" / "Lib" / "site-packages" / "PySide6"
    if not _plain_tree(workspace_root, site / "resources"):
        return []
    found: list[Path] = []
    for rel in QT_DEBUG_PATTERNS:
        p = site / rel
        if _is_plain_file(p):
            found.append(p)
    return found


def analyze_footprint(maa_root: Path) -> dict[str, Any]:
    """只读体检当前工作台体积分布，量化模型重复、PySide6、OpenCV 与缓存占用。"""
    maa = Path(maa_root).resolve()
    workspace = maa.parent
    runtime_dir = workspace / "runtime"
    site_pkgs = runtime_dir / "python" / "Lib" / "site-packages"

    total_bytes = _physical_dir_bytes(workspace) if runtime_dir.is_dir() else _physical_dir_bytes(maa)
    maa_bytes = _physical_dir_bytes(maa)
    runtime_bytes = _physical_dir_bytes(runtime_dir) if runtime_dir.is_dir() else 0
    pyside_bytes = (
        _physical_dir_bytes(site_pkgs / "PySide6") + _physical_dir_bytes(site_pkgs / "shiboken6")
        if site_pkgs.is_dir()
        else 0
    )
    cv2_bytes = _physical_dir_bytes(site_pkgs / "cv2") if site_pkgs.is_dir() else 0
    ffmpeg_bytes = 0
    if (site_pkgs / "cv2").is_dir():
        for p in (site_pkgs / "cv2").glob("opencv_videoio_ffmpeg*.dll"):
            if _is_plain_file(p):
                ffmpeg_bytes += int(p.lstat().st_size)

    models_bytes = _physical_dir_bytes(maa / "models")
    lib_bytes = _physical_dir_bytes(maa / "model_library")
    debug_bytes = _physical_dir_bytes(maa / "debug")
    ocr_rec = maa / "resource" / "base" / "model" / "ocr" / "rec.onnx"
    ocr_rec_bytes = int(ocr_rec.lstat().st_size) if _is_plain_file(ocr_rec) else 0

    dup_groups = _find_duplicate_groups(maa)
    dup_waste_bytes = sum(int(g["waste_bytes"]) for g in dup_groups)
    qt_debug_files = _find_qt_debug_files(workspace)
    qt_debug_bytes = sum(int(p.lstat().st_size) for p in qt_debug_files)

    def _mb(n: int) -> float:
        return round(n / (1024 * 1024), 2)

    projected_dedup = max(0, total_bytes - dup_waste_bytes - qt_debug_bytes)
    projected_lite = max(0, total_bytes - dup_waste_bytes - pyside_bytes)

    return {
        "ok": True,
        "workspace_root": str(workspace),
        "maa_root": str(maa),
        "has_bundled_runtime": runtime_dir.is_dir(),
        "total_mb": _mb(total_bytes),
        "stronghold_maa_mb": _mb(maa_bytes),
        "runtime_mb": _mb(runtime_bytes),
        "pyside6_mb": _mb(pyside_bytes),
        "qt_debug_pak_mb": _mb(qt_debug_bytes),
        "cv2_mb": _mb(cv2_bytes),
        "cv2_ffmpeg_mb": _mb(ffmpeg_bytes),
        "models_mb": _mb(models_bytes),
        "model_library_mb": _mb(lib_bytes),
        "debug_cache_mb": _mb(debug_bytes),
        "ocr_rec_mb": _mb(ocr_rec_bytes),
        "duplicate_groups": len(dup_groups),
        "duplicate_waste_mb": _mb(dup_waste_bytes),
        "top_duplicates": [
            {
                "name": g["canonical"].name,
                "size_mb": _mb(g["size_bytes"]),
                "distinct_inodes": g["distinct_inodes"],
                "waste_mb": _mb(g["waste_bytes"]),
            }
            for g in dup_groups[:6]
        ],
        "projected_after_safe_slim_mb": _mb(projected_dedup),
        "projected_lite_no_pyside_mb": _mb(projected_lite),
    }


def deduplicate_models_hardlink(maa_root: Path, *, dry_run: bool = True) -> dict[str, Any]:
    """用同卷 NTFS 硬链接合并 models/ 与 model_library/objects/ 的重复只读大文件。"""
    maa = Path(maa_root).resolve()
    groups = _find_duplicate_groups(maa)
    linked_files = 0
    saved_bytes = 0
    skipped_errors: list[str] = []

    for g in groups:
        canon: Path = g["canonical"]
        try:
            canon_st = canon.lstat()
        except OSError as exc:
            skipped_errors.append(f"{canon.name}: {exc}")
            continue
        replaced = Counter()
        for target in g["paths"][1:]:
            try:
                st = target.lstat()
                key = (st.st_dev, st.st_ino)
                if st.st_dev != canon_st.st_dev or st.st_ino == canon_st.st_ino:
                    continue
                if not dry_run:
                    if not all(_plain_tree(maa, p.parent) and _is_plain_file(p) for p in (canon, target)):
                        raise OSError("目录或文件已变更")
                    # Never rename the original out of the way. Keep any old
                    # .hl_bak intact and publish only a verified sibling link.
                    with TemporaryDirectory(prefix=".slim-", dir=target.parent) as temp:
                        link = Path(temp) / "link"
                        os.link(canon, link)
                        if _sha256(link) != g["sha256"] or _sha256(target) != g["sha256"]:
                            raise OSError("扫描后文件内容发生变化")
                        link.replace(target)
                linked_files += 1
                replaced[key] += 1
                # Bytes are reclaimed only when the last link goes away.
                if (replaced[key] if dry_run else 1) == st.st_nlink:
                    saved_bytes += int(g["size_bytes"])
            except OSError as exc:
                skipped_errors.append(f"{target.name}: {exc}")

    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "groups_processed": len(groups),
        "linked_files": linked_files,
        "saved_mb": round(saved_bytes / (1024 * 1024), 2),
        "skipped_errors": skipped_errors[:10],
    }


def restore_independent_model_copies(maa_root: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """仅拆分模型目录内的静态文件，保留对象库和无关文件。"""
    maa = Path(maa_root).resolve()
    restored = 0
    errors = []
    for p in _walk_files(maa / "models"):
        if p.suffix.lower() not in DEDUP_ALLOWED_SUFFIXES:
            continue
        try:
            st = p.lstat()
            if st.st_size < MIN_DEDUP_BYTES or st.st_nlink <= 1:
                continue
            if not dry_run:
                with TemporaryDirectory(prefix=".slim-", dir=p.parent) as temp:
                    tmp = Path(temp) / "copy"
                    shutil.copy2(p, tmp)
                    if _sha256(tmp) != _sha256(p):
                        raise OSError("复制期间文件内容发生变化")
                    tmp.replace(p)
            restored += 1
        except OSError as exc:
            errors.append(f"{p.name}: {exc}")
    return {"ok": True, "dry_run": dry_run, "restored_files": restored, "skipped_errors": errors[:10]}


def clean_qt_debug_resources(maa_root: Path, *, dry_run: bool = True) -> dict[str, Any]:
    """安全清理 PySide6 运行时用不到的 DevTools 调试包（约 72 MB）。"""
    workspace = Path(maa_root).resolve().parent
    targets = _find_qt_debug_files(workspace)
    removed: list[str] = []
    saved_bytes = 0
    for p in targets:
        try:
            sz = int(p.lstat().st_size)
        except OSError:
            continue
        if not dry_run:
            try:
                p.unlink()
            except OSError:
                continue
        removed.append(str(p.relative_to(workspace)))
        saved_bytes += sz
    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "removed": removed,
        "saved_mb": round(saved_bytes / (1024 * 1024), 2),
    }
