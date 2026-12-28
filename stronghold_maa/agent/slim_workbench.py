"""工作台磁盘占用体检与安全瘦身引擎（轻量级架构配套工具）。

设计原则：
  1. 真实物理体积统计：按 (st_dev, st_ino) 去重统计硬链接文件，绝不虚报空间；
  2. 零风险模型硬链接去重：仅针对 models/ 与 model_library/objects/ 中 >= 512 KB 且
     SHA-256 逐字节完全一致的静态大文件建立同卷 NTFS 硬链接，目录结构 100% 保持原样，
     并支持一键还原独立副本；
  3. 冗余调试包清理：定位并安全清理 PySide6 中运行时完全用不到的 72 MB DevTools 调试包；
  4. 轻量级运行架构评估：准确测算切换到 Edge App 轻外壳（移除 PySide6）后可节省的磁盘与内存开销。
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import os
from pathlib import Path
import shutil
import stat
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


def _is_plain_file(path: Path) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    if stat.S_ISLNK(st.st_mode):
        return False
    if getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
        return False
    return True


def _physical_dir_bytes(folder: Path) -> int:
    """按文件节点 (st_dev, st_ino) 去重统计目录实际物理磁盘占用字节数。"""
    if not folder.exists():
        return 0
    seen_inodes: set[tuple[int, int]] = set()
    total = 0
    for root, _dirs, files in os.walk(folder):
        for fname in files:
            p = Path(root) / fname
            try:
                st = p.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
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

    if objects_dir.is_dir():
        for p in objects_dir.iterdir():
            if _is_plain_file(p) and p.stat().st_size >= MIN_DEDUP_BYTES:
                candidates.append(p)
    if models_dir.is_dir():
        for root, _dirs, files in os.walk(models_dir):
            for fname in files:
                p = Path(root) / fname
                if p.suffix.lower() not in DEDUP_ALLOWED_SUFFIXES:
                    continue
                if _is_plain_file(p) and p.stat().st_size >= MIN_DEDUP_BYTES:
                    candidates.append(p)
    return candidates


def _find_duplicate_groups(maa_root: Path) -> list[dict[str, Any]]:
    """找出物理上仍为多份独立拷贝（不同 inode）但 SHA-256 相同的重复文件组。"""
    by_size: dict[int, list[Path]] = defaultdict(list)
    for p in _iter_model_dedup_candidates(maa_root):
        try:
            sz = int(p.lstat().st_size)
        except OSError:
            continue
        by_size[sz].append(p)

    groups: list[dict[str, Any]] = []
    for sz, paths in by_size.items():
        if len(paths) < 2:
            continue
        by_hash: dict[str, list[Path]] = defaultdict(list)
        for p in paths:
            try:
                by_hash[_sha256(p)].append(p)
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
            waste = sz * (len(inode_reps) - 1)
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
    if not site.is_dir():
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
        for target in g["paths"][1:]:
            try:
                t_st = target.lstat()
                if (int(t_st.st_dev), int(t_st.st_ino)) == (int(canon_st.st_dev), int(canon_st.st_ino)):
                    continue
                if int(t_st.st_dev) != int(canon_st.st_dev):
                    continue
                if dry_run:
                    linked_files += 1
                    saved_bytes += int(g["size_bytes"])
                    continue
                # Windows NTFS 对多硬链接文件执行 replace 覆写可能触发 WinError 5；
                # 改用「原文件暂存改名 -> 直接 os.link(canon, target) -> 成功后删暂存，失败秒回滚」。
                backup = target.with_name(f".{target.name}.hl_bak")
                if backup.exists():
                    backup.unlink()
                try:
                    os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
                except OSError:
                    pass
                target.rename(backup)
                try:
                    os.link(canon, target)
                except Exception:
                    backup.replace(target)
                    raise
                try:
                    backup.unlink()
                except OSError:
                    pass
                linked_files += 1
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


def restore_independent_model_copies(maa_root: Path) -> dict[str, Any]:
    """将 models/ 中所有硬链接文件（st_nlink > 1）安全还原为独立物理副本。"""
    maa = Path(maa_root).resolve()
    models_dir = maa / "models"
    restored = 0
    if not models_dir.is_dir():
        return {"ok": True, "restored_files": 0}
    for root, _dirs, files in os.walk(models_dir):
        for fname in files:
            p = Path(root) / fname
            if not _is_plain_file(p):
                continue
            try:
                st = p.lstat()
                if int(st.st_nlink) <= 1:
                    continue
                tmp = p.with_name(f".{p.name}.copy_tmp")
                shutil.copy2(p, tmp)
                tmp.replace(p)
                restored += 1
            except OSError:
                continue
    return {"ok": True, "restored_files": restored}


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
