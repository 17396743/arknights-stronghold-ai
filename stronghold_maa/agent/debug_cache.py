"""File retention shared with the workbench, independent of the live game agent."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

from .runtime import debug_dir as runtime_debug_dir, live_task_running

_PROJECT_DIR = Path(__file__).resolve().parents[1]


def _is_pid_alive(pid: int) -> bool:
    """安全探测进程是否存活（Windows 使用 OpenProcess+GetExitCodeProcess，严禁 os.kill(pid, 0) 误发 CTRL_C_EVENT！）。"""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        try:
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                # ERROR_ACCESS_DENIED (5) 表示进程存在但无权打开
                return ctypes.get_last_error() == 5
            try:
                exit_code = wintypes.DWORD()
                if k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return False
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def cleanup_debug_cache(
    debug_dir: Path | None = None,
    *,
    max_bak_logs: int = 1,
    max_diag_images: int = 8,
    max_log_mb: float = 30.0,
    clear_all: bool = False,
    remove_pycache: bool = False,
    workspace_dir: Path | None = None,
) -> dict[str, Any]:
    """
    清理 MaaFramework 轮转日志、过时报错截图与编译缓存，防止长时间托管占满磁盘。
      - 永远保护 manual_control.json（用户手动纠正设置）；
      - 自动限额模式（clear_all=False）保留最新 1 份不超限 .bak.log、每类最新 8 张诊断截图及实时预览/状态文件；
      - 手动深度模式（clear_all=True）清空全部 .bak.log、报错与标定截图，并按需清理项目 __pycache__。
    """
    dbg = debug_dir or (runtime_debug_dir())
    removed_cnt = 0
    freed_bytes = 0

    def _safe_mtime(p: Path) -> float:
        try:
            return float(p.stat().st_mtime)
        except OSError:
            return 0.0

    def _try_unlink(p: Path, *, truncate_fallback: bool = False) -> None:
        nonlocal removed_cnt, freed_bytes
        try:
            if not p.is_file():
                return
            sz = int(p.stat().st_size)
            p.unlink()
            removed_cnt += 1
            freed_bytes += sz
        except OSError:
            if not truncate_fallback:
                return
            # Windows 下 MaaFramework 当前进程或运行中任务会持有 maafw.log 句柄导致 unlink 报 WinError 32；
            # 改为 r+b 原地 truncate(0) 可在不中断任务的情况下立刻释放上百 MB 日志占用！
            try:
                sz = int(p.stat().st_size)
                if sz <= 0:
                    return
                with open(p, "r+b") as fh:
                    fh.truncate(0)
                new_sz = int(p.stat().st_size)
                delta = max(0, sz - new_sz)
                if delta > 0:
                    removed_cnt += 1
                    freed_bytes += delta
            except OSError:
                pass

    if dbg.is_dir():
        max_bytes = max(0, int(float(max_log_mb) * 1024 * 1024))
        protected_names = {"manual_control.json", "memory_override.json"}
        if not clear_all:
            protected_names.update({"last_self_check.png", "ai_memory_state.json", "run_live.pid"})

        # 1) 清理残留临时文件（*.tmp*）
        for p in list(dbg.rglob("*")):
            if p.is_file() and ".tmp" in p.name.lower() and p.name not in protected_names:
                _try_unlink(p)

        # 2) 清理 maafw.bak.*.log（支持被占用时原地截断兜底）
        bak_logs = sorted(dbg.glob("maafw.bak.*.log"), key=_safe_mtime, reverse=True)
        kept_baks = 0
        for fp in bak_logs:
            if clear_all:
                _try_unlink(fp, truncate_fallback=True)
                continue
            try:
                sz = int(fp.stat().st_size)
            except OSError:
                continue
            if kept_baks < max(0, int(max_bak_logs)) and sz <= max_bytes:
                kept_baks += 1
            else:
                _try_unlink(fp, truncate_fallback=True)

        # 3) 清理主日志 maafw.log（超限或深度清理时优先删除，被句柄占用时自动原地 truncate(0) 释放空间！）
        main_log = dbg / "maafw.log"
        if main_log.is_file() and not live_task_running(dbg):
            try:
                if clear_all or int(main_log.stat().st_size) > max_bytes:
                    _try_unlink(main_log, truncate_fallback=True)
            except OSError:
                pass

        # 4) 清理报错截图与诊断截图
        on_err_dir = dbg / "on_error"
        if on_err_dir.is_dir():
            err_imgs = sorted(on_err_dir.glob("*.png"), key=_safe_mtime, reverse=True)
            targets = err_imgs if clear_all else err_imgs[max(0, int(max_diag_images)) :]
            for fp in targets:
                _try_unlink(fp)
            if clear_all:
                try:
                    if not any(on_err_dir.iterdir()):
                        on_err_dir.rmdir()
                except OSError:
                    pass

        for pat in ("equip_calib_*.png", "strategy_page_*.png", "flow_stuck_*.png"):
            diag_imgs = sorted(dbg.glob(pat), key=_safe_mtime, reverse=True)
            targets = diag_imgs if clear_all else diag_imgs[max(0, int(max_diag_images)) :]
            for fp in targets:
                _try_unlink(fp)

        # 5) 深度清理闲置 PID 文件（若进程不在运行则清理）
        if clear_all:
            pid_file = dbg / "run_live.pid"
            if pid_file.is_file():
                pid_alive = False
                try:
                    pid_val = int(pid_file.read_text(encoding="utf-8").strip())
                    if pid_val > 0 and pid_val != os.getpid():
                        pid_alive = _is_pid_alive(pid_val)
                except Exception:
                    pid_alive = False
                if not pid_alive:
                    _try_unlink(pid_file)

    # 6) 清理核心 Python 模块编译缓存（__pycache__ / .pytest_cache）
    if remove_pycache:
        ws = workspace_dir or _PROJECT_DIR.parent
        for sub in ("stronghold_maa", "stronghold_rl_ai"):
            sub_dir = ws / sub
            if not sub_dir.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(sub_dir, topdown=False):
                dp = Path(dirpath)
                if dp.name in ("__pycache__", ".pytest_cache"):
                    for fn in filenames:
                        _try_unlink(dp / fn)
                    try:
                        dp.rmdir()
                    except OSError:
                        pass

    rem_bytes = 0
    if dbg.is_dir():
        for p in dbg.rglob("*"):
            try:
                if p.is_file():
                    rem_bytes += int(p.stat().st_size)
            except OSError:
                pass

    return {
        "removed_files": removed_cnt,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "remaining_mb": round(rem_bytes / (1024 * 1024), 2),
    }
