"""工作台体积体检与安全瘦身命令行工具。

用法示例：
  python -X utf8 slim_workbench.py analyze           # 只读查看各项空间占用与可瘦身空间
  python -X utf8 slim_workbench.py dedup --apply     # 同卷 NTFS 硬链接合并模型重复文件（立省约 675 MB）
  python -X utf8 slim_workbench.py restore-copies    # 一键还原所有硬链接为独立副本
  python -X utf8 slim_workbench.py clean-qt --apply  # 清理 PySide6 无用 DevTools 调试包（约 72 MB）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent.slim_workbench import (  # noqa: E402
    analyze_footprint,
    clean_qt_debug_resources,
    deduplicate_models_hardlink,
    restore_independent_model_copies,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StrongholdMAA 体积体检与安全瘦身工具")
    parser.add_argument(
        "action",
        choices=("analyze", "dedup", "restore-copies", "clean-qt"),
        default="analyze",
        nargs="?",
        help="执行动作：analyze（体检）、dedup（硬链接去重）、restore-copies（还原独立副本）、clean-qt（清理 Qt 调试包）",
    )
    parser.add_argument("--apply", action="store_true", help="真正落盘执行（省略时仅演练预览，不改动文件）")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    args = parser.parse_args(argv)

    if args.action == "analyze":
        res = analyze_footprint(_ROOT)
    elif args.action == "dedup":
        res = deduplicate_models_hardlink(_ROOT, dry_run=not args.apply)
    elif args.action == "restore-copies":
        res = restore_independent_model_copies(_ROOT)
    else:
        res = clean_qt_debug_resources(_ROOT, dry_run=not args.apply)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
