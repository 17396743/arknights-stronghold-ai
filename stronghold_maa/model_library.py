"""Command line interface for the model library shared with the workbench."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "stronghold_rl_ai"))
sys.path.insert(0, str(ROOT))

from agent.model_library import ModelLibrary  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="卫戍协议 · 模型库")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="查看缓存目录、安装状态与历史版本")
    actions.add_parser("sync", help="从公开模型库更新目录")
    install = actions.add_parser("install", help="按需安装或登记原有模型")
    install.add_argument("id")
    install.add_argument("--from-dir", type=Path, help="仅使用该目录的 catalog.json 和 ZIP")
    use = actions.add_parser("use", help="离线切换至已安装过的版本")
    use.add_argument("id")
    use.add_argument("version")
    actions.add_parser("verify", help="校验当前版本").add_argument("id")
    local = actions.add_parser("import-onnx", help="导入可信本地通用 ONNX 与同名配套网络")
    local.add_argument("path", type=Path)
    local.add_argument("--id", required=True)
    local.add_argument("--version", required=True)
    local.add_argument("--name", default="")
    args = parser.parse_args()
    library = ModelLibrary(ROOT)
    try:
        if args.action == "list":
            print(json.dumps(library.list(), ensure_ascii=False, indent=2))
        elif args.action == "sync":
            print(library.sync())
        elif args.action == "install":
            print(library.install(args.id, args.from_dir, print))
        elif args.action == "use":
            print(library.use(args.id, args.version))
        elif args.action == "verify":
            print(library.verify(args.id))
        else:
            print(library.import_onnx(args.path, args.id, args.version, args.name))
    except (ValueError, OSError, sqlite3.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, f"模型库操作失败 · {exc}\n")


if __name__ == "__main__":
    main()
