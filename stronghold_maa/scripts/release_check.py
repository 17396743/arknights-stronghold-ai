"""打包前核对分支、其他工作区和打包来源。只检查，不改动其他人的工作树。"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
LEDGER = "stronghold-release-review.json"
DEPENDENCY = re.compile(
    r"(stronghold_(?:maa|rl_ai)/requirements(?:[-.][\w-]+)?\.txt"
    r"|stronghold_maa/frontend/package(?:-lock)?\.json)"
)
# These public changes were ported, with the common model selector replacing
# the old per-mode lists. Do not exempt the branch name or any later commit.
PORTS = {
    oid: {"included_by": "ff763ac4af3b707b757f8ccf2b6ffa6106668269",
          "reason": "模型库和社区运行器已并入共用模型与引擎实现，保留新版选模逻辑"}
    for oid in ("0dd8c2515a54893c29a345d1fda223c7f4bc115a", "b31f85cebff66dd56b902fba5d1ce32b5c068975")
}


def _git(repo, *args, codes=(0,)):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(["git", *args], cwd=repo, stdin=subprocess.DEVNULL,
                            capture_output=True, timeout=90, env=env)
    if result.returncode not in codes:
        # Remote diagnostics may contain a private repository URL.
        raise RuntimeError(f"Git {args[0]} 核对失败，请检查仓库、网络和远端访问权限")
    return result


def git(repo, *args):
    return _git(repo, *args).stdout.decode("utf-8").rstrip("\n")


def _ancestor(repo, oid, head):
    return _git(repo, "merge-base", "--is-ancestor", oid, head, codes=(0, 1)).returncode == 0


def _fingerprint(path: Path, head: str) -> tuple[int, str]:
    status = _git(path, "status", "--porcelain=v1", "--no-renames", "-zuall").stdout
    if not status:
        return 0, ""
    digest = hashlib.sha256(head.encode() + b"\0" + status)
    digest.update(_git(path, "diff", "--cached", "--raw", "--no-abbrev", "-z").stdout)
    entries = status.rstrip(b"\0").split(b"\0")
    for entry in entries:
        file = path / entry[3:].decode("utf8")
        if file.is_symlink():
            digest.update(os.fsencode(os.readlink(file)))
        elif file.is_file():
            with file.open("rb") as stream:
                h = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
                digest.update(h.digest())
        elif file.exists():
            raise RuntimeError(f"需单独检查工作区内的子仓库 {file}")
        else:
            digest.update(b"\0deleted\0")
    return len(entries), digest.hexdigest()


def ledger_path(repo):
    return Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")) / LEDGER


def inspect_sources(repo: Path = ROOT) -> dict:
    repo = repo.resolve()
    if Path(git(repo, "rev-parse", "--show-toplevel")).resolve() != repo:
        raise RuntimeError("请从完整的 Git 项目运行打包检查")
    head = git(repo, "rev-parse", "HEAD")
    tree = git(repo, "rev-parse", "HEAD^{tree}")
    ledger = ledger_path(repo)
    reviews = json.loads(ledger.read_bytes()) if ledger.exists() else {}
    rows = []

    @lru_cache(None)
    def included(oid):
        return _ancestor(repo, oid, head)

    def review(key):
        item = reviews.get(key, PORTS.get(key, {}))
        anchor = item.get("included_by", "")
        if re.fullmatch("[a-f0-9]{40}", anchor) and included(anchor):
            return str(item.get("reason", "")).strip()
        return ""

    tips = {}
    for line in git(repo, "for-each-ref", "--format=%(objectname) %(refname:strip=2)", "refs/heads").splitlines():
        oid, name = line.split(" ", 1)
        tips["local/" + name] = oid

    for entry in git(repo, "worktree", "list", "--porcelain", "-z").strip("\0").split("\0\0"):
        fields = dict(line.partition(" ")[::2] for line in entry.split("\0"))
        if "bare" in fields:
            continue
        path = Path(fields["worktree"])
        oid = fields["HEAD"]
        if "detached" in fields:
            tips["detached/" + str(path)] = oid
        label = "worktree/" + str(path)
        if not path.is_dir() or not (path / ".git").exists():
            rows.append(dict(source=label, status="blocked", reason="登记的工作区无法读取"))
            continue
        count, key = _fingerprint(path, oid)
        if count:
            reason = "" if path.resolve() == repo else review(key)
            rows.append(dict(source=label, commit=oid, fingerprint=key, count=count,
                             status="reviewed" if reason else "blocked",
                             reason=reason or "存在未提交或未核对的工作区改动"))

    # Read the server, not stale origin/* branches left behind by closed PRs.
    remote = git(repo, "ls-remote", "--heads", "origin")
    for line in remote.splitlines():
        oid, ref = line.split("\t", 1)
        tips["origin/" + ref.removeprefix("refs/heads/")] = oid
    if "origin/main" not in tips:
        raise RuntimeError("远端缺少 main，无法确认发版基线")

    @lru_cache(None)
    def simulate(oid):
        result = _git(repo, "merge-tree", "--write-tree", "--no-messages", "--name-only", "-z",
                      head, oid, codes=(0, 1))
        parts = result.stdout.rstrip(b"\0").split(b"\0")
        if result.returncode:
            return "conflict", len(parts) - 1
        return ("same" if parts[0].decode() == tree else "clean"), 0

    for label, oid in sorted(tips.items()):
        source, branch = label.split("/", 1)
        if source == "origin" and _git(repo, "cat-file", "-e", oid, codes=(0, 1, 128)).returncode:
            _git(repo, "fetch", "--quiet", "--no-tags", "--no-write-fetch-head",
                 "--refmap=", "origin", "refs/heads/" + branch)
        row = dict(source=label, commit=oid)
        rows.append(row)
        if included(oid):
            row.update(status="included")
            continue
        if label == "origin/main":
            row.update(status="blocked", reason="请先合入最新远端 main")
            continue
        reason = review(oid)
        if reason:
            row.update(status="reviewed", reason=reason)
            continue
        result, conflicts = simulate(oid)
        row.update(merge=result, conflicts=conflicts)
        if result == "same":
            row.update(status="included", reason="试合并后文件树一致")
            continue
        if branch.startswith("dependabot/"):
            names = git(repo, "diff", "--name-only", "-z", f"{head}...{oid}").strip("\0").split("\0")
            if all(DEPENDENCY.fullmatch(name) for name in names):
                row.update(status="separate", reason="自动依赖升级，单独核验")
                continue
        if branch.startswith("preview/"):
            row.update(status="separate", reason="预览分支，单独核验")
            continue
        row.update(status="blocked", reason=f"{conflicts} 个冲突文件" if conflicts else "可以合并，尚未合入")
    return dict(head=head, main=tips["origin/main"], entries=rows)


def require_sources(repo: Path = ROOT, *, expected: str = "", report: Path | None = None) -> str:
    summary = inspect_sources(repo)
    if report is not None:
        report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    blocked = []
    for row in summary["entries"]:
        if row["status"] == "blocked":
            blocked.append(row["source"])
        if row["status"] != "included":
            print(f'[{row["status"]}] {row["source"]} {row["reason"]} {row.get("merge", "")}')
    if blocked:
        raise RuntimeError("发布已停止，请处理未合入的改动或冲突：" + "、".join(blocked))
    if expected and expected != summary["head"]:
        raise RuntimeError("构建期间源码版本已变化，请重新打包")
    print(f'[来源核对通过] {summary["head"][:10]} · main {summary["main"][:10]}')
    return summary["head"]


def portable_text(repo: Path, package: str, names: set[str]) -> dict[str, bytes]:
    """Reproduce the packaging edits from the verified checkout, never from the input ZIP."""
    if __package__:
        from . import build_portable_release as builder
    else:
        import build_portable_release as builder
    desktop = package in (builder.FULL_EXPERIENCE_DIR, builder.ON_DEMAND_DIR)
    coop = desktop or package == builder.COMPLETE_DIR
    app = repo / "stronghold_maa"
    paths = ("web_ui.py", "run_live.py", "interface.json", "agent/main.py",
             "agent/onnx_brain.py", "agent/vision.py", "agent/alphaark_policy.py")
    with tempfile.TemporaryDirectory(prefix="verify-portable-") as tmp:
        root = Path(tmp)
        stage = root / "stronghold_maa"
        for relative in [*("stronghold_maa/" + name for name in paths),
                         "nana_placement/adapter.py", "nana_placement/full_rule_agent.py",
                         "nana_placement/placer.py", "live_log_visualizer/server.py"]:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo / relative, target)
        builder._stage_workbench(app / "ui", stage / "ui")
        if "models/alphaark/manifest.json" in names:
            manifest = stage / "models/alphaark/manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.touch()
        builder._sanitize_staged_files(root, keep_coop=coop)
        if coop:
            builder._enable_portable_high_risk_verification(root)
        result = {p: (stage / p).read_bytes() for p in (*paths, "ui/index.html")}
        if desktop:
            for name in ("desktop_app.py", "overlay_window.py"):
                result[name] = (app / name).read_bytes()
        return result


def verify_engine_assets(names, read):
    """Check the shipped binary and every optional asset against code-owned digests."""
    from agent import alphaark_v040 as aa, engine_profiles as profiles, gpu_assets

    def verify(name, digest):
        if name not in names or hashlib.sha256(read(name)).hexdigest() != digest:
            raise ValueError(f"程序包组件缺失或已改变 {name}")

    from agent.siracusa_placement import LEADERS
    from agent.model_registry import DELISTED_040
    if f"models/{aa.ID}/manifest.json" in names:
        for name in names:
            if name.startswith(tuple(f"{base}/{key}/" for base in ("models", "weights/placement", "weights/economy")
                                     for key in (*DELISTED_040, "solo20"))):
                raise ValueError(f"新版程序包混入已下架模型 {name}")
        if "models/siracusa_v23/manifest.json" in names:
            for rel, expected in LEADERS.items():
                full = "models/siracusa_v23/" + rel
                packed = "weights/placement/siracusa_v23/" + rel.rsplit("/", 1)[1]
                verify(packed if "model_library/packed-v1" in names else full, expected)
    binary = "bin/stronghold_engine_cpu.exe"
    if "gpu/stronghold_engine_gpu.exe" in names:
        raise ValueError("混入旧版独立 GPU 引擎")
    if binary in names:
        verify(binary, profiles.ENGINE_SHA256)
        registry = "alphaark/engine_profiles.json"
        if (registry not in names
                or hashlib.sha256(read(registry).replace(b"\r\n", b"\n")).hexdigest() != profiles.REGISTRY_SHA256):
            raise ValueError("统一引擎配置表摘要不符")
    for prefix, manifest, digest, key in [
            (f"models/{aa.ID}/", "manifest.json", aa.MANIFEST_SHA256, "sha256"),
            ("gpu/", "runtime/manifest.json", gpu_assets.RUNTIME, "files")]:
        present = {n for n in names if n.startswith(prefix) and not n.endswith("/")}
        if not present:
            continue
        verify(binary, profiles.ENGINE_SHA256)
        verify(prefix + manifest, digest)
        folder = (prefix + manifest).rsplit("/", 1)[0] + "/"
        expected = {folder + k: v for k, v in json.loads(read(prefix + manifest))[key].items()}
        if prefix == "gpu/":
            expected.update({"gpu/encoders/" + k + ".json": v for k, v in gpu_assets.TEMPLATES.items()})
        if prefix.startswith("models/") and "model_library/packed-v1" in names:
            # The compact archive stores each shared object just once. Work
            # from verified bytes without opening an untrusted SQLite file.
            if not present <= set(expected) | {prefix + manifest}:
                raise ValueError(f"预装模型包含未知文件 {prefix}")
            # A single object can supply multiple model paths, including
            # another path in this very release (e.g. the v3.1.1 loadout).
            missing = set(expected.values())
            for name, check in expected.items():
                if name in present:
                    verify(name, check)
                    missing.discard(check)
            for path in sorted(names - present):
                if not missing:
                    break
                if path.startswith(("models/", "weights/")):
                    missing.discard(hashlib.sha256(read(path)).hexdigest())
            if missing:
                raise ValueError("AlphaArk v0.4.0 预装对象缺失")
        else:
            if present != set(expected) | {prefix + manifest}:
                raise ValueError(f"程序包组件清单不一致 {prefix}")
            for name, check in expected.items():
                verify(name, check)


def verify_archive(path: Path, head: str, repo: Path = ROOT, *, staged: Path | None = None) -> dict:
    """Verify the actual program selected for a repack, without unpacking any assets."""
    sys.path.insert(0, str(ROOT / "stronghold_maa"))
    try:
        from agent.build_identity import CODE_PATTERNS, hash_code
    finally:
        sys.path.pop(0)
    app = repo / "stronghold_maa"
    with zipfile.ZipFile(path) as z:
        markers = [name for name in z.namelist()
                   if re.fullmatch(r"[^/\\]+/stronghold_maa/BUILD\.json", name)]
        if len(markers) != 1:
            raise ValueError("必须且只能有一份程序构建信息")
        prefix = markers[0].removesuffix("BUILD.json")
        seen, names = set(), set()
        for name in z.namelist():
            if (not name.startswith(prefix.split("/")[0] + "/") or "\\" in name or ":" in name
                    or any(p in (".", "..") for p in name.split("/")) or "//" in name):
                raise ValueError("压缩包路径不规范")
            if name.casefold() in seen:
                raise ValueError("压缩包文件重名")
            seen.add(name.casefold())
            if name.startswith(prefix):
                names.add(name[len(prefix):])
            elif "/stronghold_maa/" in name.casefold():
                raise ValueError("压缩包混有其他安装目录")

        def read(name):
            return z.read(prefix + name)

        verify_engine_assets(names, read)
        doc = json.loads(read("BUILD.json"))
        rev = doc.get("revision") if isinstance(doc, dict) else None
        if not isinstance(rev, str) or not re.fullmatch("[a-f0-9]{7,40}", rev):
            raise ValueError("便携包未标注有效提交")
        if not head.startswith(rev):
            # A PR merge commit can point at the same tree as the build.
            if git(repo, "rev-parse", "--verify", rev + "^{tree}") != git(repo, "rev-parse", head + "^{tree}"):
                raise ValueError("程序包与发版提交不同，请重新构建")
        paths = sorted(names, key=Path)
        ordered = (name for pattern in CODE_PATTERNS for name in paths
                   if name.count("/") == pattern.count("/") and PurePosixPath(name).match(pattern))
        if hash_code(ordered, read) != doc.get("code_id"):
            raise ValueError("压缩包内程序与构建指纹不一致")

        # A freshly stamped but incomplete stage must not pass on its own hash.
        mandatory = {"VERSION", "web_ui.py", "run_live.py", "resource/base/pipeline/stronghold.json",
                     "ui/index.html"}
        for pattern in ("agent/*.py", "ui/*.js", "ui/*.css"):
            mandatory.update(p.relative_to(app).as_posix() for p in app.glob(pattern))
        mandatory.discard("ui/editor.js")
        # Re-run the release transforms for the actual package kind. Even a
        # correctly stamped stage could have been copied from a stale checkout.
        expected = {}
        if (app / "scripts/build_portable_release.py").is_file():
            package = prefix.split("/")[0]
            expected = portable_text(repo, package, names)
            mandatory.update(expected)
            mandatory.update({"mcp_server.py", "model_library.py", "slim_workbench.py"})
            if "alphaark/engine_profiles.json" in names or "desktop_app.py" in expected:
                mandatory.add("alphaark/engine_profiles.json")
            if "bin/stronghold_engine_cpu.exe" in names:
                mandatory.update({"alphaark/README.md", "alphaark/NOTICE.md", "alphaark/upstream-NOTICE.md"})
        for name in sorted(mandatory):
            if name not in names:
                raise ValueError(f"程序缺少 {name}")
            body = read(name)
            if staged is not None and body != (staged / name).read_bytes():
                raise ValueError(f"压缩包与暂存目录不一致 {name}")
            source = expected[name] if name in expected else (app / name).read_bytes()
            # Only the optional local Node evaluation build changes this notice.
            if name == "web_ui.py" and "packet_sidecar/dist/sidecar.cjs" in names:
                body = body.replace("PR16 本地验收版，请用随附的 .sha256 文件核对压缩包。".encode(),
                                    "请对照项目发布页核验下载包的 SHA-256。".encode(), 1)
            if body.replace(b"\r\n", b"\n") != source.replace(b"\r\n", b"\n"):
                raise ValueError(f"压缩包包含旧版 {name}")
        index = read("ui/index.html").decode("utf8")
        if "ui/editor.js" in names or 'id="panelEditor"' in index:
            raise ValueError("发布包不应包含开发编辑器")
        for asset in re.findall(r'(?:src|href)="/(ui/[\w.-]+\.(?:js|css))"', index):
            if asset not in names:
                raise ValueError(f"界面资源缺失 {asset}")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="本地核对报告，包含工作区路径，请勿随包分发")
    parser.add_argument("--archive", type=Path, help="同时核对已构建的便携包")
    args = parser.parse_args()
    head = require_sources(report=args.report)
    if args.archive:
        print("程序包已核对", verify_archive(args.archive, head)["code_id"])


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired, zipfile.BadZipFile) as exc:
        raise SystemExit(str(exc))
