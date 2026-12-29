"""Identify a running workbench by shipped code, independent of its install path."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


CODE_PATTERNS = (
    "*.py", "agent/*.py", "ui/*.js", "ui/*.css", "ui/index.html",
    "resource/base/pipeline/stronghold.json", "alphaark/engine_profiles.json",
)


def hash_code(names, read) -> str:
    """Use the same ordered relative paths and native bytes for folders and ZIP files."""
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf8") + b"\0")
        digest.update(hashlib.sha256(read(name)).digest())
    return digest.hexdigest()


def code_id(root: Path) -> str:
    """Only read application code. Profiles, API keys, weights and logs are excluded."""
    names = (file.relative_to(root).as_posix()
             for pattern in CODE_PATTERNS for file in sorted(root.glob(pattern))
             if not file.is_symlink() and file.is_file())
    return hash_code(names, lambda name: (root / name).read_bytes())


def stamp_build(root: Path, source: Path) -> None:
    revision = ""
    # Windows can drop empty variables when os.environ is restored, leaving
    # Git's numbered key/value settings incomplete in an inherited process.
    env = os.environ.copy()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"], cwd=source,
            timeout=4, text=True, stderr=subprocess.DEVNULL, env=env,
        ).strip()
        if not re.fullmatch(r"[a-f0-9]{7,40}", revision):
            revision = ""
        if revision and subprocess.call(
            ["git", "diff", "--quiet", "HEAD", "--", "."], cwd=source, timeout=5, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ):
            revision = ""
    except (OSError, subprocess.SubprocessError):
        revision = ""
    doc = {"revision": revision, "code_id": code_id(root)}
    (root / "BUILD.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf8")


@lru_cache(maxsize=4)
def build_info(root: Path) -> dict:
    """Identify a mixed installation once on launch without blocking a game."""
    try:
        version = (root / "VERSION").read_text(encoding="utf-8-sig").strip()
        if not re.fullmatch(r"[0-9.]{3,18}", version):
            version = ""
    except (OSError, ValueError):
        version = ""
    info = dict(version=version, revision="", code_id="", state="source", folder=root.parent.name)
    marker = root / "BUILD.json"
    if not marker.exists():
        return info
    try:
        doc = json.loads(marker.read_bytes())
        actual = code_id(root)
        revision = doc.get("revision")
        info.update(code_id=actual[:10], state="matched" if actual == doc["code_id"] else "changed")
        if isinstance(revision, str) and re.fullmatch(r"[a-f0-9]{7,40}", revision):
            info["revision"] = revision
    except (AttributeError, KeyError, OSError, ValueError):
        info["state"] = "changed"
    return info
