"""Identify a running workbench by shipped code, independent of its install path."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess


def code_id(root: Path) -> str:
    """Only read application code. Profiles, API keys, weights and logs are excluded."""
    digest = hashlib.sha256()
    for pattern in ("*.py", "agent/*.py", "ui/*.js", "ui/*.css", "ui/index.html",
                    "resource/base/pipeline/stronghold.json", "alphaark/engine_profiles.json"):
        for file in sorted(root.glob(pattern)):
            if file.is_symlink() or not file.is_file():
                continue
            digest.update(file.relative_to(root).as_posix().encode("utf8") + b"\0")
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def stamp_build(root: Path, source: Path) -> None:
    revision = ""
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"], cwd=source,
            timeout=4, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        if not re.fullmatch(r"[a-f0-9]{7,40}", revision):
            revision = ""
        if revision and subprocess.call(
            ["git", "diff", "--quiet", "HEAD", "--", "."], cwd=source, timeout=5,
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
