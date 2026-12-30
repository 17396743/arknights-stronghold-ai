"""Local, explicit opt-in for public GitHub updates. Pin the choice per worker."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path

from .runtime import debug_dir, write_control


_ENV = "STRONGHOLD_GH_PROXY"
_route: ContextVar[bool | None] = ContextVar("github_mirror", default=None)


def _path(root: Path) -> Path:
    return debug_dir(root) / "update_network.json"


def controlled_by_environment() -> bool:
    return os.environ.get(_ENV) in ("0", "1")


def preference(root: Path) -> bool:
    if controlled_by_environment():
        return os.environ.get(_ENV) == "1"
    try:
        with _path(root).open("rb") as stream:
            raw = stream.read(1025)
        if len(raw) <= 1024:
            data = json.loads(raw)
            return isinstance(data, dict) and data.get("github_mirror") is True
    except (OSError, ValueError, RecursionError):
        pass
    return False


def save_preference(root: Path, enabled: bool) -> None:
    if type(enabled) is not bool or controlled_by_environment():
        raise ValueError("镜像选项无效或由环境变量控制")
    write_control(_path(root), {"github_mirror": enabled})


def mirror_enabled() -> bool:
    value = _route.get()
    return os.environ.get(_ENV) == "1" if value is None else value


@contextmanager
def update_route(root: Path):
    # Nested model installs and runner checks must use the same route as their parent.
    if _route.get() is not None:
        yield
        return
    token = _route.set(preference(root))
    try:
        yield
    finally:
        _route.reset(token)
