"""工作台统一 CPU 引擎。模型包只能提供数据，不能指定程序或命令行。"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import stat

from .model_registry import NATIVE_PROFILES, UNIFIED_CARRY_ID, UNIFIED_METAV3_ID

APP = Path(__file__).resolve().parents[1]
ENGINE = APP / "bin" / "stronghold_engine_cpu.exe"
REGISTRY = APP / "alphaark" / "engine_profiles.json"
ENGINE_SHA256 = "023ce993b84510d8e786f9677c0609df4f59a7c084355e7462f39b2f0afe715c"
REGISTRY_SHA256 = "795003968a71ee50f2cdaccf9c86bf8fc99b0b2618163114c416718fbd092968"
DAMAZTIC_SHA256 = "af229e7814ff4aab0a48d4a7f293a69a59e31b89dcc817a98322cb35c5ab6ea8"
PROFILE = "engine_profile.json"
OLD_RUNNER = "alphaark_cpu.exe"


def _plain(path: Path) -> bool:
    return not (path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _signature(path: Path):
    if not _plain(path.parent) or not _plain(path) or not path.is_file():
        raise ValueError(f"引擎组件不是普通文件 {path.name}")
    st = path.stat()
    return st.st_size, st.st_ino, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=8)
def _check_digest(path: Path, expected: str, signature) -> None:
    if path == REGISTRY:
        _registry.__wrapped__(path, expected, signature)
    else:
        with path.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                raise ValueError(f"统一引擎组件校验失败 {path.name}")
    if _signature(path) != signature:
        raise ValueError("统一引擎组件在校验期间发生变化")


def validate_engine(*, force: bool = False) -> Path:
    """枚举列表时可缓存校验。启动前完整重算工作台程序摘要。"""
    check = _check_digest.__wrapped__ if force else _check_digest
    for path, expected in ((REGISTRY, REGISTRY_SHA256), (ENGINE, ENGINE_SHA256)):
        try:
            check(path, expected, _signature(path))
        except OSError as exc:
            raise ValueError(f"缺少统一引擎组件 {path.name}，请补全工作台程序") from exc
    return ENGINE


@lru_cache(maxsize=4)
def _registry(path: Path, expected: str, signature):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("统一引擎配置表摘要不符")
    reg = json.loads(raw)
    if reg.get("schema") != 1 or not set(NATIVE_PROFILES) <= reg["profiles"].keys():
        raise ValueError("统一引擎配置表与工作台不匹配")
    return reg


def switches(key: str) -> dict:
    reg = _registry(REGISTRY, REGISTRY_SHA256, _signature(REGISTRY))
    if key not in reg["profiles"]:
        raise ValueError("未登记的原生模型")
    return dict(reg["compatibility"][reg["profiles"][key]])


def descriptor(key: str) -> bytes:
    return (json.dumps({"schema": 1, "id": key, "switches": switches(key)}, sort_keys=True,
                       ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def bindings(key: str) -> dict[str, str]:
    if key not in NATIVE_PROFILES or key == UNIFIED_CARRY_ID:
        raise ValueError("未登记的原生模型包")
    result = {key + "/" + PROFILE: key}
    if key == UNIFIED_METAV3_ID:
        result[key + "/carry_v61/" + PROFILE] = UNIFIED_CARRY_ID
    return result


def retained_files(key: str, files: dict) -> dict:
    # In the old combined release V6.1 was a second, self-contained profile.
    if key == UNIFIED_METAV3_ID:
        return {n: sha for n, sha in files.items() if not n.startswith(key + "/carry_v61/")}
    return dict(files)


def local_item(key: str, item: dict) -> dict:
    """把可信的历史清单映射为本地纯数据包。"""
    if item["adapter"] != "alphaark":
        return item
    from .model_catalog import RUNNERS, require
    files = retained_files(key, item["files"])
    for name, profile in retained_files(key, bindings(key)).items():
        legacy = name.removesuffix(PROFILE) + OLD_RUNNER
        sha = hashlib.sha256(descriptor(profile)).hexdigest()
        if legacy in files:
            require(key in RUNNERS and name not in files and files.pop(legacy) == RUNNERS[key], "原生引擎未通过信任校验")
            files[name] = sha
        else:
            require(files.get(name) == sha, "原生引擎开关未通过信任校验")
    return dict(item, files=files)


def reference(key: str) -> str:
    """内层清单保留原有字节和历史引擎摘要。"""
    from .model_catalog import RUNNERS
    return DAMAZTIC_SHA256 if key == "alphaark_damaztic" else RUNNERS[NATIVE_PROFILES[key].package_id]


def check_reference(root: Path, key: str, expected: str, *, force: bool) -> bool:
    """新版校验开关与旧引擎引用。原目录仍由调用方完整校验文件，无论何种布局都不执行目录中的程序。"""
    validate_engine(force=force)
    path = root / PROFILE
    old = root / OLD_RUNNER
    if path.is_symlink() or (path.exists() and not _plain(path)):
        raise ValueError("模型开关文件不能使用链接")
    if not path.exists():
        return False
    if old.is_symlink() or old.exists():
        raise ValueError("模型目录混有旧版引擎与新版配置")
    if expected != reference(key):
        raise ValueError("模型清单引用了未知的旧引擎")
    want = descriptor(key)
    if _signature(path)[0] != len(want) or path.read_bytes() != want:
        raise ValueError(f"模型开关与内置配置不符 {key}")
    return True


def runtime_key(root: Path, version: dict) -> str:
    key = root.name
    if key == "carry_v61" and root.parent.name == UNIFIED_METAV3_ID:
        return UNIFIED_CARRY_ID
    if key not in NATIVE_PROFILES:
        raise ValueError("未登记的原生模型目录")
    if key in {"alphaark", "alphaark_stable"} and version["econ"] in {"0.3.0", "0.3.1"}:
        return "original_" + version["econ"].replace(".", "")
    return key
