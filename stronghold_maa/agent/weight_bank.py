"""Independent offline economy and layout weights for the fixed CPU runner.

No program path ever comes from a model or a launch form. Imports are raw
float32 tensors in an installed profile's vocabulary. A GenRS import must
match a verified architecture and vocabulary for the selected runtime.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

from . import engine_profiles as profiles
from . import rain040
from .model_catalog import digest, require, _safe_path
from .model_registry import (
    ALPHAARK_BLOODWOLF_ID, ALPHAARK_COND_V031_ID, COMMUNITY_NATIVE_IDS, COMMUNITY_NATIVE_PREFERRED,
    ALPHAARK_V040_ID, LAYOUT_PROFILES, NATIVE_CARRY_IDS, NATIVE_PROFILES, RAIN_ID, SIRACUSA_V23_ID,
    UNIVERSAL_ALPHAARK_IDS, UNIFIED_METAV3_ID, VICTORIA_V1_ID, WEIGHT_COMPAT_IDS,
)

MAX_WEIGHT = 24 * 1024 * 1024
_TOKEN = re.compile(r"local_[0-9a-f]{64}")
_LABEL = re.compile(r"[\w .（）()+\-·]{1,64}")
ENV = "STRONGHOLD_WEIGHT_SELECTION"
KINDS = ("economy", "placement")
DEFAULT = "auto"
ORIGINAL = "original"
OPS15 = (SIRACUSA_V23_ID, VICTORIA_V1_ID)
SP3 = "garrison_sp3"
V440 = "alpha_stronghold_v440"
_U32 = struct.Struct("<Q")


def paths(key: str) -> tuple[str, str]:
    """Only accept code-owned file names."""
    require(key in WEIGHT_COMPAT_IDS, "需要选择已登记的原生经济模型")
    if key in COMMUNITY_NATIVE_IDS:
        from .alphaark_community import COMMUNITY_RUNNER_SPECS
        desc = COMMUNITY_RUNNER_SPECS[key]["profile_data"]
        return desc["econ_file"], desc["placement_file"]
    flags = profiles.switches(key)
    return "econ-v" + flags["econ"], "placement-v" + flags["placement"] + ".genrs"


def check_base(key: str, root: Path, *, force=True):
    from . import alphaark_runtime as aa
    if key in COMMUNITY_NATIVE_IDS:
        from .alphaark_community import check_community_native
        return check_community_native(key, root=root, force=force)
    if key in NATIVE_CARRY_IDS:
        return aa._check_native_carry_install(root, key, force=force)
    if key == UNIFIED_METAV3_ID:
        return aa._check_unified_metav3_install(root=root, profile="upper", force=force)
    if key == ALPHAARK_BLOODWOLF_ID:
        return aa._check_bloodwolf_install(root=root, force=force)
    if key == ALPHAARK_V040_ID:
        from .alphaark_v040 import check
        return check(root=root, force=force)
    if key == RAIN_ID:
        from .alphaark_rain import check_rain
        return check_rain(root=root, force=force)
    raise ValueError("不支持这个经济模型")


def _plain_file(path: Path):
    require(profiles._plain(path.parent) and profiles._plain(path) and path.is_file(),
            "权重或描述文件不能是链接")
    return path


def _layout_header(raw: bytes) -> tuple[dict, int]:
    require(len(raw) > 16 and raw[:7] == b"SHGENRS" and raw[7] in b"12345", "摆位权重格式无效")
    size = _U32.unpack_from(raw, 8)[0]
    require(0 < size <= 2_000_000 and 16 + size < len(raw), "摆位头长度无效")
    offset = 16 + size
    h = json.loads(raw[16:offset])
    require(isinstance(h, dict) and set(h) == {"cfg", "tab", "tensors"}
            and isinstance(h["cfg"], dict) and isinstance(h["tab"], dict)
            and isinstance(h["tensors"], list), "摆位头结构无效")
    cfg = h["cfg"]
    routes = cfg.get("routes", 1)
    require(type(routes) is int and routes == (2 if raw[:8] == b"SHGENRS5" else 1)
            and type(cfg.get("cond_start", 0)) is int and cfg.get("cond_start", 0) == 0,
            "摆位版本、路线数或条件输入不兼容")
    pos, names = 0, set()
    for row in h["tensors"]:
        require(isinstance(row, list) and len(row) == 3 and isinstance(row[0], str)
                and row[0] not in names and isinstance(row[1], list) and 1 <= len(row[1]) <= 8
                and all(type(s) is int and s > 0 for s in row[1])
                and type(row[2]) is int and row[2] == pos, "摆位张量形状、偏移或名称无效")
        names.add(row[0])
        pos += math.prod(row[1])
    require(pos > 0 and len(raw) == offset + 4 * pos, "摆位张量长度无效")
    return h, offset


# Known dimensions, layer names and embedding vocabularies for each supported
# export. Training provenance and dropout settings are not used by inference.
# The alternate v4 table is the verified Carry V2 log1p export.
_LAYOUT_SCHEMA = {
    1: {"8e67160417e474d234454f53c77f1f0646197730f891a316473e0ae17717699d"},
    2: {"cc958023e1ed0c09462c604dcdc7de32e921ff16fd3ce4bf6df85d645d87bad9"},
    3: {"f5ef94d44504c9d91b7ecad5a9ad6318082cd604b60ecf2365090a6aac975b57"},
    4: {"9c378b605c13cf03888a0d4c3645f52f7b5e6c8965f1e26a957cf7fede0cb274",
        "1e806db932c1701382b55b438c413db0b467228de75a68ac97f0086d08ef1f61"},
    5: {"df7de6a399726fb08fe9d0c228b834588b05d59baa24d112211d10d1002b5a6c"},
}
_SHARED = (ALPHAARK_V040_ID, *LAYOUT_PROFILES, ALPHAARK_BLOODWOLF_ID)


def _layout_schema(h):
    cfg = {k: v for k, v in h["cfg"].items() if k not in ("drop", "beta")}
    if cfg.get("routes") == 1:
        cfg.pop("routes")
    cfg.setdefault("cond_start", 0)
    tab = {k: v for k, v in h["tab"].items() if k != "src"}
    tensors = sorted([k, d] for k, d, _ in h["tensors"])
    body = json.dumps([cfg, tab, tensors], separators=(",", ":"), sort_keys=True,
                      ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(body).hexdigest()


def _choices(key):
    if key in (ALPHAARK_COND_V031_ID, "solo20"):
        return LAYOUT_PROFILES
    if key == ALPHAARK_V040_ID or key in OPS15:
        return (key,)
    if key in _SHARED:
        return _SHARED
    return ()


def _format(key):
    return "GenRS5" if key == ALPHAARK_V040_ID else "GenRS4" if key in LAYOUT_PROFILES else "GenRS1"


def _automatic(app, key):
    if key != ALPHAARK_V040_ID and ALPHAARK_V040_ID in _choices(key):
        try:
            check_base(ALPHAARK_V040_ID, app / "models" / ALPHAARK_V040_ID, force=False)
            return ALPHAARK_V040_ID
        except (ValueError, OSError, TypeError, KeyError, RuntimeError):
            pass
    return resolve_layout(app, LAYOUT_PROFILES) if key in LAYOUT_PROFILES else ORIGINAL


def _validate(raw: bytes, kind: str, path: Path, *, key=None) -> None:
    import numpy as np

    require(0 < len(raw) <= MAX_WEIGHT, "权重大小超出限制")
    offset = 0
    if kind == "placement":
        header, offset = _layout_header(raw)
        base = path.read_bytes()
        trusted, ref = _layout_header(base)
        version = int(raw[7:8])
        if key in _SHARED:
            versions = (5,) if key == ALPHAARK_V040_ID else (4,) if key == ALPHAARK_COND_V031_ID else range(1, 6)
            require(version in versions and _layout_schema(header) in _LAYOUT_SCHEMA[version],
                    "摆位版本、架构或词表与基础模型不兼容")
        else:
            require(raw[:8] == base[:8] and header == trusted and len(raw)-offset == len(base)-ref,
                    "摆位架构、词表或张量长度与基础模型不一致")
    else:
        require(len(raw) == path.stat().st_size, "经济权重长度不符，请选择训练时使用的同架构基础模型")
    require((len(raw)-offset) % 4 == 0, "只接受原始 float32 权重")
    values = np.frombuffer(raw, dtype="<f4", offset=offset)
    require(values.size > 0 and np.isfinite(values).all() and np.any(values)
            and np.max(np.abs(values)) < 1e6, "权重包含无效数值、全零或异常量级")


def _token(value: str) -> bool:
    return isinstance(value, str) and bool(_TOKEN.fullmatch(value))


def _folder(app: Path, kind: str) -> Path:
    require(kind in KINDS, "未知权重类型")
    home = app / "weights"
    folder = home / kind
    for p in (home, folder):
        if p.exists() or p.is_symlink():
            require(profiles._plain(p) and p.is_dir(), "权重库不能使用链接")
    return folder


def _record(app: Path, kind: str, token: str) -> dict:
    require(_token(token), "本地权重编号无效")
    folder = _folder(app, kind) / token
    meta = _plain_file(folder / "weight.json")
    require(meta.stat().st_size <= 2048, "权重描述过长")
    doc = json.loads(meta.read_bytes())
    require(isinstance(doc, dict) and doc.get("schema") == 1 and doc.get("kind") == kind
            and doc.get("base") in WEIGHT_COMPAT_IDS and isinstance(doc.get("name"), str)
            and _LABEL.fullmatch(doc["name"]) and _token(doc.get("id")) and doc["id"] == token,
            "权重描述损坏")
    _plain_file(folder / "data.bin")
    result = {k: doc[k] for k in ("base", "name", "kind", "id")}
    if kind == "placement":
        with (folder / "data.bin").open("rb") as handle:
            magic = handle.read(8)
        require(len(magic) == 8 and magic[:7] == b"SHGENRS" and magic[7] in b"12345",
                "已保存的摆位文件格式损坏")
        result["format"] = "GenRS" + chr(magic[7])
    return result


def _local(app: Path, key: str, kind: str, token: str) -> Path:
    doc = _record(app, kind, token)
    require(doc["base"] == key, "自定义权重与基础模型不匹配")
    path = _folder(app, kind) / token / "data.bin"
    require(path.stat().st_size <= MAX_WEIGHT and digest(path) == token[6:], "自定义权重摘要不符")
    base_file = app / "models" / key / paths(key)[KINDS.index(kind)]
    _validate(path.read_bytes(), kind, _plain_file(base_file), key=key)
    return path


def sp3_file(app: Path) -> Path:
    from .garrison_sp3 import MODEL_SHA
    p = _plain_file(_folder(app, "economy") / SP3 / "garrison-sp3.onnx")
    profiles._check_digest(p, MODEL_SHA, profiles._signature(p))
    return p


def list_weights(app: Path, keys) -> dict:
    installed = set(keys) & WEIGHT_COMPAT_IDS
    result = {"bases": {}, "economy": [], "placement": [], "engine": "bin/stronghold_engine_cpu.exe"}
    if (app / "weights/economy/alpha_stronghold_v440/v440.onnx").is_file():
        from . import alpha_stronghold
        try:
            alpha_stronghold.check_files(app)
            result["economy"].append(dict(id=V440, base="*", name=alpha_stronghold.LABEL + " · 经济重排",
                                          path=alpha_stronghold.BIN, pack="bmryggdrasil_alphastronghold_v1"))
        except (OSError, ValueError):
            pass
    if (app / "weights/economy/garrison_sp3/garrison-sp3.onnx").is_file():
        try:
            sp3_file(app)
            result["economy"].append(dict(id=SP3, base="*", name="Garrison SP3 · 经济重排",
                                          path="weights/economy/garrison_sp3/garrison-sp3.onnx",
                                          pack="carlosdjy_garrison_rl_sp3"))
        except (OSError, ValueError):
            pass
    rain = RAIN_ID in installed and rain040.installed(app)
    seen = set()
    for key in (*_SHARED, *OPS15):
        if key not in installed or (rain and key == RAIN_ID):
            continue
        economy, placement = paths(key)
        folder = app / "models" / key
        if not all((folder / p).is_file() for p in (economy, placement)):
            continue
        spec = profiles.switches(key)
        prefs = dict(economy=f"models/{key}/{economy}", placement=f"models/{key}/{placement}",
                     label=NATIVE_PROFILES[key].display_name, arch=spec["arch"],
                     format=_format(key), compatible=[k for k in _choices(key) if k in installed])
        if key == SIRACUSA_V23_ID:
            from .siracusa_placement import LEADERS
            prefs["leader_pair"] = all((folder / name).is_file() for name in LEADERS)
        result["bases"][key] = prefs
        if key in _SHARED:
            try:
                stat = (folder / placement).stat()
                sig = _placement_digest(folder / placement, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            except OSError:
                continue
            if sig not in seen:
                seen.add(sig)
                result["placement"].append(dict(id=key, base=key, name=prefs["label"], format=_format(key)))
    if rain:
        _, placement = paths(ALPHAARK_V040_ID)
        result["bases"][RAIN_ID] = dict(
            economy=(rain040.FOLDER / "data.bin").as_posix(),
            placement=f"models/{ALPHAARK_V040_ID}/{placement}",
            label=rain040.TITLE, arch=profiles.switches(ALPHAARK_V040_ID)["arch"],
            format=_format(ALPHAARK_V040_ID), compatible=[ALPHAARK_V040_ID],
            weight_base=ALPHAARK_V040_ID, economy_label="幻雨之秋 · hs040_r3_it3",
        )
    for kind in KINDS:
        try:
            folder = _folder(app, kind)
            for path in sorted(folder.glob("local_*"))[:128]:
                try:
                    doc = _record(app, kind, path.name)
                    if rain and (doc["id"] == rain040.TOKEN or doc["base"] == RAIN_ID):
                        continue
                    if doc["base"] in installed or (rain and doc["base"] == ALPHAARK_V040_ID):
                        result[kind].append(doc)
                except (OSError, ValueError, TypeError, RecursionError):
                    continue
        except (ValueError, OSError):
            continue
    return result


@lru_cache(maxsize=32)
def _placement_digest(path, *stamp):
    return digest(path)


def resolve_layout(app: Path, keys, choice: str = DEFAULT) -> str:
    """Pick a verified GenRS4 base in priority order, even for Solo20."""
    for key in LAYOUT_PROFILES:
        if key not in keys or choice not in (DEFAULT, ORIGINAL, key):
            continue
        try:
            check_base(key, app / "models" / key, force=False)
        except (ValueError, OSError, TypeError, KeyError, RuntimeError):
            continue
        return key
    raise ValueError("没有找到可用的摆位权重，请安装或校验 MetaV3 D2 等兼容模型")


def selection(app: Path, key: str, economy=ORIGINAL, placement=DEFAULT) -> dict:
    require(isinstance(economy, str) and isinstance(placement, str), "权重编号无效")
    require(key in (*WEIGHT_COMPAT_IDS, "solo20"), "此模型不接受独立权重")
    rain = rain040.active(app, key)
    if rain:
        # Store the selection under Rain so auto-switching to the official model
        # can never carry this economic network into the official preset.
        rain040.check(app)
        key = ALPHAARK_V040_ID
        if placement == RAIN_ID:
            placement = ORIGINAL
    solo = key == "solo20"
    if solo:
        require(economy == ORIGINAL, "Solo20 的经济权重由盟约决定")
        if _token(placement):
            saved = _record(app, "placement", placement)
            key = saved["base"]
            require(key in LAYOUT_PROFILES and saved["format"] == "GenRS4", "该摆位权重与 Solo20 不兼容")
        else:
            key = resolve_layout(app, LAYOUT_PROFILES, placement)
            placement = ORIGINAL
    if economy == V440:
        from .alpha_stronghold import check_files
        check_files(app)
    elif economy == SP3:
        sp3_file(app)
    elif economy != ORIGINAL:
        _local(app, key, "economy", economy)
    if placement == DEFAULT:
        placement = _automatic(app, key)
    if _token(placement):
        _local(app, key, "placement", placement)
    elif placement != ORIGINAL:
        require(placement in _choices(key), "所选摆位与经济模型不兼容")
        check_base(placement, app / "models" / placement, force=False)
        if key == placement:
            placement = ORIGINAL
    return {"base": RAIN_ID if rain else key, "economy": economy, "placement": placement}


def requested(key: str) -> dict | None:
    raw = os.environ.get(ENV)
    if raw:
        val = json.loads(raw)
        if isinstance(val, dict) and val.get("base") == key:
            return val
    return None


@contextmanager
def mount(root: Path, spec: dict | None, *, candidate: tuple[str, Path] | None = None):
    """Give a single process a temporary data-only view. Do not modify installed files."""
    key = root.name
    if not spec and not candidate:
        yield root
        return
    app = root.parents[1]
    swaps = {}
    if candidate:
        swaps[paths(key)[KINDS.index(candidate[0])]] = candidate[1]
    else:
        resolved = selection(app, key, spec["economy"], spec["placement"])
        for kind, rel in zip(KINDS, paths(key)):
            choice = resolved[kind]
            if _token(choice):
                swaps[rel] = _local(app, key, kind, choice)
            elif kind == "placement" and choice != ORIGINAL:
                other = app / "models" / choice
                check_base(choice, other)
                swaps[rel] = _plain_file(other / paths(choice)[1])
    if not swaps:
        yield root
        return
    # The engine runs with this temporary view as its cwd. At interpreter shutdown the
    # TemporaryDirectory finalizer can run before runtime.close(); on Windows the still-running
    # engine then makes rmtree fail with WinError 32. Runtime.close() retries cleanup after
    # stopping the child, so cleanup errors here must not print a bogus exit traceback.
    with tempfile.TemporaryDirectory(prefix="stronghold-weight-", ignore_cleanup_errors=True) as tmp:
        view = Path(tmp)
        # Restrict the view to the data actually consumed by the built-in adapters.
        manifest = json.loads((root / "manifest.json").read_bytes())["sha256"]
        sources = {n: root / n for n in manifest if _safe_path(n) and not n.startswith("carry_v61/")
                   and (n in paths(key) or n.endswith((".json", ".bin", ".genrs")))}
        require(swaps.keys() <= sources.keys(), "模板缺少权重文件")
        if key == SIRACUSA_V23_ID and paths(key)[1] in swaps:
            # A deliberate placement override applies to the entire match.
            from .siracusa_placement import LEADERS
            for rel in LEADERS:
                sources.pop(rel, None)
        sources.update(swaps)
        if (root / profiles.PROFILE).is_file():
            sources[profiles.PROFILE] = root / profiles.PROFILE
        for name, source in sources.items():
            dest = view / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            _plain_file(source)
            try:
                os.link(source, dest)
            except OSError:
                shutil.copyfile(source, dest)
        yield view


def _probe(key, root: Path, kind: str, data: Path):
    """Run status and both operations on a fixed offline scene before publishing."""
    from .alphaark_runtime import AlphaArkRuntime
    from .alphaark_community import COMMUNITY_EXPECTED_STATUS

    flags = profiles.switches(key)
    expected = COMMUNITY_EXPECTED_STATUS.get(key) or {"econ": flags["econ"], "placement": flags["placement"]}
    runner = AlphaArkRuntime(root=root, checker=lambda force: check_base(key, root, force=force),
                              expected_version=expected, weight_probe=(kind, data))
    try:
        runner.request("status")
        band = COMMUNITY_NATIVE_PREFERRED.get(key, ("band_bonus",))[0]
        scene = dict(round=6, level=3, money=10, hp=25, cap=6, upgrade=4, free=0, frozen=False,
                     map="m02", boss="boss_1", band=band, bans=[], layers={}, bench=[], bag=[],
                     board=[dict(uid=101, name="角峰", cell=[2, 1], dir="right", items=[])],
                     shop=[dict(idx=0, kind="chess", name="灰喉")], strategy_skill_ready=False,
                     seed=42, include_current=True, match_identical=True)
        require(runner.request("rank", scene).get("ranked"), "经济决策自检失败")
        require(runner.request("layout", scene).get("plan"), "摆位自检失败")
    finally:
        runner.close()


def import_weight(app: Path, key: str, kind: str, name: str, raw: bytes) -> dict:
    require(kind in KINDS and isinstance(name, str) and _LABEL.fullmatch(name.strip()),
            "请输入 1 到 64 字的名称，可用中文、英文、数字、空格、点、括号和短横线")
    require(key in UNIVERSAL_ALPHAARK_IDS, "请先选择已安装的基础经济模型")
    if rain040.active(app, key) or (key == RAIN_ID and kind == "economy"
                                     and hashlib.sha256(raw).hexdigest() == rain040.SHA256):
        key = ALPHAARK_V040_ID
    base = app / "models" / key
    check_base(key, base)
    rel = paths(key)[KINDS.index(kind)]
    _validate(raw, kind, _plain_file(base / rel), key=key)
    token = "local_" + hashlib.sha256(raw).hexdigest()
    home = _folder(app, kind)
    home.mkdir(parents=True, exist_ok=True)
    dst = home / token
    if dst.exists():
        _local(app, key, kind, token)
        return _record(app, kind, token)
    require(sum(1 for _ in home.glob("local_*")) < 128, "本地权重较多，请先移走不用的自定义权重")
    stage = Path(tempfile.mkdtemp(prefix=".checking-", dir=home))
    try:
        payload = stage / "data.bin"
        payload.write_bytes(raw)
        _probe(key, base, kind, payload)
        require(digest(payload) == token[6:], "自检期间权重发生变化")
        result = dict(schema=1, id=token, kind=kind, name=name.strip(), base=key)
        (stage / "weight.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
        stage.rename(dst)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)
