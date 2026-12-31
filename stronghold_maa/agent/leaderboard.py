"""Match the current workbench's stock model pairs to published solo results."""
from __future__ import annotations

import json
from pathlib import Path

from . import engine_profiles, rain040, weight_bank
from .model_catalog import digest
from .model_registry import ALPHAARK_V040_ID, UNIVERSAL_ALPHAARK_IDS

_MARKER = b'<script id="installed" type="application/json">null</script>'


def _fingerprint(app: Path, path: Path) -> str:
    # Only read regular files below the installation, including all intermediate folders.
    current = app
    for part in path.relative_to(app).parts:
        current /= part
        if part in ("", ".", "..") or not engine_profiles._plain(current):
            raise ValueError("无效的权重文件")
    if not path.is_file() or not path.resolve().is_relative_to(app.resolve()):
        raise ValueError("无效的权重文件")
    before = path.stat()
    value = digest(path)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError("权重已变动")
    return value


def _weights(app: Path, entry: dict) -> tuple[str, str] | None:
    key = entry["id"]
    root = app / "models"
    if key == "uabq_gf_split":
        econ, place = root / key / "uabq_gf_econ.npz", root / key / "uabq_gf_place.npz"
    elif key in UNIVERSAL_ALPHAARK_IDS:
        if rain040.active(app, key):
            # The 0.4 preset deliberately reuses the HS5 selector ID.
            econ = app / rain040.FOLDER / "data.bin"
            place = root / ALPHAARK_V040_ID / weight_bank.paths(ALPHAARK_V040_ID)[1]
        else:
            econ, place = (root / key / name for name in weight_bank.paths(key))
    elif key.startswith("models/") and key.lower().endswith(".onnx"):
        name = key.removeprefix("models/")
        if not name or any(c in name for c in ":/\\") or entry.get("model_facing") or entry.get("model_items"):
            return None
        h = _fingerprint(app, root / name)
        return h, h
    else:
        return None
    return _fingerprint(app, econ), _fingerprint(app, place)


def _read_script(page: bytes, tag: str):
    start = ('<script id="' + tag + '" type="application/json">').encode()
    return json.loads(page.split(start, 1)[1].split(b"</script>", 1)[0])


def _snapshot(page: bytes, app: Path, models: list[dict]) -> dict:
    catalog = _read_script(page, "roster")
    block = _read_script(page, "raw")["blocks"][0]
    candidates = {}
    for item in catalog:
        key = item["key"]
        run = block["runs"][key]
        candidates[(item["id"], run["he"], run["hp"])] = key
    # A single-network result can only be assigned if it has one unambiguous record.
    onnx = {}
    for row in block["rows"]["M"]:
        if row["key"].startswith("fixed_") and row["he"] == row["hp"]:
            onnx.setdefault(row["he"], []).append(row["key"])
    matches = []
    solo = [m for m in models if m.get("supports_solo", True)]
    for entry in solo:
        try:
            pair = _weights(app, entry)
            if not pair:
                continue
            key = candidates.get((entry["id"], *pair))
            if entry["id"].startswith("models/") and len(onnx.get(pair[0], ())) == 1:
                key = onnx[pair[0]][0]
            if key:
                matches.append(key)
        except (OSError, ValueError, KeyError):
            continue
    # Never send local names, paths or unmatched hashes to the offline document.
    return {"keys": sorted(set(matches)), "count": len(solo), "missing": len(solo) - len(matches)}


def workbench_page(page: bytes, controller) -> bytes:
    if _MARKER not in page:
        return page
    try:
        result = _snapshot(page, controller.root_dir, controller.list_available_models())
    except Exception:
        # A damaged catalog must not present the six offline examples as installed models.
        result = {"keys": [], "count": 0, "missing": 0, "unavailable": True}
    value = json.dumps(result, separators=(",", ":")).replace("<", "\\u003c").encode()
    return page.replace(_MARKER, _MARKER.replace(b">null<", b">" + value + b"<"), 1)
