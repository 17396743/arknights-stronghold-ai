"""On-demand catalog sync, shared components, offline imports and rollback."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import tempfile

from . import model_adapters, model_catalog as catalog
from .model_catalog import check_model, digest, parse_catalog, require
from .model_registry import package_profiles
from .model_store import ModelStore, _matches, _plain, _validated


def _parts(doc, item, cached):
    needed = set(item["files"].values()) - cached
    return {name: part for name, part in doc["parts"].items()
            if any(sha in needed for sha, size in part["entries"].values())}


def _silent(message):
    pass


class ModelLibrary(ModelStore):
    def _sync(self, db, source=None):
        with tempfile.TemporaryDirectory(dir=self.home) as tmp:
            if source is None:
                path = Path(tmp) / "catalog.json"
                catalog.download(catalog.CATALOG_URL, path, catalog.MAX_CATALOG, lambda n: None)
            else:
                path = source / "catalog.json"
            require(path.is_file() and path.stat().st_size <= catalog.MAX_CATALOG,
                    "缺少有效的 catalog.json")
            raw = path.read_bytes()
        doc = parse_catalog(raw)
        old = self.catalog(db)
        if source is not None:
            require(hashlib.sha256(raw).hexdigest() == catalog.BOOTSTRAP_SHA256 or doc == old,
                    "离线目录未经本机确认，请先在线检查更新或使用内置版本")
        if old:
            require(doc["sequence"] > old["sequence"] or doc == old, "目录版本回退或序号冲突")
            for key, previous in old["models"].items():
                item = doc["models"].get(key)
                if item and previous["version"] == item["version"]:
                    require(previous["files"] == item["files"], "同一版本的内容发生变化，已保留原目录")
        with db:
            db.execute("INSERT OR REPLACE INTO catalog VALUES(1,?)", (raw,))
        return doc

    def sync(self, source=None):
        with self.writing() as db:
            doc = self._sync(db, source)
            return f"目录已更新，共 {len(doc['models'])} 个模型包"

    def list(self):
        if not self.db.exists():
            return {"sequence": 0, "models": []}
        with self.connect() as db:
            doc = self.catalog(db) or {"sequence": 0, "models": {}, "parts": {}}
            active = self.active(db)
            result = []
            # This is a size estimate only. Before activation every blob is hashed.
            cached = {p.name for p in self.objects.iterdir() if _plain(p) and p.is_file()}
            for key, item in (doc["models"] | {k: v for k, v in active.items()
                                               if k not in doc["models"]}).items():
                if self.protected(key):
                    continue
                versions = self.versions(db, key)
                installed = active.get(key, {}).get("version")
                present = self.exists(key, item)
                parts = _parts(doc, item, cached)
                result.append({
                    "id": key, "name": item["name"], "description": item["description"],
                    "adapter": item["adapter"], "version": item["version"],
                    "installed": installed if present else None,
                    "present": present, "versions": list(versions),
                    "download_bytes": sum(p["size"] for p in parts.values()),
                    "published": key in doc["models"],
                    "profiles": package_profiles(key, item["adapter"]),
                    "interface": active.get(key, {}).get("interface") if present else None,
                })
            return {"sequence": doc["sequence"], "models": result}

    def install(self, key: str, source: Path | None = None, report=_silent):
        require(re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", key), "模型 ID 无效")
        with self.writing() as db:
            doc = self._sync(db, source) if source else self.catalog(db) or self._sync(db)
            require(key in doc["models"], "目录中没有此模型")
            item = doc["models"][key]
            active = self.check_target(db, key, item)
            if self.exists(key, item) and (not active or active["version"] == item["version"]):
                self.adopt(db, key, item)
                return "已核验并登记现有模型"
            cached = {sha for sha in set(item["files"].values()) if self.cached(sha)}
            parts = _parts(doc, item, cached)
            total = sum(part["size"] for part in parts.values())
            done = 0
            for i, (asset, part) in enumerate(parts.items(), 1):
                with tempfile.TemporaryDirectory(dir=self.home) as tmp:
                    folder = Path(tmp)
                    label = f"组件 {i}/{len(parts)}"
                    report(label)
                    if source:
                        path = source / asset
                        require(path.is_file(), f"离线目录缺少 {asset}")
                    else:
                        path = folder / asset
                        catalog.download(catalog.asset_url(asset, part), path, part["size"],
                                         lambda n: report(f"{label} · {(done+n)*100//total}%"))
                    catalog.unpack(path, part, self.objects, folder)
                    done += part["size"]
            report("正在校验模型和推理接口")
            self.activate(db, key, item)
            return f"{item['name']} {item['version']} 已安装"

    def use(self, key: str, version: str):
        with self.writing() as db:
            item = self.versions(db, key).get(version)
            require(item, "此版本未在本机安装")
            self.activate(db, key, item)
            return f"已切换至 {item['name']} {version}"

    def verify(self, key: str):
        with self.writing() as db:
            item = self.active(db).get(key)
            require(item and _matches(self.models, key, item), "模型未登记、文件缺失或已更改")
            checked = _validated(self.models, key, item)
            with db:
                self._remember(db, key, checked)
            return f"{item['name']} 文件与推理接口校验通过"

    def import_onnx(self, path: Path, slug: str, version: str, name: str):
        """Local trusted files only. No code, pickle or arbitrary import through HTTP."""
        require(path.suffix == ".onnx" and re.fullmatch("[a-z0-9][a-z0-9_-]{0,45}", slug),
                "需要 .onnx 文件和小写英文、数字、下划线或连字符组成的 ID")
        key = "local_" + slug
        item = dict(name=name or slug, description="本地导入 · 通用 ONNX",
                    version=version, adapter="onnx", files={})
        with self.writing() as db, tempfile.TemporaryDirectory(dir=self.home) as tmp:
            for suffix in (".onnx", ".facing.npz", ".item.npz"):
                src = path.with_suffix(suffix)
                if suffix != ".onnx" and not src.exists():
                    continue
                require(_plain(src) and src.is_file() and 0 < src.stat().st_size <= catalog.MAX_PART,
                        "导入文件无效或过大")
                copy = Path(tmp) / (key + suffix)
                shutil.copyfile(src, copy)
                item["files"][copy.name] = digest(copy)
            check_model(key, item)
            self.check_target(db, key, item)
            model_adapters.validate(Path(tmp), key, item)
            for file, sha in item["files"].items():
                (Path(tmp) / file).replace(self.objects / sha)
            self.activate(db, key, item)
            return f"已导入 {key} {version}"
