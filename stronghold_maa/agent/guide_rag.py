"""纯标准库本地攻略 BM25 检索与游戏图鉴查询引擎（零第三方依赖）。

核心能力：
  - 混合分词：中文单字 + 二元组（CJK bigram）+ 英文词元 + 干员/盟约/指挥官专名加权；
  - 检索算法：BM25（k1=1.4, b=0.72）叠加盟约、指挥官、干员、回合阶段结构化过滤；
  - 合规默认语料：自动从我方本地游戏数据表（bonds/bands/chess/items/enemies/garrisons.json）
    构建内置图鉴与运营条目，零外部版权抓取包即可开箱使用；
  - 可扩展导入：支持导入用户本地 JSON 攻略包或 Markdown 运营摘记，自动去作者名并热重建索引。
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path
import re
from typing import Any


_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD = re.compile(r"[A-Za-z0-9_]+")
_BM25_K1 = 1.4
_BM25_B = 0.72


def tokenize_text(text: str, extra_names: tuple[str, ...] | list[str] = ()) -> list[str]:
    """中文单字/二元组 + 英文词元 + 专有名词整词分词。"""
    low = str(text or "").lower()
    out: list[str] = []
    for run in _CJK_RUN.findall(low):
        out.extend(list(run))
        out.extend(run[i : i + 2] for i in range(len(run) - 1))
    out.extend(_ASCII_WORD.findall(low))
    for nm in extra_names:
        clean = str(nm or "").strip().lower()
        if clean:
            out.append(clean)
    return out


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class GameCatalogLookup:
    """只读本地静态游戏图鉴（干员、盟约、敌人、装备、指挥官）。"""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        from .model_catalog import shared_data
        data_dir = shared_data(self.root_dir / "models", "chess.json")
        fallback_dir = self.root_dir.parent / "stronghold_rl_ai" / "data"
        self.data_dir = data_dir = data_dir if data_dir.is_dir() else fallback_dir
        self.chess = _read_json_dict(data_dir / "chess.json")
        self.bonds = _read_json_dict(data_dir / "bonds.json")
        self.bands = _read_json_dict(data_dir / "bands.json")
        self.items = _read_json_dict(data_dir / "items.json")
        self.enemies = _read_json_dict(data_dir / "enemies.json")
        self.garrisons = _read_json_dict(data_dir / "garrisons.json")

        # 按需版可单独安装视觉包，不应因此要求下载 AlphaArk。
        proto = self.root_dir / "data" / "stronghold_proto"
        if not self.bonds:
            from .model_router import CORE_BOND_IDS

            self.bonds = {
                key: {**row, "thresholds": row.get("tiers", []), "isCore": key in CORE_BOND_IDS}
                for key, row in _read_json_dict(proto / "covenants.zh_CN.json").items()
                if isinstance(row, dict)
            }
        if not self.enemies:
            self.enemies = {
                key: {"name": name}
                for key, name in _read_json_dict(proto / "enemy-names.zh_CN.json").items()
            }
        if not self.chess or not self.items:
            entries = _read_json_dict(proto / "chess-id-map.zh_CN.json").get("chess", {})
            items = _read_json_dict(proto / "item-effects.json")
            use_chars, use_items = not self.chess, not self.items
            for key, row in entries.items():
                if not isinstance(row, dict) or not row.get("name"):
                    continue
                if use_chars and row.get("kind") == "char":
                    self.chess[key] = {
                        **row, "bonds": row.get("bondIds") or [], "tier": row.get("chessLevel"),
                        "isGolden": key.endswith("_b"),
                    }
                if use_items and row.get("kind") == "item":
                    effect = items.get(str(row.get("identifier"))) or {}
                    self.items[key] = {
                        **row, "desc": row.get("desc") or effect.get("desc"), "iconId": row.get("charId"),
                        "isGolden": key.endswith("_b"),
                    }
        if not self.chess:
            for row in _read_json_dict(fallback_dir / "operators.json").get("operators", []):
                self.chess[row["name"]] = {
                    **row, "bonds": [*row.get("coreCovenants", []), *row.get("additionalCovenants", [])],
                }
        if not self.items:
            for row in _read_json_dict(fallback_dir / "equipment.json").get("equipment", []):
                self.items[row["name"]] = {**row, "desc": (row.get("normal") or {}).get("effectDescription")}

    def _find_records(self, table: dict[str, Any], query: str, limit: int = 5) -> list[tuple[str, dict[str, Any]]]:
        q = str(query or "").strip()
        if not q:
            return []
        q_low = q.lower()
        exact: list[tuple[str, dict[str, Any]]] = []
        partial: list[tuple[str, dict[str, Any]]] = []
        for rec_id, rec in table.items():
            if not isinstance(rec, dict):
                continue
            name = str(rec.get("name") or "").strip()
            if rec_id.lower() == q_low or name.lower() == q_low:
                exact.append((rec_id, rec))
            elif q_low in rec_id.lower() or (name and q_low in name.lower()):
                partial.append((rec_id, rec))
        return (exact + partial)[:limit]

    def inspect_operator(self, query: str) -> dict[str, Any]:
        matches = self._find_records(self.chess, query, limit=4)
        if not matches:
            return {"found": False, "query": query, "message": f"未找到匹配干员：{query}"}
        rows = []
        for cid, rec in matches:
            bond_names = [
                str((self.bonds.get(b) or {}).get("name") or b)
                for b in (rec.get("bonds") or ())
            ]
            garr_descs = [
                str((self.garrisons.get(g) or {}).get("desc") or "").strip()
                for g in (rec.get("garrisonIds") or ())
                if (self.garrisons.get(g) or {}).get("desc")
            ]
            rows.append({
                "id": cid,
                "name": rec.get("name") or cid,
                "tier": rec.get("tier") or rec.get("level"),
                "isGolden": bool(rec.get("isGolden")),
                "profession": rec.get("profession") or "",
                "bonds": bond_names,
                "stats": rec.get("stats") or {},
                "canHitFly": rec.get("canHitFly"),
                "garrisons": garr_descs,
            })
        return {"found": True, "query": query, "results": rows}

    def inspect_bond(self, query: str) -> dict[str, Any]:
        matches = self._find_records(self.bonds, query, limit=4)
        if not matches:
            return {"found": False, "query": query, "message": f"未找到匹配盟约：{query}"}
        rows = []
        for bid, rec in matches:
            rows.append({
                "id": bid,
                "name": rec.get("name") or bid,
                "isCore": bool(rec.get("isCore")),
                "thresholds": rec.get("thresholds") or ([rec["activeCount"]] if rec.get("activeCount") else []),
                "countMode": rec.get("countMode") or "BOARD",
                "desc": str(rec.get("desc") or "").strip(),
            })
        return {"found": True, "query": query, "results": rows}

    def inspect_enemy(self, query: str) -> dict[str, Any]:
        matches = self._find_records(self.enemies, query, limit=4)
        if not matches:
            return {"found": False, "query": query, "message": f"未找到匹配敌人：{query}"}
        rows = []
        for eid, rec in matches:
            rows.append({
                "id": eid,
                "name": rec.get("name") or eid,
                "maxHp": rec.get("maxHp"),
                "atk": rec.get("atk"),
                "def": rec.get("def"),
                "magicRes": rec.get("magicResistance") or rec.get("res"),
                "moveSpeed": rec.get("moveSpeed"),
                "isFlying": bool(rec.get("isFlying") or rec.get("motion") == "FLY"),
                "desc": str(rec.get("description") or rec.get("desc") or "").strip(),
            })
        return {"found": True, "query": query, "results": rows}

    def inspect_item(self, query: str) -> dict[str, Any]:
        matches = self._find_records(self.items, query, limit=4)
        if not matches:
            return {"found": False, "query": query, "message": f"未找到匹配装备：{query}"}
        rows = []
        for iid, rec in matches:
            rows.append({
                "id": iid,
                "name": rec.get("name") or iid,
                "tier": rec.get("tier") or rec.get("level"),
                "isGolden": bool(rec.get("isGolden")),
                "desc": str(rec.get("desc") or "").strip(),
            })
        return {"found": True, "query": query, "results": rows}


def _build_builtin_docs(catalog: GameCatalogLookup) -> list[dict[str, Any]]:
    """根据本机官方数据表生成内置运营基础条目，零外部依赖即可提供检索。"""
    docs: list[dict[str, Any]] = []
    # 按核心盟约汇总代表干员与机制说明
    bond_ops: dict[str, list[str]] = collections.defaultdict(list)
    for rec in catalog.chess.values():
        if not isinstance(rec, dict) or rec.get("isGolden"):
            continue
        nm = str(rec.get("name") or "").strip()
        if not nm:
            continue
        for bid in rec.get("bonds") or ():
            if nm not in bond_ops[bid]:
                bond_ops[bid].append(nm)

    for bid, rec in catalog.bonds.items():
        if not isinstance(rec, dict):
            continue
        bname = str(rec.get("name") or bid).strip()
        desc = str(rec.get("desc") or "").strip()
        ops = bond_ops.get(bid, [])[:16]
        text = f"盟约 {bname}：{desc} 常见干员：{'、'.join(ops)}"
        docs.append({
            "kind": "builtin_bond",
            "id": f"bond:{bid}",
            "title": f"盟约机制 · {bname}",
            "url": None,
            "likes": 0,
            "commander": [],
            "stages": [{
                "r": [1, 15],
                "idea": desc,
                "season": [bname] if rec.get("isCore") else [],
                "regular": [] if rec.get("isCore") else [bname],
                "ops": [{"name": op} for op in ops],
                "equip": [],
            }],
            "text": text,
            "names": sorted({bname, *ops}),
        })

    for band_id, rec in catalog.bands.items():
        if not isinstance(rec, dict):
            continue
        cname = str(rec.get("name") or band_id).strip()
        descs = [str(s.get("desc") or "").strip() for s in (rec.get("skills") or ()) if isinstance(s, dict) and s.get("desc")]
        body = " ".join(descs).strip()
        if not body:
            continue
        docs.append({
            "kind": "builtin_commander",
            "id": f"band:{band_id}",
            "title": f"指挥官策略 · {cname}",
            "url": None,
            "likes": 0,
            "commander": [{"id": band_id, "name": cname, "initiator": cname}],
            "stages": [],
            "text": f"指挥官 {cname} 技能机制：{body}",
            "names": [cname, band_id],
        })
    return docs


def _parse_external_guides(raw_bytes: bytes, suffix: str) -> list[dict[str, Any]]:
    """解析用户导入的 JSON 攻略包或 Markdown 摘记（自动去除作者字段）。"""
    text = raw_bytes.decode("utf-8-sig")
    docs: list[dict[str, Any]] = []
    if suffix.lower() in (".md", ".txt"):
        head = "通用运营"
        idx = 0
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("## "):
                head = s[3:].strip() or head
            elif s.startswith("- ") and len(s) > 4:
                body = s[2:].strip()
                m = re.match(r"\*\*(.+?)\*\*", body)
                title = m.group(1) if m else body[:24]
                clean_body = re.sub(r"\[[^\]]*\]\([^)]*\)", "", body)
                docs.append({
                    "kind": "note",
                    "id": f"note-{idx}",
                    "title": title,
                    "section": head,
                    "url": None,
                    "likes": 0,
                    "commander": [],
                    "stages": [],
                    "text": f"{head} {clean_body}",
                    "names": [head, title],
                })
                idx += 1
        if not docs and text.strip():
            sections = re.split(r"(?m)^#{1,3}\s+", text.strip())
            for sec_i, chunk in enumerate(sections):
                chunk = chunk.strip()
                if not chunk:
                    continue
                lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
                title = lines[0][:40] if lines else f"笔记 #{sec_i + 1}"
                body = " ".join(lines[1:]) if len(lines) > 1 else title
                docs.append({
                    "kind": "note",
                    "id": f"md-note-{sec_i}",
                    "title": title,
                    "section": title,
                    "url": None,
                    "likes": 0,
                    "commander": [],
                    "stages": [],
                    "text": f"{title} {body}",
                    "names": [title],
                })
        return docs

    payload = json.loads(text)
    if isinstance(payload, dict) and isinstance(payload.get("docs"), list):
        # 已编译索引格式，直接安全脱敏导入
        for i, d in enumerate(payload["docs"]):
            if not isinstance(d, dict):
                continue
            docs.append({
                "kind": str(d.get("kind") or "guide"),
                "id": str(d.get("id") or f"doc-{i}"),
                "title": str(d.get("title") or f"攻略 #{i + 1}"),
                "url": d.get("url"),
                "likes": int(d.get("likes") or 0),
                "commander": list(d.get("commander") or ()),
                "stages": list(d.get("stages") or ()),
                "text": str(d.get("text") or ""),
                "names": [str(x) for x in (d.get("names") or ()) if str(x).strip()],
            })
        if not docs and text.strip():
            sections = re.split(r"(?m)^#{1,3}\s+", text.strip())
            for sec_i, chunk in enumerate(sections):
                chunk = chunk.strip()
                if not chunk:
                    continue
                lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
                title = lines[0][:40] if lines else f"笔记 #{sec_i + 1}"
                body = " ".join(lines[1:]) if len(lines) > 1 else title
                docs.append({
                    "kind": "note",
                    "id": f"md-note-{sec_i}",
                    "title": title,
                    "section": title,
                    "url": None,
                    "likes": 0,
                    "commander": [],
                    "stages": [],
                    "text": f"{title} {body}",
                    "names": [title],
                })
        return docs

    items = payload.get("guides") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError("JSON 攻略文件须包含 guides 数组或 docs 数组")
    for i, g in enumerate(items):
        if not isinstance(g, dict):
            continue
        stages_out = []
        names: set[str] = set()
        for s in g.get("stages") or ():
            if not isinstance(s, dict):
                continue
            season = [str(b.get("name") if isinstance(b, dict) else b) for b in (s.get("seasonBonds") or s.get("season") or ()) if b]
            regular = [str(b.get("name") if isinstance(b, dict) else b) for b in (s.get("regularBonds") or s.get("regular") or ()) if b]
            ops_raw = s.get("operators") or s.get("ops") or ()
            ops = [
                {"name": str(o.get("name") if isinstance(o, dict) else o)}
                for o in ops_raw if o
            ]
            equip = [str(e.get("name") if isinstance(e, dict) else e) for e in (s.get("equipment") or s.get("equip") or ()) if e][:12]
            idea = str(s.get("operationIdea") or s.get("idea") or "").strip()
            r_span = s.get("r") if isinstance(s.get("r"), list) else [s.get("startRound"), s.get("endRound")]
            stages_out.append({
                "r": r_span, "idea": idea, "season": season, "regular": regular, "ops": ops, "equip": equip,
            })
            names.update(season + regular + [o["name"] for o in ops if o["name"]])
        raw_cmds = g.get("strategies") or g.get("commander") or ()
        if isinstance(raw_cmds, str) and raw_cmds.strip():
            raw_cmds = [{"name": raw_cmds.strip()}]
        cmds = [
            {
                "id": str(c.get("id") or ""),
                "name": str(c.get("name") or ""),
                "initiator": str(c.get("initiator") or ""),
            }
            for c in raw_cmds
            if isinstance(c, dict)
        ]
        if not stages_out and (g.get("bonds") or g.get("core_ops") or g.get("body")):
            b_list = [str(x).strip() for x in (g.get("bonds") or ()) if str(x).strip()]
            op_list = [str(x).strip() for x in (g.get("core_ops") or ()) if str(x).strip()]
            stages_out.append({
                "r": [1, 15],
                "idea": str(g.get("body") or g.get("text") or "").strip(),
                "season": b_list[:2],
                "regular": b_list[2:],
                "ops": [{"name": o} for o in op_list],
                "equip": [],
            })
            names.update(b_list + op_list)
        names.update(c["name"] for c in cmds if c["name"])
        title = str(g.get("title") or f"攻略 #{i + 1}")
        extra_body = str(g.get("body") or g.get("text") or "").strip()
        body = " ".join(x for x in ([title] + [c["name"] for c in cmds] + [s["idea"] for s in stages_out] + ([extra_body] if extra_body else [])) if x)
        st_obj = g.get("stats") or {}
        docs.append({
            "kind": "guide",
            "id": str(g.get("guideId") or g.get("id") or f"guide-{i}"),
            "title": title,
            "url": g.get("url"),
            "likes": int(st_obj.get("liked") or g.get("likes") or 0),
            "commander": cmds,
            "stages": stages_out,
            "text": body,
            "names": sorted(n for n in names if n),
        })
    return docs


def _compile_index(docs: list[dict[str, Any]], *, source: str = "builtin") -> dict[str, Any]:
    inv: dict[str, list[list[int]]] = collections.defaultdict(list)
    lens: list[int] = []
    for i, d in enumerate(docs):
        tf = collections.Counter(tokenize_text(f"{d.get('title', '')} {d.get('text', '')}", d.get("names") or ()))
        for nm in d.get("names") or ():
            clean = str(nm).strip().lower()
            if clean:
                tf[clean] += 2
        doc_len = max(1, sum(tf.values()))
        lens.append(doc_len)
        for tok, cnt in tf.items():
            inv[tok].append([i, cnt])
    avg = (sum(lens) / len(lens)) if lens else 1.0
    return {"source": source, "docs": docs, "lens": lens, "avg": avg, "inv": dict(inv)}


class LocalGuideIndex:
    """支持热重载的纯标准库 BM25 攻略与图鉴检索引擎。"""

    def __init__(self, root_dir: Path, index_path: Path | None = None) -> None:
        self.root_dir = Path(root_dir)
        self.catalog = GameCatalogLookup(self.root_dir)
        self.index_path = index_path or (self.root_dir / "logs" / "guide_rag_index.json")
        self._docs: list[dict[str, Any]] = []
        self._lens: list[int] = []
        self._avg: float = 1.0
        self._inv: dict[str, list[list[int]]] = {}
        self._source: str = "builtin"
        self.reload()

    def reload(self) -> None:
        if self.index_path.is_file():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("docs"), list):
                    self._docs = data["docs"]
                    self._lens = data.get("lens") or [1] * len(self._docs)
                    self._avg = float(data.get("avg") or 1.0)
                    self._inv = data.get("inv") or {}
                    self._source = str(data.get("source") or "imported")
                    return
            except (OSError, ValueError):
                pass
        compiled = _compile_index(_build_builtin_docs(self.catalog), source="builtin")
        self._docs = compiled["docs"]
        self._lens = compiled["lens"]
        self._avg = compiled["avg"]
        self._inv = compiled["inv"]
        self._source = compiled["source"]

    def stats(self) -> dict[str, Any]:
        guides = sum(1 for d in self._docs if d.get("kind") == "guide")
        notes = sum(1 for d in self._docs if d.get("kind") == "note")
        builtin = sum(1 for d in self._docs if str(d.get("kind") or "").startswith("builtin_"))
        return {
            "total_docs": len(self._docs),
            "imported_docs": guides + notes,
            "guide_docs": guides,
            "note_docs": notes,
            "builtin_docs": builtin,
            "source": self._source,
            "index_path": str(self.index_path),
        }

    def import_bytes(self, raw_bytes: bytes, filename: str) -> dict[str, Any]:
        """导入用户上传的 JSON / Markdown 攻略并保留已有自定义条目，合并内置图鉴重建索引。"""
        suffix = Path(filename or "guides.json").suffix or ".json"
        imported = _parse_external_guides(raw_bytes, suffix)
        if not imported:
            raise ValueError("未能从文件中解析出有效攻略或摘记条目")
        existing_custom = [
            d for d in self._docs if not str(d.get("kind") or "").startswith("builtin_")
        ]
        by_id: dict[str, dict[str, Any]] = {str(d.get("id") or i): d for i, d in enumerate(existing_custom)}
        for i, d in enumerate(imported):
            by_id[str(d.get("id") or f"new-{i}")] = d
        merged = list(by_id.values()) + _build_builtin_docs(self.catalog)
        compiled = _compile_index(merged, source=f"imported:{Path(filename).name}")
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(compiled, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(self.index_path)
        self.reload()
        return {
            "imported_count": len(imported),
            **self.stats(),
        }

    @staticmethod
    def _matches_filter(doc: dict[str, Any], field: str, value: str) -> bool:
        v = value.strip().lower()
        if not v:
            return True
        if field == "bond":
            return any(
                v in str(b).lower()
                for s in (doc.get("stages") or ())
                for b in list(s.get("season") or ()) + list(s.get("regular") or ())
            ) or any(v in str(n).lower() for n in (doc.get("names") or ()))
        if field == "commander":
            return any(
                v in str(c.get("name") or "").lower()
                or v in str(c.get("initiator") or "").lower()
                or v == str(c.get("id") or "").lower()
                for c in (doc.get("commander") or ())
            )
        if field == "operator":
            return any(
                v in str(o.get("name") or "").lower()
                for s in (doc.get("stages") or ())
                for o in (s.get("ops") or ())
            )
        return True

    def search_guides(
        self,
        query: str = "",
        *,
        k: int = 5,
        bond: str | None = None,
        commander: str | None = None,
        operator: str | None = None,
        full: bool = False,
    ) -> list[dict[str, Any]]:
        k = max(1, min(15, int(k or 5)))
        n = max(1, len(self._docs))
        scores: dict[int, float] = collections.defaultdict(float)
        q_tokens = tokenize_text(query)
        if q_tokens:
            for tok, qtf in collections.Counter(q_tokens).items():
                post = self._inv.get(tok)
                if not post:
                    continue
                idf = math.log(1.0 + (n - len(post) + 0.5) / (len(post) + 0.5))
                boost = 1.0 + 0.15 * min(qtf, 3)
                for doc_idx, cnt in post:
                    denom = cnt + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * self._lens[doc_idx] / self._avg)
                    scores[doc_idx] += idf * cnt * (_BM25_K1 + 1.0) / denom * boost
            pool = list(scores.keys())
        else:
            pool = list(range(len(self._docs)))

        results: list[tuple[float, int, dict[str, Any]]] = []
        for idx in pool:
            d = self._docs[idx]
            if bond and not self._matches_filter(d, "bond", bond):
                continue
            if commander and not self._matches_filter(d, "commander", commander):
                continue
            if operator and not self._matches_filter(d, "operator", operator):
                continue
            score = scores.get(idx, 0.0) + math.log1p(max(0, int(d.get("likes") or 0))) * 0.15
            if d.get("kind") == "guide":
                score += 0.25
            results.append((score, idx, d))
        results.sort(key=lambda item: item[0], reverse=True)
        out = []
        for score, _idx, d in results[:k]:
            item: dict[str, Any] = {
                "guideId": d["id"],
                "kind": d.get("kind"),
                "title": d.get("title"),
                "score": round(score, 3),
                "likes": d.get("likes", 0),
                "commanders": [c.get("name") for c in (d.get("commander") or ()) if c.get("name")],
                "snippet": str(d.get("text") or "")[:220],
            }
            if d.get("url"):
                item["url"] = d["url"]
            if full:
                item["stages"] = d.get("stages") or []
            out.append(item)
        return out

    def get_guide(self, guide_id: str) -> dict[str, Any]:
        gid = str(guide_id or "").strip()
        for d in self._docs:
            if str(d.get("id") or "") == gid:
                return {
                    "found": True,
                    "guideId": d["id"],
                    "kind": d.get("kind"),
                    "title": d.get("title"),
                    "url": d.get("url"),
                    "commanders": d.get("commander") or [],
                    "stages": d.get("stages") or [],
                    "text": d.get("text") or "",
                }
        return {"found": False, "guideId": gid, "message": f"未找到攻略 ID：{gid}"}

    def bond_lineups(self, bond: str) -> dict[str, Any]:
        b = str(bond or "").strip()
        if not b:
            return {"bond": "", "matched_guides": 0, "sub_bonds": [], "top_operators": [], "top_commanders": []}
        sub_cnt: collections.Counter[str] = collections.Counter()
        op_cnt: collections.Counter[str] = collections.Counter()
        cmd_cnt: collections.Counter[str] = collections.Counter()
        examples = []
        matched = 0
        for d in self._docs:
            if not self._matches_filter(d, "bond", b):
                continue
            stages = d.get("stages") or []
            if not stages:
                continue
            matched += 1
            final = stages[-1]
            for reg in list(final.get("regular") or ()) + list(final.get("season") or ()):
                if reg and b.lower() not in reg.lower():
                    sub_cnt[reg] += 1
            for op in final.get("ops") or ():
                nm = op.get("name") if isinstance(op, dict) else str(op)
                if nm:
                    op_cnt[nm] += 1
            for c in d.get("commander") or ():
                if c.get("name"):
                    cmd_cnt[c["name"]] += 1
            examples.append((int(d.get("likes") or 0), d["id"], d["title"]))
        examples.sort(reverse=True)
        denom = max(1, matched)
        return {
            "bond": b,
            "matched_guides": matched,
            "sub_bonds": [{"name": k, "pct": round(v * 100.0 / denom, 1)} for k, v in sub_cnt.most_common(6)],
            "top_operators": [{"name": k, "pct": round(v * 100.0 / denom, 1)} for k, v in op_cnt.most_common(12)],
            "top_commanders": [{"name": k, "count": v} for k, v in cmd_cnt.most_common(5)],
            "top_examples": [{"guideId": gid, "title": title, "likes": likes} for likes, gid, title in examples[:3]],
        }

    def guide_context(
        self,
        *,
        round_num: int = 1,
        guide_id: str | None = None,
        bonds: list[str] | None = None,
        commander: str | None = None,
        owned: list[str] | None = None,
    ) -> dict[str, Any]:
        """返回面向当前回合与已有阵容的精简攻略简报。"""
        if guide_id:
            doc = self.get_guide(guide_id)
            if not doc.get("found"):
                return doc
            stages = doc.get("stages") or []
            picked = [
                s for s in stages
                if isinstance(s.get("r"), list) and len(s["r"]) == 2
                and (s["r"][0] or 1) <= round_num + 2 and (s["r"][1] or 15) >= round_num
            ] or stages[:2]
            return {"mode": "guide", "round": round_num, "guideId": guide_id, "title": doc["title"], "stages": picked}

        bond_list = [str(x).strip() for x in (bonds or ()) if str(x).strip()]
        owned_set = {str(x).strip() for x in (owned or ()) if str(x).strip()}
        query = " ".join(bond_list + ([commander] if commander else []) + list(owned_set)[:6])
        hits = self.search_guides(
            query,
            k=3,
            bond=(bond_list[0] if bond_list else None),
            commander=commander,
            full=True,
        )
        if not hits and commander:
            hits = self.search_guides(
                query,
                k=3,
                bond=(bond_list[0] if bond_list else None),
                full=True,
            )
        summaries = []
        for h in hits:
            stages = h.get("stages") or []
            cur_stages = [
                s for s in stages
                if isinstance(s.get("r"), list) and len(s["r"]) == 2
                and (s["r"][0] or 1) <= round_num + 2 and (s["r"][1] or 15) >= round_num
            ] or stages[:1]
            wanted = [o["name"] for s in cur_stages for o in (s.get("ops") or ()) if o.get("name")]
            missing = [op for op in dict.fromkeys(wanted) if op not in owned_set][:8]
            summaries.append({
                "guideId": h["guideId"],
                "title": h["title"],
                "stages": cur_stages,
                "missing_operators": missing,
            })
        return {"mode": "context", "round": round_num, "bonds": bond_list, "recommendations": summaries}
