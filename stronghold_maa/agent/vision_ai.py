"""视觉 AI 与轻量数字 AI-OCR 加速引擎（纯 CPU onnxruntime，低置信度自动回退原 OCR）。

支持 4 组独立可选 ONNX 视觉组件（全部存于 models/vision_ai/，缺失时零报错静默回退）：
  1. shop_faces：商店 6 张卡面立绘分类器（994 KB，203 类，含卡缝边缘对齐与动画防误读）；
  2. field：棋盘 7x4 + 整备区 10 格小人批量识别（干员/召唤物/替补、四向朝向、阶级与精锐金棋，含 4 帧时序融合与召唤物主人核验）；
  3. equipment：装备栏 5 格空槽/图标/金色强化识别；
  4. ocr_ai：轻量数字专用 CTC OCR（466 KB，免 det.onnx 直读金币/价格/血量/回合）与 PP-OCRv6 small 校验升级。
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable
import urllib.request

import cv2
import numpy as np

# ── 固定校验清单（Pin commit + SHA-256，防止模型与词表错配） ──
SHOP_FACES_URL = "https://www.modelscope.cn/models/HarcoChen/ArkHarness-ShopRecognition/resolve/master/"
SHOP_FACES_FILES: dict[str, str] = {
    "shop_faces.onnx": "45bc0121d07fefac7539ad521c3106f7ed1cd0c9e64814f45af6b21d8a960515",
    "labels.json": "bef54f95a54892bec2bac3338a0b4ea8386ac078f7dc4140dca46c488c740900",
}

ARK_FIELD_URL = "https://modelscope.cn/models/HarcoChen/ark-field/resolve/"
FIELD_COMMIT = "7f2af5fe60da7eeed6d2871e650d5d9d5ed151b5"
FIELD_FILES: dict[str, tuple[str, str]] = {
    "field_model.onnx": (FIELD_COMMIT, "9fef1421bf3057cfa6ea1dd49b4e236597a9b6e1e6563c7a075273d4dd622f43"),
    "field_meta.json": (FIELD_COMMIT, "08e1fb2b3bbeafe1ff32fa19b3e06063ad503ba530cfb582aab6db9d91b1985f"),
}

EQUIP_COMMIT = "96fd67d3824d16eabc7381fe70f767b2c5c4c837"
EQUIP_FILES: dict[str, tuple[str, str]] = {
    "item_model.onnx": (EQUIP_COMMIT, "f324913be2e6c3d3d542e6c71633ace085cdee0d9cf0ce1ff03826714356df9c"),
    "item_meta.json": (EQUIP_COMMIT, "26b1f23fe87df90b0eb6e112c426319f3cae8d0f94e118355a73669b0b4f94d5"),
    "item_gold.onnx": (EQUIP_COMMIT, "af8161e7a878ad05eb43b106013c83118099c434e7edb34a4dba90ce22d25a91"),
}

PPOCR_V6_SMALL_URL = (
    "https://raw.githubusercontent.com/MaaXYZ/MaaCommonAssets/"
    "dabcd4681ac990dc4361de26416d986abd80e4aa/OCR/ppocr_v6/small/"
)
PPOCR_V6_FILES: dict[str, str] = {
    "det.onnx": "66c0f34caaf432553710fd9973a7134d8cf924db7109310c3d2562dcc39b209d",
    "rec.onnx": "7dcf6298d77d2a6eb44c1ebeed990826ca895a9c68d955a3eace00763d052949",
    "keys.txt": "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d",
}

# ── 置信度门槛（低于门槛一律交由原 OCR / 点开详情兜底） ──
SHOP_FACE_CONFIDENCE = 0.85
FIELD_OCCUPANCY_CONFIDENCE = 0.80
FIELD_IDENTITY_CONFIDENCE = 0.65
FIELD_ATTR_CONFIDENCE = 0.80
EQUIP_EMPTY_CONFIDENCE = 0.995
EQUIP_ICON_CONFIDENCE = 0.80
EQUIP_STRICT_CONFIDENCE = 0.96
DIGITS_OCR_CONFIDENCE = 0.90

# ── 1280x720 基准几何参数（与训练视角保持一致，运行时按实际分辨率等比缩放） ──
_FIELD_CROP_W = 72
_FIELD_CROP_H = 128
_FIELD_OUT_W = 54
_FIELD_OUT_H = 96
_FIELD_FOOT_UP = 108

_VIEW_HOMOGRAPHY: dict[str, np.ndarray] = {
    "normal": np.array(
        [
            [134.0904616696, 33.4111393835, -5.9788766456],
            [0.504357347, -91.585089369, 1483.8997676871],
            [0.0011154761, 0.0559105284, 1.0],
        ],
        dtype=np.float64,
    ),
    "shopExpanded": np.array(
        [
            [92.4565185302, 17.8978977733, 155.2492985899],
            [-1.0266447592, -64.7288840254, 1038.2341651006],
            [-0.0028029361, 0.0334361565, 1.0],
        ],
        dtype=np.float64,
    ),
}

_BENCH_CENTERS_720: dict[str, tuple[tuple[int, int], ...]] = {
    "normal": (
        (139, 609), (238, 609), (339, 609), (438, 609), (539, 609),
        (638, 609), (737, 609), (837, 609), (937, 609), (1036, 609),
    ),
    "shopExpanded": (
        (187, 482), (269, 482), (350, 482), (430, 482), (511, 482),
        (593, 482), (675, 482), (758, 482), (840, 482), (923, 482),
    ),
}

_EQUIP_CENTERS_720: tuple[tuple[int, int], ...] = (
    (522, 402), (602, 402), (680, 402), (758, 402), (834, 402),
)

_HIGH_GROUND_OFFSETS: dict[str, dict[str, dict[tuple[int, int], tuple[float, float]]]] = {
    "m05": {
        "normal": {(10, 4): (3, -13), (11, 4): (3, -13), (12, 4): (3, -13)},
        "shopExpanded": {(10, 4): (3, -11), (11, 4): (3, -11), (12, 4): (3, -11)},
    },
    "m06": {
        "normal": {(10, 4): (3, -13), (11, 5): (2, -13), (12, 6): (0, -13)},
        "shopExpanded": {(10, 4): (3, -12), (11, 5): (2, -12), (12, 6): (0, -12)},
    },
    "m09": {
        "normal": {(10, 6): (0, -12)},
        "shopExpanded": {(10, 6): (0, -10)},
    },
    "m10": {
        "normal": {(10, 3): (3, -13), (11, 3): (3, -13), (12, 3): (3, -13)},
        "shopExpanded": {(10, 3): (3, -12), (11, 3): (3, -12), (12, 3): (3, -12)},
    },
    "m11": {
        "normal": {(10, 4): (3, -13)},
        "shopExpanded": {(10, 4): (3, -12)},
    },
}

# 召唤物 -> 主人映射（同帧若未在另一格观测到主人，则降级为不确定交由详情核对）
SUMMON_OWNER_MAP: dict[str, str] = {
    "幻影": "夜莺",
    "工程蓄水炮": "温蒂",
    "斯卡蒂的海嗣": "浊心斯卡蒂",
    "全自动造型仪": "罗比菈塔",
    "打字机": "鸿雪",
    "铁钳号": "白铁",
    "狼群": "伺夜",
    "机动盾牌": "涤火杰西卡",
    "樱桃三号": "渡桥",
    "爬行号": "凯瑟琳",
    "重构体": "Mon3tr",
    "本能的召唤": "酒神",
    "指挥中心": "可露希尔",
    "结构性原理": "机械师",
}

_ALL_BOARD_TILES: tuple[tuple[int, int], ...] = tuple(
    (r, c) for r in range(9, 13) for c in range(3, 10)
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.clip(np.sum(ex, axis=axis, keepdims=True), 1e-12, None)


def _load_ort_session(model_path: Path, threads: int = 2) -> Any:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(threads))
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def _to_rgb_720(bgr_or_rgb: np.ndarray, *, is_bgr: bool = True) -> np.ndarray:
    img = bgr_or_rgb
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"无效图像维度：{img.shape}")
    if img.shape[2] == 4:
        img = img[:, :, :3]
    rgb = img[:, :, ::-1] if is_bgr else img
    if rgb.shape[:2] != (720, 1280):
        rgb = cv2.resize(rgb, (1280, 720), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(rgb)


def _build_label_name_lookup(root_dir: Path) -> dict[str, tuple[str, str]]:
    """从本机 chess.json / items.json 构建 charId/itemId -> (中文名, 'operator'|'equipment') 映射。"""
    lookup: dict[str, tuple[str, str]] = {}
    data_candidates = [
        root_dir / "models" / "alphaark" / "data",
        root_dir.parent / "stronghold_rl_ai" / "data",
    ]
    for data_dir in data_candidates:
        chess_path = data_dir / "chess.json"
        if chess_path.is_file():
            try:
                raw = json.loads(chess_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for cid, rec in raw.items():
                        if not isinstance(rec, dict) or rec.get("isGolden"):
                            continue
                        name = str(rec.get("name") or "").strip()
                        if not name:
                            continue
                        char_id = str(rec.get("charId") or "").strip()
                        if char_id and char_id not in lookup:
                            lookup[char_id] = (name, "operator")
                        if cid not in lookup:
                            lookup[cid] = (name, "operator")
            except (OSError, ValueError):
                pass
        items_path = data_dir / "items.json"
        if items_path.is_file():
            try:
                raw = json.loads(items_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for iid, rec in raw.items():
                        if not isinstance(rec, dict) or rec.get("isGolden"):
                            continue
                        name = str(rec.get("name") or "").strip()
                        if not name:
                            continue
                        if iid not in lookup:
                            lookup[iid] = (name, "equipment")
                        icon_id = str(rec.get("iconId") or rec.get("baseId") or "").strip()
                        if icon_id and icon_id not in lookup:
                            lookup[icon_id] = (name, "equipment")
            except (OSError, ValueError):
                pass
        if lookup:
            break
    return lookup


def detect_shop_gutter_shift(bgr_image: np.ndarray, card_rects: list[Any]) -> tuple[bool, int]:
    """检测商店卡缝边缘，返回 (卡排是否稳定完整, 水平像素偏移量)。

    当卡牌正在上升/滚动动画中（仅露出下缘、上缘无清晰卡缝）时返回 (False, 0)，
    避免在过渡帧误触发视觉分类。
    """
    if bgr_image is None or bgr_image.ndim != 3 or len(card_rects) < 3:
        return True, 0
    h, w = bgr_image.shape[:2]
    centers = np.array([int(getattr(r, "center").x if hasattr(r, "center") else (r.x + r.w // 2)) for r in card_rects])
    diffs = np.diff(centers)
    if diffs.size == 0:
        return True, 0
    radius = int(np.median(diffs)) // 4
    midpoints = (centers[1:] + centers[:-1]) // 2
    if radius < 2 or int(midpoints[0]) < radius or int(midpoints[-1]) + radius >= w:
        return True, 0
    top = max(0, int(card_rects[0].y))
    bottom = min(h, int(card_rects[0].y + card_rects[0].h * 0.72))
    if bottom - top < 18:
        return True, 0
    offsets = np.arange(-radius, radius + 1)
    xs = midpoints[:, None] + offsets
    pixels = bgr_image[top:bottom:3, xs].astype(np.int16)
    edges = np.abs(np.diff(pixels, axis=2)).max(axis=3) >= 18
    parts = np.array_split(edges, 3)
    upper, lower = parts[0], parts[2]
    if upper.size == 0 or lower.size == 0:
        return True, 0
    lower_cov = np.median(lower.mean(axis=0), axis=0)
    rims = offsets[:-1][lower_cov >= 0.75]
    if len(rims) < 2 or not (max(1, radius // 8) <= int(rims[-1] - rims[0]) <= max(2, radius // 2)):
        return True, 0
    upper_max = float(np.median(upper.mean(axis=0), axis=0).max())
    top_slice = upper[: max(1, min(3, upper.shape[0])), :, lower_cov >= 0.75]
    top_max = float(np.median(top_slice.mean(axis=0), axis=0).max()) if top_slice.size else 0.0
    if upper_max < 0.25 or top_max < 0.50:
        return False, 0
    if int(rims[0]) <= 0 <= int(rims[-1]):
        return True, 0
    return True, int(round((int(rims[0]) + int(rims[-1]) + 1) / 2.0))


class ShopFaceRecognizer:
    """商店 6 卡位立绘 ONNX 视觉分类器（单卡约 2 毫秒，背景或低置信度返回 None 回退 OCR）。"""

    def __init__(
        self,
        model_path: Path,
        labels_path: Path,
        label_lookup: dict[str, tuple[str, str]],
        *,
        threshold: float = SHOP_FACE_CONFIDENCE,
        threads: int = 2,
    ) -> None:
        self.model_path = Path(model_path)
        self.labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        self.label_lookup = label_lookup
        self.threshold = float(threshold)
        self._session = _load_ort_session(self.model_path, threads=threads)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._in_h = int(inp.shape[2]) if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) else 104
        self._in_w = int(inp.shape[3]) if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) else 108

    def classify_crop_rgb(self, crop_rgb: np.ndarray) -> dict[str, Any] | None:
        """对单张 RGB 头像区域做推理；命中且置信度达标时返回名称与类别，否则返回 None。"""
        if crop_rgb is None or crop_rgb.size == 0:
            return None
        resized = (
            cv2.resize(crop_rgb, (self._in_w, self._in_h), interpolation=cv2.INTER_LINEAR)
            if crop_rgb.shape[:2] != (self._in_h, self._in_w)
            else crop_rgb
        )
        tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        logits = self._session.run(None, {self._input_name: tensor})[0]
        probs = _softmax(logits, axis=1)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        if idx <= 0 or idx >= len(self.labels) or conf < self.threshold:
            return None
        label_key = str(self.labels[idx])
        mapped = self.label_lookup.get(label_key)
        if mapped is None:
            return None
        name, kind = mapped
        return {
            "label": label_key,
            "name": name,
            "kind": kind,
            "confidence": round(conf, 4),
        }

    def recognize_slots(
        self,
        bgr_image: np.ndarray,
        card_rects: list[Any],
        *,
        sold_flags: list[bool] | None = None,
        reward_phase: bool = False,
    ) -> tuple[bool, dict[int, dict[str, Any]]]:
        """批量识别商店卡槽，返回 (画面是否稳定, {slot: hit})。"""
        stable, shift_x = detect_shop_gutter_shift(bgr_image, card_rects)
        if not stable:
            return False, {}
        rgb_720 = _to_rgb_720(bgr_image, is_bgr=True)
        h, w = bgr_image.shape[:2]
        sx = 1280.0 / max(1, w)
        sy = 720.0 / max(1, h)
        top_720 = 540 + (8 if reward_phase else 0)
        hits: dict[int, dict[str, Any]] = {}
        for slot, rect in enumerate(card_rects):
            if sold_flags and slot < len(sold_flags) and sold_flags[slot]:
                continue
            cx_orig = float(rect.center.x if hasattr(rect, "center") else (rect.x + rect.w * 0.5))
            cx_720 = int(round((cx_orig + shift_x) * sx))
            x0 = max(0, cx_720 - 38)
            y0 = max(0, top_720)
            x1 = min(1280, x0 + 108)
            y1 = min(720, y0 + 104)
            if x1 - x0 < 32 or y1 - y0 < 32:
                continue
            crop = rgb_720[y0:y1, x0:x1]
            pred = self.classify_crop_rgb(crop)
            if pred is not None:
                pred["slot"] = slot
                pred["shift_x"] = shift_x
                hits[slot] = pred
        return True, hits


class FieldFrameFuser:
    """多帧时序投票融合器（4 帧 / 12 秒窗，棋盘突变时自动清空旧缓存）。"""

    def __init__(self, *, window: int = 4, max_age: float = 12.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.window = max(1, int(window))
        self.max_age = float(max_age)
        self.clock = clock
        self._buffers: dict[str, list[tuple[float, dict[tuple[int, int], dict[str, Any]]]]] = {}

    @staticmethod
    def _occ_score(row: dict[str, Any]) -> float:
        pe = float(row.get("p_empty", 1.0))
        return (1.0 - pe) if row.get("occupied", True) else pe

    @classmethod
    def _contradicts(
        cls,
        prev_map: dict[tuple[int, int], dict[str, Any]],
        cur_map: dict[tuple[int, int], dict[str, Any]],
    ) -> bool:
        for cell, cur in cur_map.items():
            old = prev_map.get(cell)
            if old is None:
                continue
            if (
                cls._occ_score(old) >= FIELD_OCCUPANCY_CONFIDENCE
                and cls._occ_score(cur) >= FIELD_OCCUPANCY_CONFIDENCE
                and bool(old.get("occupied")) != bool(cur.get("occupied"))
            ):
                return True
            if old.get("occupied") and cur.get("occupied"):
                if (
                    float(old.get("confidence", 0.0)) >= FIELD_ATTR_CONFIDENCE
                    and float(cur.get("confidence", 0.0)) >= FIELD_ATTR_CONFIDENCE
                    and old.get("operator")
                    and cur.get("operator")
                    and old.get("operator") != cur.get("operator")
                ):
                    return True
                if (
                    float(old.get("dir_confidence", 0.0)) >= FIELD_ATTR_CONFIDENCE
                    and float(cur.get("dir_confidence", 0.0)) >= FIELD_ATTR_CONFIDENCE
                    and old.get("dir")
                    and cur.get("dir")
                    and old.get("dir") != cur.get("dir")
                ):
                    return True
        return False

    def fuse(self, key: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        now = self.clock()
        cur_map = {(int(r["row"]), int(r["col"])): r for r in rows}
        hist = [(t, m) for t, m in self._buffers.get(key, []) if now - t <= self.max_age]
        if hist and self._contradicts(hist[-1][1], cur_map):
            hist = []
        hist = (hist + [(now, cur_map)])[-self.window :]
        self._buffers[key] = hist
        if len(hist) <= 1:
            return rows

        merged: list[dict[str, Any]] = []
        for row in rows:
            cell = (int(row["row"]), int(row["col"]))
            series = [m[cell] for _, m in hist if cell in m]
            if len(series) <= 1:
                merged.append(row)
                continue
            out = dict(row)
            used = 1
            if self._occ_score(row) < FIELD_OCCUPANCY_CONFIDENCE:
                mean_empty = sum(float(r.get("p_empty", 1.0)) for r in series) / len(series)
                out["p_empty"] = round(mean_empty, 4)
                out["occupied"] = mean_empty < 0.5
                used = len(series)
                if not out["occupied"]:
                    out["fused_frames"] = used
                    merged.append(out)
                    continue
            occ_rows = [r for r in series if r.get("occupied") and r.get("operator")]
            if out.get("occupied") and occ_rows and float(row.get("confidence", 0.0)) < FIELD_ATTR_CONFIDENCE:
                votes: dict[str, float] = defaultdict(float)
                groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for r in occ_rows:
                    op = str(r["operator"])
                    votes[op] += float(r.get("confidence", 0.0))
                    groups[op].append(r)
                repeated = [k for k, g in groups.items() if len(g) >= 2]
                winner = max(repeated, key=votes.__getitem__) if repeated else max(votes, key=votes.__getitem__)
                best = max(groups[winner], key=lambda r: float(r.get("confidence", 0.0)))
                for field_k in ("operator", "confidence", "tier", "gold", "tier_confidence", "dir", "dir_confidence"):
                    if field_k in best:
                        out[field_k] = best[field_k]
                used = max(used, len(occ_rows))
            if used > 1:
                out["fused_frames"] = used
            merged.append(out)
        return merged


class FieldPieceRecognizer:
    """棋盘 7x4 与整备区 10 格小人批量 ONNX 识别器（纯 CPU 约 40 毫秒/帧）。"""

    def __init__(
        self,
        model_path: Path,
        meta_path: Path,
        *,
        threshold: float = FIELD_IDENTITY_CONFIDENCE,
        threads: int = 2,
    ) -> None:
        self.model_path = Path(model_path)
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.vocab: list[str] = list(meta.get("vocab") or ())
        self.summons: set[str] = set(meta.get("summons") or ())
        self.substitutes: dict[str, Any] = dict(meta.get("substitutes") or {})
        self.dirs: list[str] = list(meta.get("dirs") or ["UP", "RIGHT", "DOWN", "LEFT"])
        self.threshold = float(threshold)
        self._session = _load_ort_session(self.model_path, threads=threads)
        self._input_name = self._session.get_inputs()[0].name
        self.fuser = FieldFrameFuser()

    @staticmethod
    def _project(view: str, tile: tuple[int, int]) -> tuple[float, float]:
        mat = _VIEW_HOMOGRAPHY.get(view, _VIEW_HOMOGRAPHY["normal"])
        p = mat @ np.array([float(tile[1]), float(tile[0]), 1.0], dtype=np.float64)
        return float(p[0] / p[2]), float(p[1] / p[2])

    @classmethod
    def _tile_anchor(cls, stage: str, tile: tuple[int, int], view: str) -> tuple[int, int]:
        x, y = cls._project(view, tile)
        short = stage.split("_")[-1] if stage else ""
        dx, dy = _HIGH_GROUND_OFFSETS.get(short, {}).get(view, {}).get(tile, (0.0, 0.0))
        return int(round(x + dx)), int(round(y + dy))

    @classmethod
    def _view_scale(cls, tile: tuple[int, int], view: str) -> float:
        if view == "normal":
            return 1.0
        dx_norm = cls._project("normal", (tile[0], tile[1] + 1))[0] - cls._project("normal", tile)[0]
        dx_view = cls._project(view, (tile[0], tile[1] + 1))[0] - cls._project(view, tile)[0]
        return float(dx_norm / dx_view) if abs(dx_view) > 1e-3 else 1.0

    @staticmethod
    def _crop_foot(rgb_720: np.ndarray, fx: int, fy: int, scale: float = 1.0) -> np.ndarray:
        w = max(8, int(round(_FIELD_CROP_W * scale)))
        h = max(8, int(round(_FIELD_CROP_H * scale)))
        up = int(round(_FIELD_FOOT_UP * scale))
        x0, y0 = fx - w // 2, fy - up
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(1280, x0 + w), min(720, y0 + h)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb_720[sy0:sy1, sx0:sx1]
        return cv2.resize(canvas, (_FIELD_OUT_W, _FIELD_OUT_H), interpolation=cv2.INTER_LINEAR)

    def _infer_crops(self, crops: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = np.ascontiguousarray(np.stack(crops, axis=0).transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
        cls_l, dir_l, tier_l = self._session.run(None, {self._input_name: batch})
        return _softmax(cls_l, axis=1), _softmax(dir_l, axis=1), _softmax(tier_l, axis=1)

    def _decode_row(
        self,
        p_cls: np.ndarray,
        p_dir: np.ndarray,
        p_tier: np.ndarray,
        base_fields: dict[str, Any],
    ) -> dict[str, Any]:
        pe = float(p_cls[0])
        occ = pe < 0.5
        row: dict[str, Any] = {**base_fields, "occupied": occ, "p_empty": round(pe, 4)}
        if not occ:
            return row
        non_empty = p_cls[1:]
        total = max(float(non_empty.sum()), 1e-9)
        top_idx = int(np.argmax(non_empty))
        conf = float(non_empty[top_idx] / total)
        raw_name = self.vocab[1 + top_idx] if (1 + top_idx) < len(self.vocab) else ""
        dir_idx = int(np.argmax(p_dir))
        tier_idx = int(np.argmax(p_tier))
        row.update({
            "operator": None,
            "summon": None,
            "substitute": None,
            "confidence": round(conf, 4),
            "dir": self.dirs[dir_idx] if dir_idx < len(self.dirs) else "RIGHT",
            "dir_confidence": round(float(p_dir[dir_idx]), 4),
            "tier": (tier_idx % 6) + 1,
            "gold": bool(tier_idx // 6),
            "tier_confidence": round(float(p_tier[tier_idx]), 4),
        })
        if conf >= self.threshold and raw_name:
            if raw_name in self.summons:
                row["summon"] = raw_name
            elif raw_name in self.substitutes:
                row["substitute"] = raw_name
            else:
                row["operator"] = raw_name
        return row

    def recognize_board(
        self,
        bgr_image: np.ndarray,
        *,
        stage: str = "",
        view: str = "normal",
        tiles: list[tuple[int, int]] | None = None,
        include_empty: bool = False,
        fuse: bool = True,
    ) -> list[dict[str, Any]]:
        rgb = _to_rgb_720(bgr_image, is_bgr=True)
        use_tiles = list(tiles) if tiles else list(_ALL_BOARD_TILES)
        crops = [
            self._crop_foot(rgb, *self._tile_anchor(stage, t, view), self._view_scale(t, view))
            for t in use_tiles
        ]
        pc, pd, pt = self._infer_crops(crops)
        # 召唤物跨格主人核验：统计所有非空格上候选概率 >= 0.2 的干员名
        seen_owners: dict[tuple[int, int], set[str]] = {}
        for t, p in zip(use_tiles, pc):
            if float(p[0]) <= 0.2:
                denom = max(float(p[1:].sum()), 1e-9)
                seen_owners[t] = {
                    self.vocab[1 + int(k)]
                    for k in np.nonzero(p[1:] >= 0.2 * denom)[0]
                    if (1 + int(k)) < len(self.vocab)
                }

        rows: list[dict[str, Any]] = []
        for idx, (r, c) in enumerate(use_tiles):
            row = self._decode_row(pc[idx], pd[idx], pt[idx], {"row": int(r), "col": int(c)})
            if row.get("summon"):
                owner = SUMMON_OWNER_MAP.get(str(row["summon"]))
                if owner and not any(owner in names for tile_k, names in seen_owners.items() if tile_k != (r, c)):
                    row["summon"] = None
                    row["owner_missing"] = True
                    row["confidence"] = min(float(row["confidence"]), 0.5)
            rows.append(row)

        if fuse:
            rows = self.fuser.fuse(f"{stage}:{view}", rows)
        return rows if include_empty else [r for r in rows if r.get("occupied")]

    def recognize_bench(
        self,
        bgr_image: np.ndarray,
        *,
        view: str = "shopExpanded",
        include_empty: bool = False,
    ) -> list[dict[str, Any]]:
        rgb = _to_rgb_720(bgr_image, is_bgr=True)
        centers = _BENCH_CENTERS_720.get(view, _BENCH_CENTERS_720["shopExpanded"])
        crops = [self._crop_foot(rgb, x, y + 4, 1.0) for x, y in centers]
        pc, pd, pt = self._infer_crops(crops)
        out: list[dict[str, Any]] = []
        for slot in range(len(centers)):
            row = self._decode_row(pc[slot], pd[slot], pt[slot], {"slot": slot})
            if include_empty or row.get("occupied"):
                out.append(row)
        return out


class EquipmentBarRecognizer:
    """装备栏 5 格 ONNX 批量识别器（支持空槽、图标与 item_gold.onnx 金色强化判定）。"""

    def __init__(
        self,
        model_path: Path,
        meta_path: Path,
        gold_model_path: Path | None,
        label_lookup: dict[str, tuple[str, str]],
        *,
        threads: int = 2,
    ) -> None:
        self.meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.vocab: list[str] = list(
            self.meta.get("vocab") or self.meta.get("labels") or self.meta.get("classes") or ()
        )
        self.label_lookup = label_lookup
        self._session = _load_ort_session(Path(model_path), threads=threads)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._in_h = int(inp.shape[2]) if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) else 64
        self._in_w = int(inp.shape[3]) if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) else 64
        self._crop_half = int(self.meta.get("crop_half") or 36)
        self._gold_session = (
            _load_ort_session(Path(gold_model_path), threads=threads)
            if gold_model_path is not None and Path(gold_model_path).is_file()
            else None
        )
        self._gold_input = self._gold_session.get_inputs()[0].name if self._gold_session else ""

    def recognize(
        self,
        bgr_image: np.ndarray,
        *,
        centers_720: tuple[tuple[int, int], ...] = _EQUIP_CENTERS_720,
    ) -> list[dict[str, Any]]:
        rgb = _to_rgb_720(bgr_image, is_bgr=True)
        half = self._crop_half
        crops: list[np.ndarray] = []
        for cx, cy in centers_720:
            x0, y0 = max(0, cx - half), max(0, cy - half)
            x1, y1 = min(1280, cx + half), min(720, cy + half)
            patch = rgb[y0:y1, x0:x1]
            if patch.size == 0:
                patch = np.zeros((self._in_h, self._in_w, 3), dtype=np.uint8)
            else:
                patch = cv2.resize(patch, (self._in_w, self._in_h), interpolation=cv2.INTER_LINEAR)
            crops.append(patch)

        batch = np.ascontiguousarray(np.stack(crops, axis=0).transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
        probs = _softmax(self._session.run(None, {self._input_name: batch})[0], axis=1)

        gold_probs: np.ndarray | None = None
        if self._gold_session is not None:
            g_inp = self._gold_session.get_inputs()[0]
            gh = int(g_inp.shape[2]) if len(g_inp.shape) >= 4 and isinstance(g_inp.shape[2], int) else self._in_h
            gw = int(g_inp.shape[3]) if len(g_inp.shape) >= 4 and isinstance(g_inp.shape[3], int) else self._in_w
            g_batch = (
                batch
                if (gh == self._in_h and gw == self._in_w)
                else np.ascontiguousarray(
                    np.stack([cv2.resize(c, (gw, gh), interpolation=cv2.INTER_LINEAR) for c in crops], axis=0)
                    .transpose(0, 3, 1, 2),
                    dtype=np.float32,
                ) / 255.0
            )
            gold_probs = _softmax(self._gold_session.run(None, {self._gold_input: g_batch})[0], axis=1)

        out: list[dict[str, Any]] = []
        for slot in range(len(centers_720)):
            pe = float(probs[slot, 0]) if probs.shape[1] > 1 else 1.0
            occ = pe < 0.5
            row: dict[str, Any] = {
                "slot": slot,
                "occupied": occ,
                "p_empty": round(pe, 4),
                "certain_empty": (not occ) and pe >= EQUIP_EMPTY_CONFIDENCE,
                "name": None,
                "confidence": 0.0,
                "gold": None,
                "gold_confidence": 0.0,
            }
            if occ and probs.shape[1] > 1:
                non_empty = probs[slot, 1:]
                tot = max(float(non_empty.sum()), 1e-9)
                idx = int(np.argmax(non_empty))
                conf = float(non_empty[idx] / tot)
                raw_key = self.vocab[1 + idx] if (1 + idx) < len(self.vocab) else ""
                mapped = self.label_lookup.get(raw_key)
                row["raw_label"] = raw_key
                row["name"] = mapped[0] if mapped else (raw_key or None)
                row["confidence"] = round(conf, 4)
                if gold_probs is not None and gold_probs.shape[1] >= 2:
                    g_idx = int(np.argmax(gold_probs[slot]))
                    row["gold"] = bool(g_idx == 1)
                    row["gold_confidence"] = round(float(gold_probs[slot, g_idx]), 4)
            out.append(row)
        return out


class DigitsOcrRecognizer:
    """专用 466 KB 轻量数字 CTC ONNX 识别器（免 det.onnx，直读金币/价格/回合/血量）。"""

    def __init__(self, model_path: Path, keys_path: Path, *, threads: int = 1) -> None:
        self.model_path = Path(model_path)
        chars = [ln.strip() for ln in Path(keys_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        # PaddleOCR CTC 字典：0=blank，1..N=字符表，末位=空格
        self.alphabet = [""] + chars + [" "]
        self._session = _load_ort_session(self.model_path, threads=threads)
        self._input_name = self._session.get_inputs()[0].name

    @staticmethod
    def _apply_color_filter(bgr_crop: np.ndarray, color_filter: str) -> np.ndarray:
        if not color_filter or color_filter == "none":
            return bgr_crop
        hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
        if color_filter == "gold":
            mask = cv2.inRange(hsv, np.array([15, 100, 145]), np.array([43, 255, 255]))
        elif color_filter == "light":
            mask = cv2.inRange(hsv, np.array([0, 0, 126]), np.array([179, 85, 255]))
        elif color_filter == "gold_or_light":
            m1 = cv2.inRange(hsv, np.array([15, 100, 145]), np.array([43, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([179, 75, 255]))
            mask = cv2.bitwise_or(m1, m2)
        elif color_filter == "red":
            m1 = cv2.inRange(hsv, np.array([0, 120, 150]), np.array([12, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([165, 120, 150]), np.array([179, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)
        else:
            return bgr_crop
        if int(mask.max()) == 0:
            return bgr_crop
        # 白字黑底最贴合 PaddleOCR 训练分布
        return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    def recognize_int(
        self,
        bgr_crop: np.ndarray,
        *,
        min_val: int = 0,
        max_val: int = 999,
        color_filter: str = "none",
    ) -> tuple[int | None, float]:
        """识别纯数字 ROI，返回 (整数值或 None, 平均字符置信度)。"""
        if bgr_crop is None or bgr_crop.size == 0 or bgr_crop.ndim != 3:
            return None, 0.0
        proc = self._apply_color_filter(bgr_crop, color_filter)
        ch, cw = proc.shape[:2]
        if ch < 4 or cw < 4:
            return None, 0.0
        target_h = 48
        target_w = max(16, min(320, int(round(cw * (target_h / float(ch))))))
        resized = cv2.resize(proc, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)
        scores = self._session.run(None, {self._input_name: tensor})[0]
        probs = _softmax(scores, axis=-1)[0] if (scores.max() > 1.001 or scores.min() < -0.001) else scores[0]
        pred_ids = np.argmax(probs, axis=-1)
        pred_confs = np.max(probs, axis=-1)
        chars: list[str] = []
        confs: list[float] = []
        prev = 0
        for idx_raw, conf_raw in zip(pred_ids.tolist(), pred_confs.tolist()):
            if idx_raw != 0 and idx_raw != prev and idx_raw < len(self.alphabet):
                ch_txt = self.alphabet[idx_raw]
                if ch_txt.isdigit():
                    chars.append(ch_txt)
                    confs.append(float(conf_raw))
            prev = idx_raw
        if not chars:
            return None, 0.0
        val = int("".join(chars))
        avg_conf = sum(confs) / len(confs)
        if not (min_val <= val <= max_val):
            return None, avg_conf
        return val, round(avg_conf, 4)


class VisionAiEngine:
    """统一管理 4 个轻量视觉 AI / AI-OCR 子引擎，懒加载且缺失组件零报错静默回退。"""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.models_dir = self.root_dir / "models" / "vision_ai"
        self._lock = threading.Lock()
        self._label_lookup: dict[str, tuple[str, str]] | None = None
        self._shop: ShopFaceRecognizer | None = None
        self._field: FieldPieceRecognizer | None = None
        self._equip: EquipmentBarRecognizer | None = None
        self._digits: DigitsOcrRecognizer | None = None
        self._loaded: set[str] = set()
        self.stats: dict[str, int] = {
            "shop_ai_hits": 0,
            "shop_ocr_fallbacks": 0,
            "digits_ai_hits": 0,
            "field_ai_calls": 0,
            "equip_ai_calls": 0,
        }

    def _lookup(self) -> dict[str, tuple[str, str]]:
        if self._label_lookup is None:
            self._label_lookup = _build_label_name_lookup(self.root_dir)
        return self._label_lookup

    def _find_shop_files(self) -> tuple[Path, Path] | None:
        candidates = [
            (self.models_dir / "shop_faces.onnx", self.models_dir / "labels.json"),
            (
                self.root_dir.parent
                / "stronghold_rl_ai"
                / "runs"
                / "community_models"
                / "arkharness_shop_recognition_onnx"
                / "model"
                / "classify"
                / "shop_faces.onnx",
                self.root_dir.parent
                / "stronghold_rl_ai"
                / "runs"
                / "community_models"
                / "arkharness_shop_recognition_onnx"
                / "labels.json",
            ),
        ]
        for m_p, l_p in candidates:
            if m_p.is_file() and l_p.is_file():
                return m_p, l_p
        return None

    def _find_digits_files(self) -> tuple[Path, Path] | None:
        candidates = [
            (self.models_dir / "digits" / "rec.onnx", self.models_dir / "digits" / "keys.txt"),
            (
                self.root_dir / "resource" / "base" / "model" / "ocr" / "digits" / "rec.onnx",
                self.root_dir / "resource" / "base" / "model" / "ocr" / "digits" / "keys.txt",
            ),
        ]
        for m_p, k_p in candidates:
            if m_p.is_file() and k_p.is_file():
                return m_p, k_p
        return None

    @property
    def shop_faces_ready(self) -> bool:
        return self._find_shop_files() is not None

    @property
    def field_ready(self) -> bool:
        return (self.models_dir / "field_model.onnx").is_file() and (self.models_dir / "field_meta.json").is_file()

    @property
    def equipment_ready(self) -> bool:
        return (self.models_dir / "item_model.onnx").is_file() and (self.models_dir / "item_meta.json").is_file()

    @property
    def digits_ocr_ready(self) -> bool:
        return self._find_digits_files() is not None

    def reload(self) -> None:
        with self._lock:
            self._shop = None
            self._field = None
            self._equip = None
            self._digits = None
            self._loaded.clear()

    def get_shop(self) -> ShopFaceRecognizer | None:
        with self._lock:
            if "shop" not in self._loaded:
                self._loaded.add("shop")
                pair = self._find_shop_files()
                if pair is not None:
                    try:
                        self._shop = ShopFaceRecognizer(pair[0], pair[1], self._lookup())
                    except Exception:
                        self._shop = None
            return self._shop

    def get_field(self) -> FieldPieceRecognizer | None:
        with self._lock:
            if "field" not in self._loaded:
                self._loaded.add("field")
                if self.field_ready:
                    try:
                        self._field = FieldPieceRecognizer(
                            self.models_dir / "field_model.onnx",
                            self.models_dir / "field_meta.json",
                        )
                    except Exception:
                        self._field = None
            return self._field

    def get_equipment(self) -> EquipmentBarRecognizer | None:
        with self._lock:
            if "equipment" not in self._loaded:
                self._loaded.add("equipment")
                if self.equipment_ready:
                    try:
                        gold_p = self.models_dir / "item_gold.onnx"
                        self._equip = EquipmentBarRecognizer(
                            self.models_dir / "item_model.onnx",
                            self.models_dir / "item_meta.json",
                            gold_p if gold_p.is_file() else None,
                            self._lookup(),
                        )
                    except Exception:
                        self._equip = None
            return self._equip

    def get_digits(self) -> DigitsOcrRecognizer | None:
        with self._lock:
            if "digits" not in self._loaded:
                self._loaded.add("digits")
                pair = self._find_digits_files()
                if pair is not None:
                    try:
                        self._digits = DigitsOcrRecognizer(pair[0], pair[1])
                    except Exception:
                        self._digits = None
            return self._digits

    def recognize_shop_slots(
        self,
        bgr_image: np.ndarray,
        card_rects: list[Any],
        *,
        sold_flags: list[bool] | None = None,
        reward_phase: bool = False,
    ) -> tuple[bool, dict[int, dict[str, Any]]]:
        rec = self.get_shop()
        if rec is None:
            return True, {}
        stable, hits = rec.recognize_slots(
            bgr_image, card_rects, sold_flags=sold_flags, reward_phase=reward_phase,
        )
        self.stats["shop_ai_hits"] += len(hits)
        return stable, hits

    def recognize_digits(
        self,
        bgr_crop: np.ndarray,
        *,
        min_val: int = 0,
        max_val: int = 999,
        color_filter: str = "none",
    ) -> tuple[int | None, float]:
        rec = self.get_digits()
        if rec is None:
            return None, 0.0
        val, conf = rec.recognize_int(bgr_crop, min_val=min_val, max_val=max_val, color_filter=color_filter)
        if val is not None and conf >= DIGITS_OCR_CONFIDENCE:
            self.stats["digits_ai_hits"] += 1
        return val, conf

    def recognize_board(
        self,
        bgr_image: np.ndarray,
        *,
        stage: str = "",
        view: str = "normal",
        include_empty: bool = False,
    ) -> list[dict[str, Any]]:
        rec = self.get_field()
        if rec is None:
            return []
        self.stats["field_ai_calls"] += 1
        return rec.recognize_board(bgr_image, stage=stage, view=view, include_empty=include_empty)

    def recognize_bench(
        self,
        bgr_image: np.ndarray,
        *,
        view: str = "shopExpanded",
        include_empty: bool = False,
    ) -> list[dict[str, Any]]:
        rec = self.get_field()
        if rec is None:
            return []
        return rec.recognize_bench(bgr_image, view=view, include_empty=include_empty)

    def recognize_equips(self, bgr_image: np.ndarray) -> list[dict[str, Any]]:
        rec = self.get_equipment()
        if rec is None:
            return []
        self.stats["equip_ai_calls"] += 1
        return rec.recognize(bgr_image)


def vision_ai_status(root_dir: Path) -> dict[str, Any]:
    """返回 4 组视觉 AI 与轻量 OCR 模型的安装状态与磁盘大小。"""
    root = Path(root_dir)
    engine = VisionAiEngine(root)
    ocr_dir = root / "resource" / "base" / "model" / "ocr"
    rec_path = ocr_dir / "rec.onnx"
    rec_sha = _sha256_file(rec_path) if rec_path.is_file() else ""
    ppocr_v6 = rec_sha == PPOCR_V6_FILES["rec.onnx"]
    rec_mb = round(rec_path.stat().st_size / (1024 * 1024), 2) if rec_path.is_file() else 0.0

    def _size_mb(paths: list[Path]) -> float:
        return round(sum(p.stat().st_size for p in paths if p.is_file()) / (1024 * 1024), 2)

    shop_pair = engine._find_shop_files()
    digits_pair = engine._find_digits_files()
    vdir = engine.models_dir
    return {
        "models_dir": str(vdir),
        "shop_faces": {
            "ready": shop_pair is not None,
            "source": str(shop_pair[0].parent) if shop_pair else "",
            "size_mb": _size_mb(list(shop_pair)) if shop_pair else 0.0,
        },
        "field": {
            "ready": engine.field_ready,
            "size_mb": _size_mb([vdir / "field_model.onnx", vdir / "field_meta.json"]),
        },
        "equipment": {
            "ready": engine.equipment_ready,
            "gold_ready": (vdir / "item_gold.onnx").is_file(),
            "size_mb": _size_mb([vdir / "item_model.onnx", vdir / "item_meta.json", vdir / "item_gold.onnx"]),
        },
        "ocr_ai": {
            "digits_ready": digits_pair is not None,
            "ppocr_v6_small": ppocr_v6,
            "ocr_rec_mb": rec_mb,
        },
        "any_ready": bool(shop_pair or engine.field_ready or engine.equipment_ready or digits_pair),
    }


def _download_verified(url: str, dest: Path, expected_sha256: str, timeout: float = 60.0) -> int:
    """下载单个文件并按 SHA-256 校验后原子落盘。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and expected_sha256 and _sha256_file(dest) == expected_sha256:
        return int(dest.stat().st_size)
    req = urllib.request.Request(url, headers={"User-Agent": "StrongholdAI-VisionInstaller/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    got = hashlib.sha256(data).hexdigest()
    if expected_sha256 and got != expected_sha256:
        raise ValueError(f"SHA-256 校验失败：{dest.name}（期望 {expected_sha256[:12]}，实际 {got[:12]}）")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return len(data)


def install_vision_ai_pack(
    root_dir: Path,
    pack: str = "all",
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """按 SHA-256 校验安装视觉 AI 模型（优先复用本机已验证缓存，缺失时在线拉取）。"""
    root = Path(root_dir)
    vdir = root / "models" / "vision_ai"
    vdir.mkdir(parents=True, exist_ok=True)
    report = progress_cb or (lambda _msg: None)
    installed: list[str] = []

    want = {"shop_faces", "field", "equipment"} if pack == "all" else {pack}

    if "shop_faces" in want:
        report("正在校验商店卡面模型（shop_faces.onnx）...")
        local_src = (
            root.parent / "stronghold_rl_ai" / "runs" / "community_models" / "arkharness_shop_recognition_onnx"
        )
        for fname, sha in SHOP_FACES_FILES.items():
            dst = vdir / fname
            if dst.is_file() and _sha256_file(dst) == sha:
                continue
            cand = local_src / ("model/classify/shop_faces.onnx" if fname == "shop_faces.onnx" else fname)
            if cand.is_file() and _sha256_file(cand) == sha:
                shutil.copy2(cand, dst)
            else:
                _download_verified(SHOP_FACES_URL + fname, dst, sha)
        installed.append("shop_faces")

    if "field" in want:
        report("正在下载棋盘与整备区小人模型（field_model.onnx v10）...")
        for fname, (commit, sha) in FIELD_FILES.items():
            _download_verified(f"{ARK_FIELD_URL}{commit}/{fname}", vdir / fname, sha)
        installed.append("field")

    if "equipment" in want:
        report("正在下载装备栏识别模型（item_model.onnx + item_gold.onnx）...")
        for fname, (commit, sha) in EQUIP_FILES.items():
            _download_verified(f"{ARK_FIELD_URL}{commit}/{fname}", vdir / fname, sha)
        installed.append("equipment")

    if "ocr_ai" in want:
        report("正在校验升级 PP-OCRv6 small 轻量文字识别模型...")
        ocr_dir = root / "resource" / "base" / "model" / "ocr"
        backup_dir = root / "models" / "vision_ai" / "ocr_backup_before_v6"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for fname, sha in PPOCR_V6_FILES.items():
            target = ocr_dir / fname
            if target.is_file() and _sha256_file(target) != sha and not (backup_dir / fname).is_file():
                shutil.copy2(target, backup_dir / fname)
            _download_verified(PPOCR_V6_SMALL_URL + fname, target, sha)
        installed.append("ocr_ai")

    report("视觉 AI 模型校验完成")
    return {"ok": True, "installed": installed, "status": vision_ai_status(root)}
