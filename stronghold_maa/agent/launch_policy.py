"""Launch settings shared by CLI, workbench and controllers, without policy sessions."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .decision import ASSISTED, decision_mode as resolve_decision_mode
from .model_registry import NATIVE_IDS
from .model_router import VIRTUAL_ROUTE_IDS

_ROOT = Path(__file__).resolve().parents[1]
_RL_DIR = _ROOT.parent / "stronghold_rl_ai"

ASTRA_LABEL = "gpt6.3Astra规则脚本"
NANA_LABEL = "奈奈纯规则脚本"
RULE_BRAIN_MODES = ("rule", "astra", "nana")
RULE_MODEL_PREFIXES = tuple(f"{mode}:" for mode in RULE_BRAIN_MODES)

EXTRA_ACTIVE_STRATEGIES: dict[str, tuple[str, int, str | None, bool, bool]] = {
    "band_closeout": ("打包速递(拜松)", 23, "炎", True, False),
    "band_kjerag2": ("不融信念(耶拉)", 23, "谢拉格", True, True),
    "band_clementia": ("崇高牺牲(克莱门莎)", 26, "阿戈尔", False, True),
}

# 阵营绝活专精 ONNX 命名映射（保留既有 5 阵营兼容 M4 更新 MODEL_DISPLAY_CATALOG 前的校验）
SPECIALIST_MODEL_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("乌萨斯", ("ursus_v7_grid.onnx", "ursus_dream6.onnx", "ursus.onnx", "乌萨斯.onnx")),
    ("萨尔贡", ("sargon_v7_grid.onnx", "萨尔贡.onnx")),
    ("卡西米尔", ("kazimierz_v7_grid.onnx", "卡西米尔.onnx")),
    ("谢拉格", ("kjerag_v7_grid.onnx", "谢拉格.onnx")),
    ("莱塔尼亚", ("leithanien_v7_grid.onnx", "莱塔尼亚.onnx")),
)

# 2.8.01 全十阵营 V7 专精模型路由表（优先 *_v7_2801.onnx，再回退 *_v7_grid.onnx 与历史命名）
EXTENDED_SPECIALIST_MODEL_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("乌萨斯", ("ursus_v7_2801.onnx", "ursus_v7_grid.onnx", "ursus_dream6.onnx", "ursus.onnx", "乌萨斯.onnx")),
    ("萨尔贡", ("sargon_v7_2801.onnx", "sargon_v7_grid.onnx", "sargon.onnx", "萨尔贡.onnx")),
    ("卡西米尔", ("kazimierz_v7_2801.onnx", "kazimierz_v7_grid.onnx", "kazimierz.onnx", "卡西米尔.onnx")),
    ("谢拉格", ("kjerag_v7_2801.onnx", "kjerag_v7_grid.onnx", "kjerag.onnx", "谢拉格.onnx")),
    ("莱塔尼亚", ("leithanien_v7_2801.onnx", "leithanien_v7_grid.onnx", "leithanien.onnx", "莱塔尼亚.onnx")),
    ("炎", ("yan_v7_2801.onnx", "yan_v7_grid.onnx", "yan.onnx", "炎.onnx")),
    ("伊比利亚", ("iberia_v7_2801.onnx", "iberia_v7_grid.onnx", "iberia.onnx", "伊比利亚.onnx")),
    ("阿戈尔", ("aegir_v7_2801.onnx", "aegir_v7_grid.onnx", "aegir.onnx", "阿戈尔.onnx")),
    ("维多利亚", ("victoria_v7_2801.onnx", "victoria_v7_grid.onnx", "victoria.onnx", "维多利亚.onnx")),
    ("叙拉古", ("siracusa_v7_2801.onnx", "siracusa_v7_grid.onnx", "siracusa.onnx", "叙拉古.onnx")),
)

_MODEL_FACTION_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("乌萨斯", ("ursus", "乌萨斯")),
    ("萨尔贡", ("sargon", "萨尔贡")),
    ("卡西米尔", ("kazimierz", "卡西米尔")),
    ("谢拉格", ("kjerag", "谢拉格")),
    ("莱塔尼亚", ("leithanien", "莱塔尼亚")),
    ("炎", ("yan", "炎")),
    ("伊比利亚", ("iberia", "伊比利亚")),
    ("阿戈尔", ("aegir", "阿戈尔")),
    ("维多利亚", ("victoria", "维多利亚")),
    ("叙拉古", ("siracusa", "叙拉古")),
)


def resolve_data_dir() -> Path:
    for cand in (_ROOT / "data", _RL_DIR / "data"):
        if (cand / "garrison_maps.json").is_file() and (cand / "operators.json").is_file():
            return cand
    raise FileNotFoundError("未找到卫戍协议 data/ 数据目录（需要 garrison_maps.json / operators.json 等）")


DEFAULT_AVOID_COVENANTS: frozenset[str] = frozenset()


def parse_pivot_model_mode(raw: str | Path | None) -> str | None:
    """解析动态转型接力虚拟模型标识（兼容 Path、models/pivot_*、大小写、空白与绝对路径）。"""
    if raw is None:
        return None
    txt = str(raw).strip().replace("\\", "/").rstrip("/")
    if not txt or "\x00" in txt:
        return None
    last = txt.rsplit("/", 1)[-1].strip().lower()
    if last == "pivot_coop":
        return "coop"
    if last == "pivot_solo":
        return "solo"
    return None


def route_decision_mode(brain: str, model_path: str, requested: Any = None) -> str:
    """Only ordinary ONNX models have a selectable decision mode."""
    if brain != "onnx" or model_path in NATIVE_IDS or model_path in VIRTUAL_ROUTE_IDS:
        return ASSISTED
    return resolve_decision_mode(requested, pivot=parse_pivot_model_mode(model_path) is not None)


def normalize_brain_mode(mode: Any) -> str:
    raw = str(mode or "onnx").strip().lower()
    if raw == "teacher":
        return "rule"
    if raw == "mcp":
        return "mcp"
    return raw if raw in RULE_BRAIN_MODES else "onnx"


def infer_model_focus_faction(model_path: str, focus_faction: str | None = None) -> str | None:
    if focus_faction:
        txt = str(focus_faction).strip()
        if txt and txt.lower() not in ("auto", "general", "none"):
            return txt
    raw_mp = str(model_path or "").strip()
    if raw_mp.lower().startswith(RULE_MODEL_PREFIXES):
        sub = raw_mp.split(":", 1)[1].strip()
        if sub and sub.lower() not in ("auto", "general", "none"):
            return sub
        return None
    m_name = Path(raw_mp).name.lower()
    for faction, aliases in _MODEL_FACTION_ALIASES:
        if any(tok in m_name for tok in aliases):
            return faction
    for faction, filenames in EXTENDED_SPECIALIST_MODEL_CANDIDATES:
        if faction in m_name or any(Path(fn).stem.lower() in m_name for fn in filenames):
            return faction
    return None
