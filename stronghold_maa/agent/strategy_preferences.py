"""开局推荐以策略 ID 为准，前端和实机共用。"""
from pathlib import Path

from agent.coop_support import (
    COOP_ALPHAARK_DEFAULT_FALLBACKS,
    COOP_BLOODWOLF_DEFAULT_FALLBACKS,
    COOP_ONNX_DEFAULT_FALLBACKS,
)
from agent.launch_policy import EXTRA_ACTIVE_STRATEGIES
from .strategy_catalog import STRATEGY_LABELS
from env import V5_PASSIVE_STRATEGIES

# 基于单一策略权威目录覆盖全部 61 官方策略（补齐 band_jesica，band_bond/band_pepe 对齐官方名）
LABELS: dict[str, str] = dict(STRATEGY_LABELS)
for _sid, _label, *_ in V5_PASSIVE_STRATEGIES:
    LABELS.setdefault(_sid, _label)
for _sid, _info in EXTRA_ACTIVE_STRATEGIES.items():
    LABELS.setdefault(_sid, _info[0])

# 三种有主动策略优先规则的阵营。在没有该选项时仍按对应模型的推荐排序。
FIRST_CHOICE = {"炎": "band_closeout", "谢拉格": "band_kjerag2", "阿戈尔": "band_clementia"}
RULE_PREFERENCES = {
    "": ("band_amedic", "band_ioleta", "band_sarkazb", "band_amiya", "band_weakness", "band_pith"),
    "炎": ("band_closeout", "band_amedic", "band_pith", "band_ioleta", "band_amiya", "band_weakness", "band_sarkazb", "band_cannot"),
    "谢拉格": ("band_kjerag2", "band_amiya", "band_weakness", "band_ioleta", "band_bonus", "band_amedic", "band_cannot"),
    "阿戈尔": ("band_clementia", "band_amiya", "band_weakness", "band_ioleta", "band_amedic", "band_pith", "band_cannot"),
    "乌萨斯": ("band_amedic", "band_weakness", "band_amiya", "band_ioleta", "band_pith", "band_bonus", "band_cannot"),
    "萨尔贡": ("band_sargon", "band_amiya", "band_weakness", "band_ioleta", "band_siracusa", "band_amedic"),
    "莱塔尼亚": ("band_weakness", "band_bonus", "band_amiya", "band_ioleta", "band_kjerag", "band_amedic"),
    "卡西米尔": ("band_amiya", "band_siracusa", "band_mlynar", "band_sargon", "band_sarkazb", "band_amedic"),
    "伊比利亚": ("band_amiya", "band_weakness", "band_ioleta", "band_amedic", "band_bonus", "band_cannot"),
    "维多利亚": ("band_victoria", "band_amiya", "band_weakness", "band_ioleta", "band_amedic", "band_bonus"),
    "叙拉古": ("band_siracusa", "band_amiya", "band_weakness", "band_ioleta", "band_sargon", "band_amedic"),
}

# 通用最新 ONNX 模型开局策略偏好表（旧十阵营联机模型与单人阵营专精已移除展示，磁盘权重保留）
MODEL_PREFERENCES = {
    "solo20_junge_tiny3.onnx": (),
    "solo20_tiny3_recruit.onnx": (),
    "solo20_tiny3_facing.onnx": (),
}


def strategy_labels(strategy_ids: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    return tuple(LABELS.get(sid, sid) for sid in strategy_ids)


def model_labels(filename: str) -> tuple[str, ...]:
    return tuple(LABELS.get(sid, sid) for sid in MODEL_PREFERENCES.get(filename, ()))


def opening_preferences(model_path: str, faction: str | None, banned: set[str]) -> tuple[str, ...]:
    if faction and faction in banned:
        return RULE_PREFERENCES[""]
    ids = MODEL_PREFERENCES.get(Path(model_path).name.lower(), RULE_PREFERENCES.get(faction or "", RULE_PREFERENCES[""]))
    first = FIRST_CHOICE.get(faction or "")
    return tuple(dict.fromkeys((first, *ids))) if first else ids
