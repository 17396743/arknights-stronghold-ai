"""Code-owned runtime profiles. A package can provide multiple selectable brains.

Keep this module independent of the web UI, SQLite, runtime DLLs and game data.
A downloaded manifest can supply weights, but cannot register a new native route.
"""
from __future__ import annotations

from dataclasses import dataclass


ALPHAARK_MODEL_ID = "alphaark"
ALPHAARK_STABLE_ID = "alphaark_stable"
ALPHAARK_BLOODWOLF_ID = "alphaark_bloodwolf"
ALPHAARK_DAMAZTIC_ID = "alphaark_damaztic"
UNIFIED_METAV3_ID = "unified_metav3"
UNIFIED_CARRY_ID = "unified_metav3_carry"
ALPHAARK_CARRY_V2_ID = "alphaark_carry_v2"
ALPHAARK_CARRY_V23_ID = "alphaark_carry_v23"
ALPHAARK_CARRY_V4_AMIYA_ID = "alphaark_carry_v4_amiya"
ALPHAARK_CARRY_V4_BONUS_ID = "alphaark_carry_v4_bonus"
METAV3_SPLIT_D2_ID = "metav3_split_d2"
RAIN_ID = "alphaark_rain_hs5"
ALPHAARK_V040_ID = "alphaark_v040"
ALPHAARK_COND_V031_ID = "alphaark_cond_v031"
SIRACUSA_V23_ID = "siracusa_v23"
VICTORIA_V1_ID = "victoria_v1"

# Keep the old IDs for reading historical manifests and replaying saved runs.
# New releases expose a single cross-mode set of economic profiles.
# Kept for loading old runs, manifests and compact 0.8.39 archives only.
DELISTED_040 = frozenset({
    ALPHAARK_BLOODWOLF_ID, ALPHAARK_CARRY_V2_ID, ALPHAARK_COND_V031_ID, UNIFIED_METAV3_ID,
})
ARCHIVED_NATIVE_IDS = DELISTED_040 | frozenset({
    ALPHAARK_MODEL_ID, ALPHAARK_STABLE_ID, UNIFIED_CARRY_ID,
    ALPHAARK_CARRY_V23_ID, ALPHAARK_CARRY_V4_AMIYA_ID, ALPHAARK_CARRY_V4_BONUS_ID,
})
# Both the standard attention runner and the conditional runner accept GenRS4.
# The specialised ops15 models need their matching faction features and placement heads.
LAYOUT_PROFILES = (METAV3_SPLIT_D2_ID, UNIFIED_METAV3_ID, ALPHAARK_CARRY_V2_ID,
                   RAIN_ID, ALPHAARK_COND_V031_ID)
UNIFIED_IDS = (UNIFIED_METAV3_ID, UNIFIED_CARRY_ID)
CARRY_V4_PREFERRED = {
    ALPHAARK_CARRY_V4_AMIYA_ID: ("band_amiya", "band_takecare"),
    ALPHAARK_CARRY_V4_BONUS_ID: ("band_bonus", "band_fund"),
    METAV3_SPLIT_D2_ID: ("band_bonus", "band_amiya"),
}
NATIVE_CARRY_IDS = (ALPHAARK_CARRY_V2_ID, ALPHAARK_CARRY_V23_ID, *CARRY_V4_PREFERRED)
COMMUNITY_NATIVE_IDS = (ALPHAARK_COND_V031_ID, SIRACUSA_V23_ID, VICTORIA_V1_ID)
# Legacy manifests for these two profiles used play_mode="solo".
LEGACY_SOLO_NATIVE_IDS = frozenset({SIRACUSA_V23_ID, VICTORIA_V1_ID})
COMMUNITY_NATIVE_PACK_MAP = {
    "jiyideshenke_alphaark_cond_v031": ALPHAARK_COND_V031_ID,
    "jayzili_siracusa_v23": SIRACUSA_V23_ID,
    "jayzili_victoria_v1": VICTORIA_V1_ID,
}
ALPHAARK_COMPAT_PACK_ID = "archettto_alphaark_v032"
COMMUNITY_DESCRIPTIONS = {
    ALPHAARK_COND_V031_ID: "社区通用条件经济模型（3000 条件单网络，econ-v0.3.1-cond）+ 原版摆位 v0.2.0 与评分 v0.1.0，支持单人与联机。",
    SIRACUSA_V23_ID: "叙拉古 V23 固定铃兰，支持单人与联机。完整版内置 gen3、told1 和 lead2，按回合和核心识别结果切换摆位。",
    VICTORIA_V1_ID: "社区维多利亚 V1 双网（变形者集群 + 单自选莫菲丝），支持单人与联机。原作者仅完成模拟器评测，实机运行请留意观察。",
}


@dataclass(frozen=True)
class FixedOpening:
    """Only explicit joint specializations belong here. A preference is not a constraint."""

    bond_id: str
    strategy_id: str


FIXED_OPENINGS = {
    SIRACUSA_V23_ID: FixedOpening("siracusaShip", "band_gain"),
    VICTORIA_V1_ID: FixedOpening("victoriaShip", "band_damaztic"),
}
COMMUNITY_NATIVE_PREFERRED = {key: (pair.strategy_id,) for key, pair in FIXED_OPENINGS.items()}


@dataclass(frozen=True)
class NativeProfile:
    id: str
    display_name: str
    order: int
    select_label: str = "选用"
    package: str = ""
    # Unlisted legacy IDs remain valid in saved configurations.
    listed: bool = True

    @property
    def selectable(self) -> bool:
        return self.listed and self.id not in ARCHIVED_NATIVE_IDS

    @property
    def package_id(self) -> str:
        return self.package or self.id


_PROFILES = (
    NativeProfile(ALPHAARK_MODEL_ID, "AlphaArk · 原版（单人/联机通用）", 0),
    NativeProfile(ALPHAARK_STABLE_ID, "AlphaArk · 原版低换位（单人/联机通用）", 1),
    NativeProfile(ALPHAARK_BLOODWOLF_ID, "AlphaArk · 血狼电表倒转版（单人/联机通用）", 2),
    NativeProfile(UNIFIED_METAV3_ID, "MetaV3 · 血狼版（上限）", 3),
    NativeProfile(UNIFIED_CARRY_ID, "MetaV3 · 兜底版（V6.1）", 3, "选兜底版", UNIFIED_METAV3_ID),
    NativeProfile(METAV3_SPLIT_D2_ID, "MetaV3-Split D2 · 复奏/阿米娅", 3),
    NativeProfile(ALPHAARK_CARRY_V2_ID, "AlphaArk · 原版999层兜底V2（终极模拟3倍波）", 4),
    NativeProfile(ALPHAARK_CARRY_V23_ID, "AlphaArk · 四策略兜底 V2.3 IT64（999 层）", 4),
    NativeProfile(ALPHAARK_CARRY_V4_AMIYA_ID, "AlphaArk V4 · 阿米娅特化 S62 IT64", 4),
    NativeProfile(ALPHAARK_CARRY_V4_BONUS_ID, "AlphaArk V4 · 复奏特化 S54 IT24", 4),
    NativeProfile(ALPHAARK_V040_ID, "AlphaArk · v0.4.0（经济与叠层摆位）", 0),
    NativeProfile(RAIN_ID, "AlphaArk · 幻雨之秋 · 高叠层 999（hs-iter5）", 5),
    NativeProfile(ALPHAARK_COND_V031_ID, "AlphaArk · 通用条件模型 v0.3.1-cond（单人/联机通用）", 5),
    NativeProfile(SIRACUSA_V23_ID, "Siracusa AI · 叙拉古 V23（铃兰）", 5),
    NativeProfile(VICTORIA_V1_ID, "Siracusa AI · 维多利亚 V1（变形者集群）", 5),
    NativeProfile(ALPHAARK_DAMAZTIC_ID, "AlphaArk · 血狼变形者集群专精版", 6, listed=False),
)
NATIVE_PROFILES = {p.id: p for p in _PROFILES}
# Extra policies are shipped as application code by a specific build. A model
# file, a downloaded manifest or a user-provided path cannot register one.
try:
    from ._bundled_policy import POLICIES as BUNDLED_POLICIES
except ModuleNotFoundError as exc:
    if exc.name != __package__ + "._bundled_policy":
        raise
    BUNDLED_POLICIES = {}
NATIVE_IDS = (*NATIVE_PROFILES, *BUNDLED_POLICIES)
UNIVERSAL_ALPHAARK_IDS = tuple(p.id for p in _PROFILES if p.selectable)
WEIGHT_COMPAT_IDS = frozenset(UNIVERSAL_ALPHAARK_IDS) | DELISTED_040
# A ban on the primary route must never select that same route as its fallback.
ROUTE_FALLBACK_IDS = tuple(key for key in UNIVERSAL_ALPHAARK_IDS if key != SIRACUSA_V23_ID)
# Catalog revision 1 also distributed these policies. Keep their files and
# history on upgrade, but never offer them through cached or saved selections.
RETIRED_PACKAGE_IDS = frozenset({
    "solo20_junge_tiny3", "solo20_tiny3_recruit", "solo20_tiny3_facing",
})


def native_intent(raw: object) -> bool:
    """Recognize malformed native IDs too, so they cannot fall through to ONNX."""
    for part in str(raw or "").strip().lower().replace("\\", "/").split("/"):
        if part.partition(":")[0] in NATIVE_IDS or part.removesuffix(".onnx") in NATIVE_IDS:
            return True
    return False


def reserved_onnx_name(name: str) -> bool:
    low = name.lower()
    return "alphaark" in low or "unified_metav3" in low or native_intent(low)


def package_profiles(key: str, adapter: str) -> list[dict[str, str]]:
    if adapter == "onnx":
        return [{"id": f"models/{key}.onnx", "label": "选用"}]
    if adapter == "alphaark":
        return [{"id": p.id, "label": p.select_label}
                for p in _PROFILES
                if p.selectable and p.package_id == key]
    return []
