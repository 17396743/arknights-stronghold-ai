"""开局简报盟约组选择与单人、联机智能自动路由。

核心职责：
  1. 维护 10 个核心盟约的官方 ID 与中文名称双向映射；
  2. 在 1/3 简报页根据「目标主盟约」或「智能自动路由（叙拉古 V23 优先 / 被禁无缝切备选）」
     给出确定性的盟约组索引、路由落点模型与推荐指挥官；
  3. 当用户强制指定的目标主盟约在两组简报中均被禁用时，返回阻塞告警防止盲开废局；
  4. 支持连续开局（auto_next）跨局重置路由状态，确保每局独立重新评估简报。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable

from .model_registry import (
    ALPHAARK_MODEL_ID,
    FIXED_OPENINGS,
    METAV3_SPLIT_D2_ID,
    SIRACUSA_V23_ID,
)

AUTO_ROUTE_ID = "auto_route"
SOLO20_MODEL_ID = "solo20"
VIRTUAL_ROUTE_IDS: frozenset[str] = frozenset({AUTO_ROUTE_ID, SOLO20_MODEL_ID})

# 官方 10 核心盟约（顺序与游戏/模型词表保持一致）
CORE_BONDS: tuple[tuple[str, str], ...] = (
    ("siracusaShip", "叙拉古"),
    ("yanShip", "炎"),
    ("ursusShip", "乌萨斯"),
    ("kjeragShip", "谢拉格"),
    ("victoriaShip", "维多利亚"),
    ("sargonShip", "萨尔贡"),
    ("lethaniaShip", "莱塔尼亚"),
    ("egirShip", "阿戈尔"),
    ("iberiaShip", "伊比利亚"),
    ("kazimierzShip", "卡西米尔"),
)
CORE_BOND_ID_TO_NAME: dict[str, str] = dict(CORE_BONDS)
CORE_BOND_NAME_TO_ID: dict[str, str] = {name: bid for bid, name in CORE_BONDS}
CORE_BOND_IDS: tuple[str, ...] = tuple(bid for bid, _ in CORE_BONDS)


def normalize_bond_key(raw: Any) -> str:
    """将盟约 ID 或中文名规范化为官方核心盟约 ID；无法识别时返回空串。"""
    text = str(raw or "").strip()
    if not text or text.lower() in ("auto", "none", "default"):
        return ""
    if text in CORE_BOND_ID_TO_NAME:
        return text
    if text in CORE_BOND_NAME_TO_ID:
        return CORE_BOND_NAME_TO_ID[text]
    low = text.lower()
    for bid, name in CORE_BONDS:
        if low == bid.lower() or text == name:
            return bid
    return ""


def bond_display_name(bond_id: str) -> str:
    bid = normalize_bond_key(bond_id)
    return CORE_BOND_ID_TO_NAME.get(bid, str(bond_id or ""))


def resolve_opening(model: str, target: str | None, strategy: str | None, *,
                    farm_badges: bool = False, enabled: Iterable[str] = ()) -> tuple[str, str]:
    """Validate both launcher entry points without turning an automatic pair into a manual lock."""
    bond = normalize_bond_key(target)
    sid = str(strategy or "").strip()
    fixed = FIXED_OPENINGS.get(model)
    if farm_badges and (fixed or model in VIRTUAL_ROUTE_IDS):
        raise ValueError("此模型按专属搭配开局，自动刷角标需要轮换策略，请先选通用模型")
    if not fixed:
        return bond, sid
    if enabled and fixed.strategy_id not in enabled:
        raise ValueError("旧设置中已停用该模型的固定策略，请在备选列表中重新启用或更换模型")
    if ((str(target or "").strip().lower() not in ("", "none", "default", "auto") and bond != fixed.bond_id)
            or (sid.lower() not in ("", "auto", "default") and sid != fixed.strategy_id)):
        from .strategy_catalog import STRATEGY_LABELS
        raise ValueError(f"所选模型固定使用「{bond_display_name(fixed.bond_id)}」"
                         f"和「{STRATEGY_LABELS.get(fixed.strategy_id, fixed.strategy_id)}」，请重新选择模型")
    return fixed.bond_id, fixed.strategy_id


@dataclass(frozen=True)
class BriefingDecision:
    """1/3 简报盟约组决策结果。"""

    group_idx: int
    selected_bond: str
    kept_bonds: tuple[str, ...]
    disabled_bonds: tuple[str, ...]
    routed_model: str
    routed_strategy: str
    reason: str
    blocked: bool = False
    block_message: str = ""


def _normalize_group(group: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for item in group or ():
        bid = normalize_bond_key(item)
        if bid:
            out.add(bid)
    return out


def choose_briefing_group(
    groups: tuple[Iterable[str], Iterable[str]] | list[Iterable[str]],
    *,
    target_bond: str = "",
    auto_route: bool = False,
    siracusa_available: bool = False,
    fallback_model: str = METAV3_SPLIT_D2_ID,
    fallback_strategy: str = "band_bonus",
    highlighted_idx: int = 0,
    avoid_bonds: Iterable[str] = (),
    require_target_bond: bool = False,
    fixed_model: str = "",
) -> BriefingDecision:
    """根据两组简报保留盟约、自动路由偏好与目标主盟约做出确定性选择。"""
    if len(groups) < 2:
        raise ValueError("简报选组需要提供两组盟约集合")
    g0 = _normalize_group(groups[0])
    g1 = _normalize_group(groups[1])
    norm_groups = (g0, g1)
    hi = 1 if highlighted_idx == 1 else 0
    avoid_set = _normalize_group(avoid_bonds)
    fixed = FIXED_OPENINGS.get(fixed_model)
    req_bond = fixed.bond_id if fixed else normalize_bond_key(target_bond)
    fb_model = str(fallback_model or ALPHAARK_MODEL_ID).strip() or ALPHAARK_MODEL_ID
    fb_strat = str(fallback_strategy or "band_bonus").strip() or "band_bonus"

    def _result(idx: int, *, selected_bond: str, model: str, strategy: str, reason: str) -> BriefingDecision:
        kept = tuple(sorted(norm_groups[idx]))
        disabled = tuple(sorted(set(CORE_BOND_IDS) - norm_groups[idx]))
        return BriefingDecision(
            group_idx=idx,
            selected_bond=selected_bond,
            kept_bonds=kept,
            disabled_bonds=disabled,
            routed_model=model,
            routed_strategy=strategy,
            reason=reason,
        )

    # 1) 智能自动路由：叙拉古可用且本地装有 Siracusa V23 时优先选含叙拉古的组
    if auto_route:
        primary = FIXED_OPENINGS[SIRACUSA_V23_ID]
        if siracusa_available and primary.bond_id not in avoid_set:
            sir_hits = [i for i in (hi, 1 - hi) if primary.bond_id in norm_groups[i]]
            if sir_hits:
                idx = sir_hits[0]
                return _result(
                    idx,
                    selected_bond=primary.bond_id,
                    model=SIRACUSA_V23_ID,
                    strategy=primary.strategy_id,
                    reason=f"自动路由命中第 {idx + 1} 组保留「叙拉古」→ 切换 Siracusa V23 + 铃兰",
                )
        # A specialist fallback needs its own faction and commander, just like the primary.
        if fb_model in FIXED_OPENINGS:
            return choose_briefing_group(
                norm_groups, highlighted_idx=hi, avoid_bonds=avoid_set, fixed_model=fb_model,
            )
        best_idx = min((hi, 1 - hi), key=lambda i: (len(norm_groups[i] & avoid_set), 0 if i == hi else 1))
        why = "本局两组均禁用「叙拉古」" if siracusa_available else "本机未安装 Siracusa V23"
        if primary.bond_id in avoid_set:
            why = "已设置避开叙拉古"
        return _result(
            best_idx,
            selected_bond="",
            model=fb_model,
            strategy=fb_strat,
            reason=f"自动路由降级（{why}）→ 选第 {best_idx + 1} 组，切换 {fb_model} + {fb_strat}",
        )

    # 2) 指定目标主盟约（通用模型或 Solo20 专属权重）
    if req_bond:
        avoided = bool(fixed and req_bond in avoid_set)
        hits = [i for i in (hi, 1 - hi) if req_bond in norm_groups[i] and not avoided]
        if hits:
            idx = hits[0]
            return _result(
                idx,
                selected_bond=req_bond,
                model=fixed_model,
                strategy=fixed.strategy_id if fixed else "",
                reason=f"第 {idx + 1} 组保留目标主盟约「{bond_display_name(req_bond)}」",
            )
        if fixed or require_target_bond:
            bname = bond_display_name(req_bond)
            why = f"已设置避开目标主盟约「{bname}」" if avoided else f"本局两组简报均已禁用目标主盟约「{bname}」"
            return BriefingDecision(
                group_idx=hi,
                selected_bond=req_bond,
                kept_bonds=tuple(sorted(norm_groups[hi])),
                disabled_bonds=tuple(sorted(set(CORE_BOND_IDS) - norm_groups[hi])),
                routed_model="",
                routed_strategy="",
                reason=why,
                blocked=True,
                block_message=f"{why}，已暂停以避免盲开废局。",
            )

    # 3) 默认：按避开阵营最少优先（平票保留当前高亮组）
    best_idx = min((hi, 1 - hi), key=lambda i: (len(norm_groups[i] & avoid_set), 0 if i == hi else 1))
    return _result(
        best_idx,
        selected_bond=req_bond,
        model="",
        strategy="",
        reason=f"按常规策略选择第 {best_idx + 1} 组盟约",
    )


class MatchModelRouter:
    """管理单局维度（跨回合保持、跨局自动重置）的模型与简报路由状态。"""

    def __init__(
        self,
        *,
        configured_model: str = "",
        fallback_model: str = METAV3_SPLIT_D2_ID,
        fallback_strategy: str = "band_bonus",
        target_bond: str = "",
        siracusa_available: bool = False,
    ) -> None:
        self.configured_model = str(configured_model or "").strip()
        self.fallback_model = str(fallback_model or ALPHAARK_MODEL_ID).strip() or ALPHAARK_MODEL_ID
        fallback = FIXED_OPENINGS.get(self.fallback_model)
        self.fallback_strategy = (fallback.strategy_id if fallback else
                                  str(fallback_strategy or "band_bonus").strip() or "band_bonus")
        self.fixed = FIXED_OPENINGS.get(self.configured_model)
        self.target_bond = self.fixed.bond_id if self.fixed else normalize_bond_key(target_bond)
        self.siracusa_available = bool(siracusa_available)
        self.resolved_model: str = ""
        self.resolved_strategy: str = ""
        self.resolved_bond: str = ""
        self.route_reason: str = ""
        self.briefing_resolved: bool = False

    @property
    def is_auto_route(self) -> bool:
        return self.configured_model == AUTO_ROUTE_ID

    def reset_for_next_match(self) -> None:
        self.resolved_model = ""
        self.resolved_strategy = ""
        self.resolved_bond = ""
        self.route_reason = ""
        self.briefing_resolved = False

    def preview_briefing(
        self,
        groups: tuple[Iterable[str], Iterable[str]] | list[Iterable[str]],
        *,
        highlighted_idx: int = 0,
        avoid_bonds: Iterable[str] = (),
        require_target_bond: bool = False,
    ) -> BriefingDecision:
        dec = choose_briefing_group(
            groups,
            target_bond=self.target_bond,
            auto_route=self.is_auto_route,
            siracusa_available=self.siracusa_available,
            fallback_model=self.fallback_model,
            fallback_strategy=self.fallback_strategy,
            highlighted_idx=highlighted_idx,
            avoid_bonds=avoid_bonds,
            require_target_bond=require_target_bond,
            fixed_model=self.configured_model if self.fixed else "",
        )
        # Direct selections keep their own runner. Only a route change starts a new one.
        return replace(dec, routed_model="") if self.fixed else dec

    def commit_briefing(self, dec: BriefingDecision) -> None:
        if dec.blocked:
            raise ValueError(dec.block_message)
        self.briefing_resolved = True
        self.resolved_model = dec.routed_model
        self.resolved_strategy = dec.routed_strategy
        self.resolved_bond = dec.selected_bond
        self.route_reason = dec.reason

    def resolve_from_briefing(self, groups, **kwargs) -> BriefingDecision:
        dec = self.preview_briefing(groups, **kwargs)
        if not dec.blocked:
            self.commit_briefing(dec)
        return dec

    def preview_coop_route(self, banned: Iterable[str], *, confirmed: bool = False,
                           avoid_bonds: Iterable[str] = ()) -> tuple[str, str, str]:
        """联机不操作单人简报。只有完整的禁用表才能证明叙拉古可用。"""
        if self.briefing_resolved:
            return self.resolved_model or self.fallback_model, self.resolved_strategy, self.route_reason
        raw = set(banned)
        disabled = _normalize_group(raw)
        complete = len(disabled) == len(raw) and (confirmed or len(disabled) == 5)
        primary = FIXED_OPENINGS[SIRACUSA_V23_ID]
        excluded = disabled | _normalize_group(avoid_bonds)
        if self.siracusa_available and complete and primary.bond_id not in excluded:
            return SIRACUSA_V23_ID, primary.strategy_id, "联机已确认叙拉古可用，优先 V23 和铃兰"
        fallback = FIXED_OPENINGS.get(self.fallback_model)
        if fallback and not complete and fallback.bond_id not in excluded:
            return "", "", "尚未核实备选阵营是否可用，等待完整禁用表"
        why = "叙拉古已禁用或避开" if primary.bond_id in excluded else "未确认叙拉古可用"
        return self.fallback_model, self.fallback_strategy, f"联机{why}，使用 {self.fallback_model}"

    def commit_coop_route(self, route: tuple[str, str, str]) -> None:
        if self.is_auto_route and not self.briefing_resolved and route[0]:
            self.resolved_model, self.resolved_strategy, self.route_reason = route
            fixed = FIXED_OPENINGS.get(self.resolved_model)
            self.resolved_bond = fixed.bond_id if fixed else ""
            self.briefing_resolved = True

    def effective_model(self) -> str:
        """返回本局生效模型：自动路由未经过简报时直接回退备选模型。"""
        if self.resolved_model:
            return self.resolved_model
        if not self.is_auto_route:
            return self.configured_model
        self.resolved_model = self.fallback_model
        self.resolved_strategy = self.fallback_strategy
        fixed = FIXED_OPENINGS.get(self.fallback_model)
        self.resolved_bond = fixed.bond_id if fixed else ""
        self.route_reason = f"未经过 1/3 简报，自动路由默认回退至 {self.fallback_model}"
        return self.resolved_model

    def snapshot(self) -> dict[str, Any]:
        resolved = self.briefing_resolved or bool(self.resolved_model)
        bond = self.resolved_bond if resolved else self.target_bond
        strategy = self.fixed.strategy_id if self.fixed and not resolved else self.resolved_strategy
        return {
            "configured_model": self.configured_model,
            "is_auto_route": self.is_auto_route,
            "active_route_model": self.resolved_model or (self.fallback_model if self.is_auto_route else self.configured_model),
            "active_route_strategy": strategy,
            "target_bond": bond,
            "target_bond_name": bond_display_name(bond),
            "route_reason": self.route_reason,
        }
