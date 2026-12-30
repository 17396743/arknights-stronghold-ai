"""点击型指令的施放条件，以及本局点击和滑动共用的次数、冷却与防重记录。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Any


from .model_catalog import shared_data
from .strategy_skills import SKILLS

GRANT_NO_TARGET_BANDS = (
    "band_rich", "band_closeout", "band_kazimier", "band_ursus", "band_egir", "band_lethania",
)
CLICK_NO_TARGET_LABELS = {sid: s.commander for sid, s in SKILLS.items() if s.interaction == "click"}
CLICK_NO_TARGET_BANDS = tuple(CLICK_NO_TARGET_LABELS)

# 各商店本数对应的物理总槽位数（干员槽 + 装备槽）
SHOP_TOTAL_SLOTS_BY_LEVEL: dict[int, int] = {
    1: 3,
    2: 4,
    3: 4,
    4: 5,
    5: 6,
    6: 6,
}

# 模型未安装时仍可从手势表计算费用和次数。只有以下几种费用在局内变化。
_COST_EFFECTS = {
    "band_closeout": ("skill_cost_round_grow_reset_on_use", 1),
    "band_kazimier": ("skill_cost_round_grow_reset_on_use", 2),
    "band_ursus": ("skill_cost_reduce_on_buy_bond", 1),
    "band_lethania": ("skill_cost_grow_per_use", 1),
}


@lru_cache(maxsize=4)
def load_no_target_specs(bands_json_path: str = "") -> dict[str, dict[str, Any]]:
    """从任一已安装模型读取同版本的费用规则，手势和允许的指令编号由注册表限定。"""
    specs = {}
    for bid in CLICK_NO_TARGET_BANDS:
        skill = SKILLS[bid]
        key, delta = _COST_EFFECTS.get(bid, ("", 0))
        specs[bid] = dict(name=skill.commander, cost=skill.cost, availType=skill.availability,
                          availCount=skill.count, buffs=[{"key": key, "bb": {"delta": delta}}] if key else [])
    root = Path(__file__).resolve().parents[1]
    cand_paths = [Path(bands_json_path)] if bands_json_path else []
    cand_paths.append(shared_data(root / "models", "bands.json") / "bands.json")
    for path in cand_paths:
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        for bid in CLICK_NO_TARGET_BANDS:
            entry = raw.get(bid)
            if not isinstance(entry, dict):
                continue
            skills = [
                s for s in (entry.get("skills") or ())
                if isinstance(s, dict) and s.get("type") == "ACTIVE" and s.get("targetType") == "NO_TARGET"
                and s.get("effectId") in SKILLS[bid].command_ids
            ]
            if not skills:
                continue
            primary = skills[0]
            max_take = 0
            for sk in skills:
                for bf in sk.get("buffs") or ():
                    if isinstance(bf, dict) and bf.get("key") == "skill_take_shop_char":
                        cnt = int((bf.get("bb") or {}).get("count") or 0)
                        max_take = max(max_take, cnt)
            specs[bid] = {
                "name": str(entry.get("name") or CLICK_NO_TARGET_LABELS.get(bid, bid)),
                "availType": str(primary.get("availType") or "ROUND_RESET"),
                "availCount": int(primary.get("availCount") or 0),
                "cost": int(primary.get("cost") or 0),
                "buffs": list(primary.get("buffs") or ()),
                **({"max_take_count": max_take} if max_take > 0 else {}),
            }
        break
    return specs


@dataclass
class NoTargetSkillTracker:
    """跨回合追踪本局主动技，切换随机指令时不继承另一指令的次数。"""

    round_token: Any = None
    round_uses: int = 0
    round_attempts: int = 0
    last_used_round: int | None = None
    total_uses: int = 0
    skipped_round: Any = None
    command_discount: int = 0
    command_swapped: bool = False
    last_packet_left: int | None = None
    last_observation: tuple | None = None
    strategy_id: str = ""
    acted_tiles: tuple[tuple[int, int], ...] = ()
    treasures: tuple[tuple[int, int], ...] = ()

    def reset(self) -> None:
        self.__init__()

    def bind(self, sid: str) -> None:
        if self.strategy_id and self.strategy_id != sid:
            self.reset()
        self.strategy_id = sid

    def sync_round(self, round_token: Any) -> None:
        if self.round_token != round_token:
            self.round_token = round_token
            self.round_uses = 0
            self.round_attempts = 0
            self.last_packet_left = None
            self.last_observation = None
            self.acted_tiles = ()
            if self.skipped_round != round_token:
                self.skipped_round = None

    def record_attempt(self, round_token: Any, *, packet_left: int | None = None,
                       observation: tuple | None = None) -> None:
        self.sync_round(round_token)
        self.round_attempts += 1
        self.last_packet_left = packet_left
        self.last_observation = observation

    def record_success(self, round_token: Any, round_num: int | None) -> None:
        self.sync_round(round_token)
        self.round_uses += 1
        self.total_uses += 1
        if round_num is not None:
            self.last_used_round = int(round_num)
        self.command_discount = 0

    def drag_available(self, skill, rnd: int, command_id: str, left: int | None) -> bool:
        if (self.command_swapped or self.skipped_round == self.round_token or rnd < skill.first_round
                or self.round_attempts >= skill.charges(rnd, command_id)
                or (left is not None and left <= 0)
                or (self.last_packet_left is not None and (left is None or left >= self.last_packet_left))):
            return False
        if skill.availability == "ALL_LIMIT" and self.total_uses >= skill.count:
            return False
        if skill.availability == "COOLDOWN" and self.last_used_round is not None:
            return rnd - self.last_used_round >= skill.count
        return True

    def mark_skipped(self, round_token: Any) -> None:
        self.sync_round(round_token)
        self.skipped_round = round_token

    def add_bond_discount(self, delta: int = 1) -> None:
        if delta > 0:
            self.command_discount += int(delta)


def record_ursus_purchase(owner, brain, name: str) -> None:
    """仅在成交入账时累计乌萨斯折扣，识图与抓包切换后沿用同一份记录。"""
    if getattr(owner, "match_strategy_id", None) != "band_ursus" or not name:
        return
    env = getattr(brain, "env", None)
    catalog = getattr(env, "catalog", None)
    op = getattr(catalog, "operators", {}).get(name)
    if not op or "乌萨斯" not in op.core_covenants:
        return
    tracker = getattr(owner, "_no_target_skill_tracker", None)
    if not isinstance(tracker, NoTargetSkillTracker):
        tracker = owner._no_target_skill_tracker = NoTargetSkillTracker()
    tracker.bind("band_ursus")
    tracker.add_bond_discount()


@dataclass(frozen=True)
class NoTargetSkillDecision:
    should_use: bool
    band_id: str
    band_name: str
    cost: int
    reason: str
    expected_grants: int = 0
    refreshes_shop: bool = False


def compute_effective_cost(
    spec: dict[str, Any],
    *,
    round_num: int,
    tracker: NoTargetSkillTracker,
    packet_cost: int | None = None,
) -> int:
    """计算当前无目标主动技的实际费用（抓包下发费用优先，否则按官方递减规则推算）。"""
    if packet_cost is not None and packet_cost >= 0:
        return int(packet_cost)
    cost = int(spec.get("cost") or 0)
    for bf in spec.get("buffs") or ():
        if not isinstance(bf, dict):
            continue
        key = bf.get("key")
        bb = bf.get("bb") or {}
        if key == "skill_cost_round_grow_reset_on_use":
            delta = int(bb.get("delta") or 1)
            base_round = tracker.last_used_round if tracker.last_used_round is not None else 1
            cost = max(0, cost - max(0, round_num - base_round) * delta)
        elif key == "skill_cost_grow_per_use":
            cost += max(0, tracker.total_uses) * int(bb.get("count") or bb.get("delta") or 1)
        elif key == "skill_cost_reduce_on_buy_bond":
            delta = int(bb.get("delta") or 1)
            cost = max(0, cost - max(0, tracker.command_discount) * delta)
    return max(0, cost)


def paid_refresh_requested(st, kind: str, ledger=None, packet=None) -> bool:
    """与 AlphaArk 的 refresh 选择一致。任一来源显示免费次数或零价都保留普通刷新。"""
    if kind != "refresh" or (ledger or {}).get("free") or getattr(st, "frozen", False):
        return False
    for view in (st, packet):
        if view is None:
            continue
        cost = getattr(view, "refresh_cost", None)
        if getattr(view, "free_refreshes", 0) or (cost is not None and (type(cost) is not int or cost <= 0)):
            return False
    return True


def evaluate_no_target_command(
    band_id: str,
    *,
    round_num: int | None,
    round_token: Any,
    funds: int | None,
    shop_level: int | None,
    shop_cards: dict[int, Any] | None,
    hand_free: int,
    board_count: int,
    tracker: NoTargetSkillTracker,
    hud_ready: bool | None = None,
    packet_left: int | None = None,
    packet_cost: int | None = None,
    in_promo_pick: bool = False,
    level_preview: bool = False,
    want_refresh: bool = False,
    paid_refresh: bool = False,
    command_id: str = "",
    specs: dict[str, dict[str, Any]] | None = None,
) -> NoTargetSkillDecision:
    """评估当前局面是否应点击施放无目标指挥官主动技，并给出透明判定依据。"""
    bid = str(band_id or "").strip()
    label = CLICK_NO_TARGET_LABELS.get(bid, bid or "未知策略")
    if bid not in CLICK_NO_TARGET_BANDS:
        return NoTargetSkillDecision(False, bid, label, 0, "非无目标点击型主动指令")

    skill = SKILLS[bid]
    if command_id and command_id not in skill.command_ids:
        return NoTargetSkillDecision(False, bid, label, 0, "当前指令未解锁或编号不匹配")
    tracker.bind(bid)
    tracker.sync_round(round_token)
    if tracker.command_swapped:
        return NoTargetSkillDecision(False, bid, label, 0, "本局指令已被替换")
    if tracker.skipped_round == round_token:
        return NoTargetSkillDecision(False, bid, label, 0, "本回合已跳过主动指令")
    if tracker.round_attempts >= max(2, skill.charges(round_num or 0, command_id)):
        return NoTargetSkillDecision(False, bid, label, 0, "本回合主动指令尝试已达上限")
    if in_promo_pick or level_preview:
        return NoTargetSkillDecision(False, bid, label, 0, "奖励选择或升本预览期间暂不施放")
    if round_num is None or round_num < 1:
        return NoTargetSkillDecision(False, bid, label, 0, "回合号未就绪")

    if round_num < skill.first_round or (skill.shop_level > 1 and (shop_level or 0) < skill.shop_level):
        return NoTargetSkillDecision(False, bid, label, 0, "尚未达到指令解锁条件")
    if bid == "band_protect":
        return NoTargetSkillDecision(False, bid, label, 0, "联机献身护卫会扣除生命，留给玩家决定")

    table = specs if specs is not None else load_no_target_specs()
    spec = table.get(bid)
    if not spec:
        return NoTargetSkillDecision(False, bid, label, 0, "缺少指令规则配置")
    label = str(spec.get("name") or label)

    # 点击后的旧包可能仍显示有次数。包和本地冷却均允许时才可再点。
    if tracker.last_packet_left is not None and (packet_left is None or packet_left >= tracker.last_packet_left):
        return NoTargetSkillDecision(False, bid, label, 0, "等待主动指令剩余次数更新")
    if packet_left is not None and packet_left <= 0:
        return NoTargetSkillDecision(False, bid, label, 0, "抓包显示本回合剩余次数为 0")
    avail_type = str(spec.get("availType") or "ROUND_RESET")
    avail_limit = int(spec.get("availCount") or 0)
    if avail_type == "ROUND_RESET":
        if avail_limit > 0 and tracker.round_uses >= avail_limit:
            return NoTargetSkillDecision(False, bid, label, 0, f"本回合次数已用尽 ({tracker.round_uses}/{avail_limit})")
    elif avail_type == "COOLDOWN":
        if tracker.last_used_round == round_num:
            return NoTargetSkillDecision(False, bid, label, 0, "冷却中（本回合已施放）")
    elif avail_type == "ALL_LIMIT":
        if avail_limit > 0 and tracker.total_uses >= avail_limit:
            return NoTargetSkillDecision(False, bid, label, 0, f"全局次数已用尽 ({tracker.total_uses}/{avail_limit})")
    elif avail_type != "DEFAULT" or avail_limit != 0:
        return NoTargetSkillDecision(False, bid, label, 0, f"暂不支持的冷却类型 {avail_type}")
    if packet_left is None:
        if hud_ready is not True:
            return NoTargetSkillDecision(False, bid, label, 0, "右上角主动技图标未高亮就绪")

    # 2) 费用校验
    cost = compute_effective_cost(spec, round_num=round_num, tracker=tracker, packet_cost=packet_cost)
    if funds is None or funds < cost:
        return NoTargetSkillDecision(False, bid, label, cost, f"资金不足（需 {cost} 金，当前 {funds}）")

    # 3) 商店状态统计
    cards = shop_cards or {}
    unbought_ops = 0
    unbought_items = 0
    known_slots = 0
    for slot_val in cards.values():
        if slot_val is None:
            continue
        # Live ShopSlotReading uses bought. Older replay rows use sold.
        if getattr(slot_val, "uncertain", False):
            continue
        if getattr(slot_val, "bought", False) or getattr(slot_val, "sold", False):
            known_slots += 1
            continue
        kind = str(getattr(slot_val, "kind", "") or "").strip().lower()
        name = str(getattr(slot_val, "name", "") or "").strip()
        if kind in ("equipment", "item"):
            unbought_items += 1
        elif kind in ("operator", "") and name:
            unbought_ops += 1
        else:
            continue
        known_slots += 1

    # 4) 赠卡类指挥官的整备区空位硬保护
    expected_grants = 0
    if bid in ("band_closeout", "band_rich"):
        expected_slots = SHOP_TOTAL_SLOTS_BY_LEVEL.get(int(shop_level or 0))
        if expected_slots is None or known_slots < expected_slots:
            return NoTargetSkillDecision(False, bid, label, cost, "商店槽位未读全，暂缓清仓/抓取以防溢出")
        if unbought_ops <= 0:
            return NoTargetSkillDecision(False, bid, label, cost, "商店当前无未购干员")
        if bid == "band_rich":
            max_take = 1 if command_id == "aceffect_band_54" else int(spec.get("max_take_count") or 2)
            expected_grants = min(unbought_ops, max_take)
        else:
            expected_grants = unbought_ops
            if unbought_ops < 2 and cost > 3:
                return NoTargetSkillDecision(False, bid, label, cost, f"清仓目标仅 {unbought_ops} 张且费用较高 ({cost} 金)，保留递减")
        if hand_free < expected_grants:
            return NoTargetSkillDecision(
                False, bid, label, cost, f"整备区空位不足（需 {expected_grants} 格，当前 {hand_free} 格）"
            )
        return NoTargetSkillDecision(
            True, bid, label, cost, f"满足费用与手牌空间，预计抓取 {expected_grants} 名干员",
            expected_grants=expected_grants,
        )

    if bid in GRANT_NO_TARGET_BANDS:
        if hand_free < 1:
            return NoTargetSkillDecision(False, bid, label, cost, "整备区已满，暂缓领取阵营干员")
        return NoTargetSkillDecision(
            True, bid, label, cost, f"费用与手牌空位就绪（花费 {cost} 金，空位 {hand_free}）",
            expected_grants=1,
        )

    # 5) 经济与刷店类指挥官的实用时机判定
    if bid == "band_fund":
        return NoTargetSkillDecision(True, bid, label, cost, "小贾斯汀主动领金币已就绪")

    if bid == "band_price":
        if unbought_items <= 0:
            return NoTargetSkillDecision(False, bid, label, cost, "商店暂无未购装备，保留折扣指令")
        return NoTargetSkillDecision(True, bid, label, cost, f"商店存在 {unbought_items} 件装备，施放买装折价")

    if bid == "band_equipment":
        if unbought_items <= 0:
            return NoTargetSkillDecision(False, bid, label, cost, "商店暂无可替换装备")
        return NoTargetSkillDecision(
            True, bid, label, cost, f"施放 Mechanist 装备变换（本回合第 {tracker.round_uses + 1} 次）",
            refreshes_shop=True,
        )

    if bid == "band_yan":
        if not paid_refresh:
            return NoTargetSkillDecision(False, bid, label, cost, "等待模型选择付费刷新，优先使用免费刷新")
        return NoTargetSkillDecision(True, bid, label, cost, "用广交豪杰替代本次付费刷新，优先出现炎干员",
                                     refreshes_shop=True)

    if bid == "band_support":
        if not want_refresh:
            return NoTargetSkillDecision(False, bid, label, cost, "等待刷店或结束采购时机再施放高阶刷新")
        if int(shop_level or 0) < 3 or funds < cost + 3:
            return NoTargetSkillDecision(False, bid, label, cost, "前期低本或余钱不足，暂不施放雅拉刷店")
        return NoTargetSkillDecision(
            True, bid, label, cost, f"雅拉高阶刷店（花费 {cost} 金，余 {funds - cost} 金）",
            refreshes_shop=True,
        )

    if bid == "band_high":
        if not want_refresh:
            return NoTargetSkillDecision(False, bid, label, cost, "等待中后期刷牌时机再施放渡桥")
        if round_num < 6 or board_count < 4 or funds < cost + 3:
            return NoTargetSkillDecision(False, bid, label, cost, "阵容未成形或余钱不足，保留渡桥全局刷新")
        return NoTargetSkillDecision(
            True, bid, label, cost, f"渡桥刷新场上同款干员（花费 {cost} 金，场上 {board_count} 人）",
            refreshes_shop=True,
        )

    return NoTargetSkillDecision(False, bid, label, cost, "未命中触发条件")
