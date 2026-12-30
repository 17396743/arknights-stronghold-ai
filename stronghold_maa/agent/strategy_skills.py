"""实机主动指令的手势、目标类型和回执。无主动指令的策略不生成手势。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


Scope = Literal["none", "board", "bench", "any_unit", "shop_char", "shop_equip", "path", "ground"]
_SCOPE_LABEL = {
    "none": "", "any_unit": "我方干员", "board": "场上干员", "bench": "整备区干员",
    "shop_char": "商店干员", "shop_equip": "商店装备", "path": "通行地块", "ground": "可通行的空地",
}


@dataclass(frozen=True)
class StrategySkillSpec:
    strategy_id: str
    display_name: str
    command_ids: tuple[str, ...]
    interaction: Literal["click", "drag_target"]
    target_scope: Scope
    collapse_shop_before_act: bool
    max_retries_per_round: int = 2
    allow_ocr_dim_receipt: bool = False
    commander: str = ""
    cost: int = 0
    availability: str = "ROUND_RESET"
    count: int = 1
    first_round: int = 1
    shop_level: int = 1

    @property
    def tag(self) -> str:
        return "点击" if self.interaction == "click" else "滑动"

    @property
    def target_label(self) -> str:
        return _SCOPE_LABEL[self.target_scope]

    def charges(self, rnd: int, command_id: str = "") -> int:
        """冷却回合数不是剩余次数。阶段信息明确时采用当前指令。"""
        if self.strategy_id == "band_dance":
            if command_id in self.command_ids:
                return self.command_ids.index(command_id) + 1
            return 1 + sum(rnd >= n for n in (4, 8, 12))
        return self.count if self.availability == "ROUND_RESET" else 1


def _skill(sid: str, commander: str, name: str, ids: tuple[int, ...], scope: Scope = "none",
           *, cost=0, availability="ROUND_RESET", count=1, first_round=1, shop_level=1):
    return StrategySkillSpec(
        sid, name, tuple(f"aceffect_band_{n}" for n in ids),
        "click" if scope == "none" else "drag_target", scope,
        scope not in ("none", "shop_char", "shop_equip"),
        max_retries_per_round=1 if sid == "band_closeout" else 2,
        allow_ocr_dim_receipt=sid == "band_gain", commander=commander, cost=cost,
        availability=availability, count=count, first_round=first_round, shop_level=shop_level,
    )


# 与 V3_1_1 的 skills[].targetType / targetFilterType 对齐。锁定占位（NONE）绝不注册。
# 随程序提供完整手势表，拆分模型、未下载模型和纯识图模式使用同一套编号。
_SPECS = (
    _skill("band_price", "天空盒", "内部货源", (73,)),
    _skill("band_fund", "小贾斯汀", "私募基金", (80,), availability="COOLDOWN", count=0),
    _skill("band_support", "雅拉", "人才锁定", (74,), cost=1, count=3),
    _skill("band_high", "渡桥", "专享情报", (106,), cost=3, availability="ALL_LIMIT"),
    _skill("band_equipment", "Mechanist", "精巧设计", (78,), count=2),
    _skill("band_rich", "琳琅诗怀雅", "最佳品味", (54, 55)),
    _skill("band_closeout", "拜松", "打包速递", (75,), cost=9, availability="DEFAULT", count=0),
    _skill("band_kazimier", "焰尾", "骑士团长", (62,), cost=6, availability="DEFAULT", count=0),
    _skill("band_ursus", "怒潮凛冬", "无惧风雪", (71,), cost=5, availability="DEFAULT", count=0),
    _skill("band_yan", "杜遥夜", "广交豪杰", (79,), cost=1, count=2),
    _skill("band_egir", "歌蕾蒂娅", "猎人战法", (68,), cost=1, shop_level=4),
    _skill("band_lethania", "车尔尼", "流动乐章", (70,), cost=1),
    _skill("band_protect", "信仰搅拌机", "献身护卫", (94,), first_round=4),
    _skill("band_gain", "铃兰", "御守之力", (97,), "any_unit"),
    _skill("band_survive", "百炼嘉维尔", "意志鼓舞", (101,), "any_unit"),
    _skill("band_copy", "夕", "幻画为真", (96,), "any_unit", availability="ALL_LIMIT"),
    _skill("band_jenga", "但书", "条文修正", (89,), "any_unit", availability="COOLDOWN", count=3, first_round=4),
    _skill("band_evolve", "大嘴莫布", "全场聚焦", (102,), "any_unit", cost=1),
    _skill("band_shield", "桑葚", "药枚实验", (37, 38), "any_unit"),
    _skill("band_upgrade", "缪尔赛思", "至纯凝结", (99,), "any_unit", availability="ALL_LIMIT"),
    _skill("band_breakaway", "Misery", "消解空间", (91,), "any_unit"),
    _skill("band_prepfin", "苏苏洛", "强制休整", (90,), "any_unit"),
    _skill("band_mess", "昆图斯", "不稳定要素", (112,), "any_unit", first_round=4),
    _skill("band_sell", "三船光平", "东之极道", (105,), "any_unit"),
    _skill("band_limit", "坚雷", "正直教官", (87,), "any_unit"),
    _skill("band_yan2", "望", "黑白相易", (83,), "any_unit", cost=1),
    _skill("band_transfer", "风丸", "纸片替身", (92,), "shop_char", count=2),
    _skill("band_iberia", "引星棘刺", "出航时刻", (84,), "shop_char", cost=1, count=2),
    _skill("band_pudd", "布丁", "电气化！", (86,), "shop_equip", cost=1),
    _skill("band_dance", "妮芙", "溃心领域", (107, 108, 109, 110), "path"),
    _skill("band_treasure", "寻宝人", "宝藏探机", (100,), "ground", cost=1, availability="COOLDOWN", count=3),
)
SKILLS = {s.strategy_id: s for s in _SPECS}
BY_COMMAND = {cid: s for s in _SPECS for cid in s.command_ids}
GAIN = SKILLS["band_gain"]
CLOSEOUT = SKILLS["band_closeout"]


def skill_tags(sid: str, strategy_type: str) -> dict[str, str]:
    spec = SKILLS.get(sid)
    if spec:
        return dict(interaction=spec.interaction, gesture=spec.tag, target=spec.target_label)
    if sid == "band_random":
        return dict(interaction="random", gesture="随机指令", target="")
    if strategy_type == "passive":
        return dict(interaction="passive", gesture="被动", target="")
    return dict(interaction="unknown", gesture="待核对", target="")


def _get(state, key, default=None):
    return state.get(key, default) if isinstance(state, dict) else getattr(state, key, default)


def registered_command(state) -> StrategySkillSpec | None:
    """显式编号、指令归属和已选策略之间不得相互矛盾。"""
    sid = _get(state, "strategy_id") or ""
    owner = _get(state, "strategy_command_strategy_id") or ""
    command = _get(state, "strategy_command_id") or ""
    if _get(state, "strategy_command_choices"):
        return None
    if sid == "band_random":
        # 只有本回合已选定的明确指令能覆盖“追随者们”的手势。
        spec = BY_COMMAND.get(command)
        return spec if spec and owner in ("", sid, spec.strategy_id) else None
    if sid and owner and owner != sid:
        return None
    spec = SKILLS.get(owner or sid) if owner or sid else BY_COMMAND.get(command)
    if not spec or (command and command not in spec.command_ids):
        return None
    return spec if owner or command else None


def selected_strategy(match_id: str, packet, fallback: str = "") -> str:
    """仅允许同一席位上已选的策略。识图时没有指令包，仍可核对高亮。"""
    sid = _get(packet, "strategy_id") or ""
    owner = _get(packet, "strategy_command_strategy_id") or ""
    cmd = _get(packet, "strategy_command_id") or ""
    if match_id and sid and sid != match_id:
        return ""
    if _get(packet, "strategy_command_choices"):
        return ""
    base = match_id or sid
    if base == "band_random":
        chosen = BY_COMMAND.get(cmd)
        return chosen.strategy_id if chosen and owner in ("", base, chosen.strategy_id) else ""
    if cmd:
        spec = BY_COMMAND.get(cmd)
        if not spec or any(value and value != spec.strategy_id for value in (base, owner)):
            return ""
        return spec.strategy_id
    if base and owner and base != owner:
        return ""
    return base or owner or fallback


def positive(n: Any) -> bool:
    return type(n) is int and n > 0


def command_present(state, current: int | None) -> bool:
    return (positive(current) and positive(_get(state, "strategy_command_limit"))
            and _get(state, "strategy_command_round") == current
            and _get(state, "round_num", current) == current)


def usable(state) -> bool:
    left = _get(state, "strategy_command_left")
    limit = _get(state, "strategy_command_limit")
    spec = registered_command(state)
    if not spec:
        return False
    cost = _get(state, "strategy_command_cost", spec.cost) if _get(state, "strategy_command_cost_known", True) else spec.cost
    money = _get(state, "money")
    used = _get(state, "strategy_command_used")
    return bool(positive(limit) and positive(left) and left <= limit
                and (used is None or (type(used) is int and 0 <= used == limit - left))
                and type(cost) is int and cost >= 0 and (cost == 0 or (money is not None and money >= cost)))


@dataclass(frozen=True)
class CommandToken:
    epoch: int | None
    seat: int | None
    round_num: int
    strategy: str
    cmd_id: str
    limit: int
    used: int | None
    left: int | None

    @classmethod
    def read(cls, state, current: int | None) -> CommandToken | None:
        spec = registered_command(state)
        if not spec or not command_present(state, current):
            return None
        return cls(_get(state, "match_epoch"), _get(state, "my_seat"), current, spec.strategy_id,
                   _get(state, "strategy_command_id", ""), _get(state, "strategy_command_limit"),
                   _get(state, "strategy_command_used"), _get(state, "strategy_command_left"))

    def confirmed(self, after) -> bool:
        """只接受同一局、同一席位、同回合指令的消耗，忽略资金、背包和就绪位独立变化。"""
        other = self.read(after, self.round_num)
        if not other or (self.epoch, self.seat, self.strategy, self.limit) != (
                other.epoch, other.seat, other.strategy, other.limit):
            return False
        if self.cmd_id and other.cmd_id and self.cmd_id != other.cmd_id:
            return False
        for token in (self, other):
            if (token.left is not None and token.used is not None
                    and token.left + token.used != token.limit):
                return False
        if self.left is not None and other.left is not None:
            if not (0 <= other.left < self.left <= self.limit):
                return False
            return self.used is None or other.used is None or self.used < other.used <= self.limit
        return self.used is not None and other.used is not None and 0 <= self.used < other.used <= self.limit


@dataclass(frozen=True)
class GainIcon:
    """Compare the very same portrait across a drag, even on the shifted co-op HUD."""
    rect: tuple[int, int, int, int]
    gray: Any
    saturation: float
    brightness: float

    @staticmethod
    def _sample(img, rect):
        import cv2
        import numpy as np

        x, y, w, h = rect
        patch = img[y:y+h, x:x+w, :3]
        if x < 0 or y < 0 or not w or patch.shape[:2] != (h, w):
            return None
        patch = cv2.resize(patch, (65, 65), interpolation=cv2.INTER_AREA)
        yy, xx = np.ogrid[-32:33, -32:33]
        dist = xx**2 + yy**2
        mask = dist < 24**2
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        rim = hsv[(dist >= 27**2) & (dist <= 32**2)]
        turquoise = ((rim[:, 0] >= 74) & (rim[:, 0] <= 99)
                     & (rim[:, 1] >= 115) & (rim[:, 2] >= 160))
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[mask].astype(np.float32)
        gray -= gray.mean()
        norm = float(np.linalg.norm(gray))
        if norm < 150:
            return None
        _, sat, value = hsv[mask].mean(axis=0)
        return gray / norm, sat, value, float(turquoise.mean())

    @classmethod
    def ready(cls, vision, frame, scale: float):
        if frame is None or not hasattr(vision, "geo") or not vision.has_ready_button_fast(frame, scale):
            return None
        h, w = frame.shape[:2]
        geo = vision.geo
        vx, vy, vw, vh = geo.resolve_viewport(w, h)
        unit = geo.base_scale(vw, vh)
        pt = geo.active_strategy_btn(w, h, scale)
        # The co-op portrait is lower than the top of its valid drag area.
        for x, y in ((vx + vw - 76 * unit, vy + 350 * unit), (pt.x, pt.y)):
            side = round(130 * unit)
            rect = (round(x - 64 * unit), round(y - 64 * unit), side, side)
            sample = cls._sample(frame, rect)
            if sample is not None:
                gray, sat, value, rim = sample
                if rim >= .18 and sat >= 58 and value >= 95:
                    return cls(rect, gray, sat, value)
        return None

    def cooled(self, vision, frame, scale: float) -> bool:
        if not vision.has_ready_button_fast(frame, scale):
            return False
        sample = self._sample(frame, self.rect)
        if sample is None:
            return False
        gray, sat, value, rim = sample
        return bool(self.gray @ gray > .8 and rim < .035 and sat < 50
                    and self.saturation - sat >= 24 and 45 <= value <= self.brightness - 10)


def describe(state, current: int | None) -> dict | None:
    """仅暴露本回合、本人策略的技能状态，未知值保持为空。"""
    token = CommandToken.read(state, current)
    if not token or any(_get(state, flag, False) for flag in ("is_spectating", "is_battle", "is_ready", "decision_active")):
        return None
    spec = SKILLS[token.strategy]
    return dict(strategy_id=token.strategy, command_id=token.cmd_id or None,
                interaction=spec.interaction, gesture=spec.tag, target=spec.target_label,
                ready=usable(state), left=token.left,
                limit=token.limit, used=token.used,
                cost=_get(state, "strategy_command_cost") if _get(state, "strategy_command_cost_known", True) else None)


def closeout_allowed(st, *, has_fengxu: bool, cost: int, used_round: int | None) -> bool:
    """保留拜松扫店条件，任何来源都不能仅凭技能高亮消耗资金。"""
    if (not positive(st.round_num) or used_round == st.round_num or not has_fengxu
            or st.in_promo_pick or st.hand_full or st.money is None or st.money < cost):
        return False
    return sum(1 for card in st.shop_cards.values()
               if not card.bought and card.kind == "operator" and card.name) >= 3


def perform(actor, spec: StrategySkillSpec, target: dict | None, *, expanded: bool, preview: bool = False) -> bool:
    """演练与实机使用相同的目标校验。演练禁止输入和记账。"""
    if spec.interaction == "click":
        if target is not None or spec.target_scope != "none":
            return False
        if not preview:
            actor.click_active_strategy(label=spec.display_name)
        return True
    if not isinstance(target, dict) or spec.interaction != "drag_target":
        return False
    keys = target.keys() & {"cell", "slot", "shop_slot", "tile"}
    if len(keys) != 1:
        return False
    kind = next(iter(keys))
    if kind in ("cell", "tile"):
        valid_scopes = ("board", "any_unit") if kind == "cell" else ("path", "ground")
        cell = target[kind]
        if (spec.target_scope not in valid_scopes or not isinstance(cell, (tuple, list))
                or len(cell) != 2 or any(type(x) is not int for x in cell)
                or not 0 <= cell[0] < 7 or not 0 <= cell[1] < 4):
            return False
        if not preview:
            actor.drag_active_strategy_to_board_cell(*cell, shop_expanded=expanded, label=spec.display_name)
    elif kind == "slot":
        slot = target["slot"]
        if spec.target_scope not in ("bench", "any_unit") or type(slot) is not int or not 0 <= slot < 10:
            return False
        if not preview:
            actor.drag_active_strategy_to_bench_slot(slot, shop_expanded=expanded, label=spec.display_name)
    else:
        slot = target["shop_slot"]
        expected = {"shop_char": "operator", "shop_equip": "equipment"}.get(spec.target_scope)
        if (not expected or target.get("kind") != expected or type(slot) is not int or not 0 <= slot < 6
                or target.get("theme", "terminal") not in ("terminal", "closure", "ursus")):
            return False
        if not preview:
            actor.drag_active_strategy_to_shop_slot(slot, shop_expanded=expanded, label=spec.display_name,
                                                    theme=target.get("theme", "terminal"))
    return True
