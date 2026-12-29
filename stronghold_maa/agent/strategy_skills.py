"""策略主动技白名单和两条实机通道共用的手势与回执规则。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class StrategySkillSpec:
    strategy_id: str
    display_name: str
    command_ids: tuple[str, ...]
    interaction: Literal["click", "drag_target"]
    target_scope: Literal["none", "board", "bench", "any_unit"]
    collapse_shop_before_act: bool
    max_retries_per_round: int = 2
    allow_ocr_dim_receipt: bool = False


GAIN = StrategySkillSpec("band_gain", "御守之力", ("aceffect_band_97",), "drag_target", "any_unit", True,
                         allow_ocr_dim_receipt=True)
CLOSEOUT = StrategySkillSpec("band_closeout", "打包速递", ("aceffect_band_75",), "click", "none", False, max_retries_per_round=1)
SKILLS = {s.strategy_id: s for s in (GAIN, CLOSEOUT)}


def _get(state, key, default=None):
    return state.get(key, default) if isinstance(state, dict) else getattr(state, key, default)


def registered_command(state) -> StrategySkillSpec | None:
    """显式编号、指令归属和已选策略之间不得相互矛盾。"""
    sid = _get(state, "strategy_id") or ""
    owner = _get(state, "strategy_command_strategy_id") or ""
    command = _get(state, "strategy_command_id") or ""
    if sid and owner and owner != sid:
        return None
    spec = SKILLS.get(owner or sid)
    if not spec and not (owner or sid):
        spec = next((s for s in SKILLS.values() if command in s.command_ids), None)
    if not spec or (command and spec.command_ids and command not in spec.command_ids):
        return None
    return spec if owner or command or not spec.command_ids else None


def positive(n: Any) -> bool:
    return type(n) is int and n > 0


def command_present(state, current: int | None) -> bool:
    return (positive(current) and positive(_get(state, "strategy_command_limit"))
            and _get(state, "strategy_command_round") == current
            and _get(state, "round_num", current) == current)


def usable(state) -> bool:
    left = _get(state, "strategy_command_left")
    limit = _get(state, "strategy_command_limit")
    cost = _get(state, "strategy_command_cost", 0)
    money = _get(state, "money")
    used = _get(state, "strategy_command_used")
    return bool(registered_command(state) and positive(limit) and positive(left) and left <= limit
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
    if not token or _get(state, "is_spectating", False):
        return None
    spec = SKILLS[token.strategy]
    return dict(strategy_id=token.strategy, command_id=token.cmd_id or None,
                interaction=spec.interaction, ready=usable(state), left=token.left,
                limit=token.limit, used=token.used, cost=_get(state, "strategy_command_cost"))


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
            actor.use_active_strategy(label=spec.display_name)
        return True
    if not target or ("cell" in target) == ("slot" in target):
        return False
    if "cell" in target:
        cell = target["cell"]
        if (spec.target_scope not in ("board", "any_unit") or not isinstance(cell, (tuple, list))
                or len(cell) != 2 or any(type(x) is not int for x in cell)
                or not 0 <= cell[0] < 7 or not 0 <= cell[1] < 4):
            return False
        if not preview:
            actor.drag_active_strategy_to_board_cell(*cell, shop_expanded=expanded, label=spec.display_name)
    else:
        slot = target["slot"]
        if spec.target_scope not in ("bench", "any_unit") or type(slot) is not int or not 0 <= slot < 10:
            return False
        if not preview:
            actor.drag_active_strategy_to_bench_slot(slot, shop_expanded=expanded, label=spec.display_name)
    return True
