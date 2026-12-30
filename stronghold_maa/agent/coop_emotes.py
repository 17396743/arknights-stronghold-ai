"""Opt-in, per-match co-op emotes. Positions refer to the current communication page."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

EVENTS = {"opening": "开场", "win": "战斗胜利", "loss": "战斗失利"}


def emote_settings(value: Any = None, *, strict: bool = False) -> dict[str, int]:
    """A partial, corrupt or older control file must never opt the player in."""
    if (isinstance(value, dict) and value.keys() == EVENTS.keys()
            and all(type(n) is int and 0 <= n <= 6 for n in value.values())):
        return {event: value[event] for event in EVENTS}
    if strict:
        raise ValueError("请为开场、战斗胜利和战斗失利分别选择关闭或 1 到 6 号表情")
    return dict.fromkeys(EVENTS, 0)


def _same_digits(gold, left, white, right) -> bool:
    """Match separate glyphs. A shared tens digit must not hide a different final stroke."""
    import cv2
    import numpy as np

    def digits(image, columns):
        spans = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
        return [image[:, run[0]:run[-1]+1] for run in spans]

    def scale(glyph):
        # Keep horizontal subpixel alignment for thin digits in scaled captures.
        return cv2.resize(glyph / glyph.max(), None, fx=4, fy=1, interpolation=cv2.INTER_LINEAR)

    current, total = digits(gold, left), digits(white, right)
    if len(current) != len(total):
        return False
    for a, b in zip(current, total):
        if min(a.shape[1], b.shape[1]) < 2 or abs(a.shape[1] - b.shape[1]) > 1:
            return False
        glyph = scale(a)
        target = scale(np.pad(b, ((0, 0), (2, 2))))
        scores = cv2.matchTemplate(target, glyph, cv2.TM_CCORR_NORMED)
        if scores.max() < .962:
            return False
        # One missing stroke (e.g. 6/8) can still give high correlation. Reject
        # a sustained local difference over roughly two source pixels per axis.
        x = int(scores.argmax())
        residual = np.abs(target[:, x:x+glyph.shape[1]] - glyph)
        if cv2.boxFilter(residual, -1, (8, 2), borderType=cv2.BORDER_CONSTANT).max() > .5:
            return False
    return True


@dataclass(frozen=True)
class BattlePanel:
    """Only the small HUD regions are normalized to the 960 × 540 preview."""
    viewport: tuple[int, int, int, int]
    panel: Any
    badge: Any
    damage: bool
    ui_scale: float = 1.0

    @classmethod
    def read(cls, image: Any, vision: Any) -> BattlePanel | None:
        import cv2
        import numpy as np

        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3:
            return None
        h, w = image.shape[:2]
        vp = vision.geo.resolve_viewport(w, h)
        vx, vy, vw, vh = vp
        scale = min(vw / 960, vh / 540)
        if scale < .75:
            return None
        classic = vision._classic_battle_banner(image)
        ui_scale = 1.0 if classic else .9
        scale *= ui_scale

        def crop(x: float, y: float, width: int, height: int):
            # Anchor the button to the lower left and the battle counter to the top centre.
            area = image[round(y):round(y + height * scale), round(x):round(x + width * scale), :3]
            return cv2.resize(area, (width, height), interpolation=cv2.INTER_AREA)

        if not classic:
            # 可露希尔 90%：核对中央战斗计数两侧的青色回合牌、耐久塔。
            hud = crop(vx + vw / 2 - 120 * scale, vy, 240, 40)
            cyan = (hud[:, :, 0] > 125) & (hud[:, :, 1] > 125) & (hud[:, :, 2] < 100)
            if (cyan[17:32, 3:26].mean() < .35 or cyan[17:33, 224:237].mean() < .15
                    or (hud[12:34, 66:174].max(axis=2) < 110).mean() < .50):
                return None
        panel = crop(vx, vy + vh - 220 * scale, 240, 200)
        white = np.min(panel[160:196], axis=2) > 187
        # The smile, its dark inset, three rays and the label must all be present.
        if not (white[7:22, 27:34].mean() > .75 and white[17:21, 41:47].mean() > .65
                and .09 < white[9:23, 36:53].mean() < .45
                and .09 < white[10:27, 59:70].mean() < .45
                and .08 < white[15:28, 82:109].mean() < .46):
            return None
        top = crop(vx + vw / 2 - 48 * scale, vy, 224, 46)
        b, g, r = top.astype(np.int16).transpose(2, 0, 1)
        # Personal defence has a gold tower. The joint-defence tower is orange.
        tower = (r > 167) & (g > 130) & (b < 85) & (r - g < 88)
        if tower[13:32, 8:24].mean() < .19:
            return None
        damage = (r - g > 75) & (r > 130) & (b < 95)
        left = 31 if classic else 39
        return cls(vp, panel, top[:, left:left + 61].copy(), bool(damage[15:34, 184:220].mean() > .10),
                   ui_scale)

    def point(self, slot: int):
        from agent.geometry import PixelPoint
        vx, vy, vw, vh = self.viewport
        scale = min(vw / 960, vh / 540) * self.ui_scale
        if slot == 0:
            x, y = 58, 500  # Communication toggle
        elif type(slot) is int and 1 <= slot <= 6:
            row, column = divmod(slot - 1, 3)
            x, y = 57 + column * 68, 365 + row * 67
        else:
            raise ValueError("unknown emote slot")
        return PixelPoint(round(vx + x * scale), round(vy + vh - (540 - y) * scale))

    def is_open(self) -> bool:
        """Check all six frames, gutters and the page strip, never a particular face."""
        import numpy as np
        gray = np.min(self.panel, axis=2)
        if (gray[12:143, 89:94] < 96).mean() < .76 or (gray[12:143, 157:162] < 96).mean() < .76:
            return False
        if (gray[147:152, 102:141] > 151).sum() < 6:
            return False
        white = gray > 122
        if self.ui_scale == .9:
            # 可露希尔的表情没有白边。核对深色外框、格间分隔与六个图案的占用。
            dark = self.panel.max(axis=2) < 70
            if any(dark[18:141, x:x+4].mean() < .90 for x in (14, 86, 155, 222)):
                return False
            for y in (45, 112):
                for x in (57, 125, 193):
                    icon = white[y-24:y+24, x-24:x+24]
                    if (not .05 < icon.mean() < .65 or icon.any(axis=0).sum() < 30
                            or icon.any(axis=1).sum() < 30):
                        return False
            return True
        for y in (45, 112):
            for x in (57, 125, 193):
                box = white[y-30:y+31, x-30:x+31]
                if (box[54:, 10:51].any(axis=0).mean() < .60
                        or box[10:51, 54:].any(axis=1).mean() < .52
                        or box[:7, 10:51].any(axis=0).mean() < .33):
                    return False
        return True

    def counter(self) -> str | None:
        """Compare the gold count and the white total across the slash.

        Reading the whole banner as text can merge the round, leaks and HP into
        the fraction. Only equal digit shapes are evidence of a completed wave.
        """
        import cv2
        import numpy as np

        b, g, _ = self.badge[16:29].astype(np.float32).transpose(2, 0, 1)
        gold = np.where(b < 65, (g - 43).clip(0), 0)
        white = (b - 23).clip(0)
        components = cv2.connectedComponentsWithStats((white > 60).astype(np.uint8))[2][1:]
        parts = sorted((c for c in components if c[4] >= 11), key=lambda c: c[0])
        if len(parts) < 2:
            return None
        x, y, w, h, area = parts[0]
        if not (21 <= x <= 30 and 4 <= w <= 8 and h >= 9 and area <= 34):
            return None
        white[:, :x+w] = 0
        left = np.flatnonzero((gold > 50).any(axis=0))
        right = np.flatnonzero((white > 67).any(axis=0))
        if (len(left) < 4 or len(right) < 4 or left[-1] >= x or right[0] < x+w
                or (gold > 50).sum() < 15 or (white > 67).sum() < 15):
            return None
        if _same_digits(gold, left, white, right):
            return "complete"
        a = gold[:, left[0]:left[-1]+1]
        if 8 <= a.shape[1] <= 11:
            # Only 0/N can trigger the greeting, never a late takeover of R1.
            if self.ui_scale == .9:
                rows = np.flatnonzero((a > 50).any(axis=1))
                a = a[rows[0]:rows[-1]+1]
            digit = cv2.resize(a, (10, 12)) > 49
            if (digit[4:8, 3:7].mean() < .07 and digit[4:8, :2].mean() > .55
                    and digit[4:8, -2:].mean() > .55 and digit[1:3, 3:7].mean() > .55
                    and digit[9:11, 3:7].mean() > .55):
                return "start"
        return "active"

    def event(self) -> str | None:
        import numpy as np
        status = self.counter()
        strip = self.badge[33:41, 9:51] if self.ui_scale == 1 else self.badge[35:45, :43]
        b, g, r = strip.astype(np.int16).transpose(2, 0, 1)
        # The orange runner disappears when the red HP deduction appears.
        leaks = int(((r - g > 80) & (r > 140) & (b < 75)).sum())
        if status == "start" and leaks < 5 and not self.damage:
            return "opening"
        if status == "complete":
            if leaks >= (25 if self.ui_scale == 1 else 16) or self.damage:
                return "loss"
            if leaks < 5:
                return "win"
        return None


@dataclass(frozen=True)
class Emote:
    round_num: int
    event: str
    slot: int


class EmoteTracker:
    """An attempted send consumes its event, even if a subsequent capture fails."""
    def __init__(self):
        self.opening_seen = False
        self.last_result = 0
        self.awaiting_battle = False
        self.pending: Emote | None = None

    def observe(self, panel: BattlePanel, rd: int, slots: dict[str, int]) -> Emote | None:
        self.pending = None
        if not 1 <= rd <= 20 or rd <= self.last_result:
            return None
        event = panel.event()
        if self.awaiting_battle:
            # The packet/round label can advance before the previous HUD fades.
            if event != "opening" and panel.counter() != "active":
                return None
            self.awaiting_battle = False
        if rd > 1 or event in ("win", "loss"):
            self.opening_seen = True
        if not event:
            return None
        if event == "opening":
            if self.opening_seen:
                return None
            self.opening_seen = True
        else:
            self.last_result = rd
            self.awaiting_battle = True
        if slots[event] and not panel.is_open():
            self.pending = Emote(rd, event, slots[event])
        return self.pending
