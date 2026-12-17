"""
===============================================================================
血狼破军·要钱不要命 纯规则全接管脚本引擎（BloodwolfGreedPolicy）
===============================================================================
设计铁律（100% 公平合规，独立隔离于 stronghold_rl_ai 核心与 NanaFullRulePolicy）：
  1. 100% 纯确定性规则：零神经网络、零 ONNX/PyTorch、零 random 随机采样。
  2. 100% 零作弊信息：仅读取游戏实机公开可见状态（回合/血量/资金/本数/升本刷店费/
     商店 6 卡/场上与整备区/装备背包/盟约人数与层数/Ban 表/候选策略/地图地形/下波公开预告）；
     绝不访问 env.current_spawns、env.rng、任何隐藏刷怪表，绝不调用战斗模拟或前瞻搜索。
  3. 血狼破军「要钱不要命」六大核心引擎：
     - 开局策略榜：复奏(二重奏) > 坎诺特(利滚利) > 老鲤(R1-R2空城R3核爆15金) > 拜松/杰西卡/经济策；
     - 极速捅 5/6 本：绝不卡 4 本，R2-R11 激进抢跳高本 + 先升本再合精锐（覆盖 L1->L6）+ 卖整备凑钱硬升；
     - 三位一体整备电表倒转：主动凑齐「投资人(2x/3x) + 远见(10层+2金/80层-1/150层-2) + 奇迹(免费刷新/100层必出顶阶)」
       实时计算净现金流/刷新/赠装收益，正收益套利卡秒买秒卖无限滚雪球；
     - 复奏 + 星极 2 合 1 + 吉星精锐 T5 爆核 + 伊桑高本定向洗核；
     - 理财玩偶（见钱眼开/精打细算/驮兽储蓄罐/人事部文档）+ 成长银行（海沫/宴/老鲤/褐果/波登可）全吃；
     - 动态顺发牌锁高本真神大核 + R11+ 神装爆发 + R14-R15 全员清仓梭哈 + V4 NanaPlacer 逐格摆位。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

# 确保可导入同级 stronghold_rl_ai 公开类型与常量（只读，不修改任何模拟器代码）
_PKG_DIR = Path(__file__).resolve().parent
_WORKSPACE = _PKG_DIR.parent
for _cand_rl in (_WORKSPACE / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
    if _cand_rl.is_dir() and str(_cand_rl) not in sys.path:
        sys.path.insert(0, str(_cand_rl))
        break
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from combat_sim import BOARD_COLS  # noqa: E402
from env import (  # noqa: E402
    ACQUIRE_EQUIP_BY_OP,
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_FREEZE,
    ACT_PICK_STRAT_START,
    ACT_PLACE_START,
    ACT_REFRESH,
    ACT_SELL_EQUIP,
    ACT_SELL_START,
    ACT_UPGRADE,
    BENCH_CAPACITY,
    EQUIP_BAG_CAPACITY,
    MAX_EQUIPS_PER_UNIT,
    NON_ELITE_EQUIPS,
    SHOP_SLOTS,
    TOTAL_ROUNDS,
    TRANSFORM_EQUIP_COVENANT,
    TWO_MERGE_ELITE_OPS,
    EquipInst,
    EquipmentSpec,
    OperatorSpec,
    ShopCard,
    StrongholdRLEnv,
    UnitInst,
)

try:
    from .placer import plan_wave_tiles_for_env  # noqa: E402
except ImportError:
    from placer import plan_wave_tiles_for_env  # type: ignore[no-redef]  # noqa: E402


# ── 1. 血狼「要钱不要命」开局策略榜（经济/高本/双倍晋升核弹策略绝对优先） ──
BLOODWOLF_STRAT_SCORE: dict[str, float] = {
    "band_bonus": 68.0,      # 复奏·二重奏：18血又怎样，每回合首合精锐双倍高阶三选一！
    "band_cannot": 64.0,     # 坎诺特·利滚利：空城吃息连跳5/6本的绝对信仰
    "band_lmlee": 58.0,      # 老鲤·得闲饮茶：R1-R2零金空城，R3直接15金+2/4阶双赠卡核爆！
    "band_closeout": 56.0,   # 拜松·打包速递：扫光整排商店触发连环倒转
    "band_jesica": 54.0,     # 杰西卡·集结指示：4/7/10/13T 免费寻呼模块三选一
    "band_sargon": 50.0,     # 娜仁图亚·沙洲梦魇：买3萨尔贡升本-3金，速本利器
    "band_siracusa": 48.0,   # 裁度·量体裁衣：每回合首次刷新返1金，免费嫖店
    "band_kjerag": 46.0,     # 休露丝·雪域礼赠：每回合首买谢拉格只要1金
    "band_kjerag2": 46.0,    # 耶拉·不融信念：白送耶拉+不眠雪山
    "band_mlynar": 45.0,     # 玛恩纳·业务指标：买卡西米尔下回合+1金（最多+3金）
    "band_smith": 44.0,      # 奥达·全力熔铸：白送本级装备，省钱冲本
    "band_victoria": 42.0,   # 洛洛·自发制造：维多利亚经济与装备联动
    "band_ioleta": 36.0,     # 伊奥莱塔·统御号令：多精锐强战力
    "band_amiya": 34.0,      # 阿米娅·众志合一：多盟约攻血加成
    "band_weakness": 28.0,   # 陈·以己之长：破甲强战力
    "band_clementia": 26.0,  # 克莱门莎·崇高牺牲
    "band_amedic": 20.0,     # Touch·外勤医疗：偏防守
    "band_pith": 18.0,       # Pith·优等生：占精锐格
    "band_sarkazb": 8.0,     # 歌利亚·坚不可摧：40血纯乌龟策，血狼嫌没钱！
}

# 策略 -> (绑定核心阵营, 选策协同加分, 局内锁核加分)
BLOODWOLF_STRAT_SYNERGY: dict[str, tuple[str, float, float]] = {
    "band_victoria": ("维多利亚", 24.0, 28.0),
    "band_smith": ("维多利亚", 10.0, 14.0),
    "band_kjerag": ("谢拉格", 18.0, 24.0),
    "band_kjerag2": ("谢拉格", 16.0, 22.0),
    "band_sargon": ("萨尔贡", 16.0, 22.0),
    "band_siracusa": ("叙拉古", 14.0, 20.0),
    "band_mlynar": ("卡西米尔", 16.0, 22.0),
    "band_closeout": ("炎", 18.0, 24.0),
    "band_clementia": ("阿戈尔", 10.0, 16.0),
}

# ── 2. 血狼规程版偏爱的高本上限阵营先验 ──
BLOODWOLF_FACTION_PRIOR: dict[str, float] = {
    "维多利亚": 150.0,
    "谢拉格": 132.0,
    "炎": 130.0,
    "叙拉古": 126.0,
    "莱塔尼亚": 124.0,
    "乌萨斯": 98.0,
    "萨尔贡": 94.0,
    "卡西米尔": 86.0,
    "伊比利亚": 80.0,
    "阿戈尔": 76.0,
}

# 高本 T5/T6 真神大核（R1-R7 抽到谁且其阵营未 Ban，直接顺发牌锁核！）
HIGH_TIER_PIVOT_GODS: dict[str, str] = {
    "烛煌": "维多利亚",
    "酒神": "维多利亚",
    "维娜·维多利亚": "维多利亚",
    "纯烬艾雅法拉": "莱塔尼亚",
    "灵知": "谢拉格",
    "圣聆初雪": "谢拉格",
    "凛御银灰": "谢拉格",
    "锏": "谢拉格",
    "荒芜拉普兰德": "叙拉古",
    "贝洛内": "叙拉古",
    "黍": "炎",
    "风絮": "炎",
    "夕": "炎",
    "余": "炎",
    "塔露拉": "乌萨斯",
    "乌啾": "乌萨斯",
    "异客": "萨尔贡",
    "娜仁图亚": "萨尔贡",
    "真言": "萨尔贡",
    "玛恩纳": "卡西米尔",
    "耀骑士临光": "卡西米尔",
    "引星棘刺": "伊比利亚",
    "克莱门莎": "阿戈尔",
    "乌尔比安": "阿戈尔",
}

# 各阵营王牌核心权重
FACTION_VIP_OPS: dict[str, dict[str, float]] = {
    "维多利亚": {
        "烛煌": 46.0, "酒神": 44.0, "维娜·维多利亚": 42.0, "白铁": 38.0,
        "涤火杰西卡": 34.0, "水灯心": 32.0, "凯瑟琳": 36.0, "Miss.Christine": 30.0,
        "哈洛德": 30.0, "号角": 32.0, "澄闪": 32.0, "慕斯": 24.0, "风笛": 22.0,
    },
    "谢拉格": {
        "灵知": 48.0, "圣聆初雪": 46.0, "初雪": 44.0, "凛御银灰": 46.0, "锏": 46.0,
        "耶拉": 36.0, "极光": 30.0, "哈洛德": 30.0, "雪猎": 30.0, "银灰": 30.0, "角峰": 24.0,
    },
    "炎": {
        "黍": 46.0, "夕": 44.0, "烛煌": 44.0, "风絮": 42.0, "余": 40.0, "老鲤": 38.0,
        "仇白": 34.0, "重岳": 32.0, "诗怀雅": 34.0, "乌有": 32.0, "拜松": 24.0,
        "截云": 24.0, "林": 26.0, "令": 24.0,
    },
    "叙拉古": {
        "荒芜拉普兰德": 48.0, "贝洛内": 46.0, "铃兰": 42.0, "斥罪": 36.0,
        "复奏": 40.0, "忍冬": 36.0, "伺夜": 34.0, "安洁莉娜": 36.0,
        "奥斯塔": 34.0, "拉普兰德": 28.0, "予愿安洁莉娜": 30.0, "缄默德克萨斯": 26.0,
    },
    "莱塔尼亚": {
        "纯烬艾雅法拉": 48.0, "艾雅法拉": 44.0, "锏": 44.0, "黑键": 36.0,
        "复奏": 38.0, "车尔尼": 34.0, "薇薇安娜": 32.0, "卡涅利安": 30.0,
        "止颂": 26.0, "折光": 24.0,
    },
    "乌萨斯": {
        "塔露拉": 48.0, "乌啾": 46.0, "冻河": 42.0, "怒潮凛冬": 40.0, "维伊": 38.0,
        "赫拉格": 32.0, "奥尔佳": 32.0, "折桠": 30.0, "真理": 30.0, "早露": 26.0,
    },
    "萨尔贡": {
        "真言": 46.0, "娜仁图亚": 44.0, "异客": 42.0, "鸿雪": 38.0, "佩佩": 38.0,
        "森蚺": 34.0, "莎草": 34.0, "卡涅利安": 32.0, "至简": 30.0, "百炼嘉维尔": 30.0,
    },
    "卡西米尔": {
        "耀骑士临光": 44.0, "玛恩纳": 44.0, "锏": 42.0, "远牙": 32.0,
        "瑕光": 30.0, "薇薇安娜": 30.0, "历阵锐枪芬": 30.0, "焰尾": 24.0,
    },
    "伊比利亚": {
        "引星棘刺": 44.0, "棘刺": 40.0, "流明": 34.0, "瑰盐": 30.0,
        "蓝毒": 30.0, "温蒂": 32.0, "海沫": 30.0, "艾丽妮": 28.0,
    },
    "阿戈尔": {
        "克莱门莎": 44.0, "乌尔比安": 42.0, "浊心斯卡蒂": 38.0, "歌蕾蒂娅": 38.0,
        "归溟幽灵鲨": 30.0, "水月": 28.0, "深巡": 26.0,
    },
}

# ── 3. 电表倒转与理财工具人清单 ──
INVESTOR_OPS: frozenset[str] = frozenset({"锡人", "山", "老鲤", "凛御银灰", "可露希尔"})
FORESIGHT_OPS: frozenset[str] = frozenset({
    "渡桥", "凯瑟琳", "空弦", "历阵锐枪芬", "寒檀", "纯烬艾雅法拉", "黍", "逻各斯", "妮芙",
})
MIRACLE_OPS: frozenset[str] = frozenset({
    "星极", "星源", "复奏", "云迹", "吉星", "耶拉", "安洁莉娜",
    "维娜·维多利亚", "怒潮凛冬", "阿米娅", "遥",
})

LOSSLESS_BANK_OPS: frozenset[str] = frozenset({"真理", "至简", "温蒂", "铸铁"})
GROWTH_BANK_OPS: frozenset[str] = frozenset({"海沫", "宴"})
TELEPORT_FLIP_OPS: frozenset[str] = frozenset({"波登可", "褐果"})
COIN_ACQUIRE_OPS: frozenset[str] = frozenset({"诗怀雅", "乌有"})
EQUIP_ACQUIRE_OPS: frozenset[str] = frozenset({
    "车尔尼", "卡涅利安", "耶拉", "承曦格雷伊", "凯瑟琳", "奥尔佳", "缪尔赛思",
})
REFRESH_ACQUIRE_OPS: frozenset[str] = frozenset({"奥斯塔"})
ARBITRAGE_FLIP_OPS: frozenset[str] = (
    COIN_ACQUIRE_OPS | EQUIP_ACQUIRE_OPS | REFRESH_ACQUIRE_OPS | frozenset({"锡人"})
)

UNIVERSAL_HEALERS: dict[str, float] = {
    "纯烬艾雅法拉": 46.0, "流明": 34.0, "瑰盐": 30.0, "风絮": 34.0,
    "乌啾": 32.0, "哈洛德": 28.0, "莎草": 28.0, "白面鸮": 28.0,
    "夜莺": 28.0, "闪灵": 24.0, "赫默": 20.0, "调香师": 18.0,
}

# ── 4. 装备分类表 ──
TOXIC_EQUIPS: frozenset[str] = frozenset({"虹彩活血饮料", "雪祀之衣", "不屈弹射器"})
NOOP_SHOP_EQUIPS: frozenset[str] = frozenset({
    "紧急调度券", "定期存折", "一次性促销券", "信标",
    "博士投影", "投机骰子", "卫戍推荐信", "人事部记录",
})
ONE_GOLD_VALUE_EQUIPS: frozenset[str] = frozenset({
    "源石溶剂", "伪装服", "蜂鸣器", "突袭手雷", "维式重锤", "奥术法阵",
})
S_TIER_PAID_EQUIPS: frozenset[str] = frozenset({
    "天马之枪", "天马之盔", "双模机械臂", "汲取者之心", "动能加速器",
    "不退者力场", "佣兵名牌", "终极维式重锤", "伊比利亚骨刺刀", "可靠怀表",
    "精准狙击镜", "叙拉古正装", "炎国短刀", "谢拉格不融冰", "乌萨斯呼吸器",
    "萨尔贡浓茶", "迅捷作战粮", "卡西米尔竞技旗", "莱塔尼亚小鼓", "驱逐者警棍",
    "动能单手弩", "驱逐者瓦斯", "M3茧甲", "护盾无人机",
})
TANK_PREFER_EQUIPS: frozenset[str] = frozenset({
    "不退者力场", "不退者卫护系统", "不退者之盾", "坚守盾牌", "歌利亚头盔",
    "蜂鸣器", "驱逐者防暴装备", "乌萨斯呼吸器", "天马之盔", "M3茧甲", "护盾无人机",
})
EQUIP_COMBAT_VALUE: dict[str, float] = {
    "天马之耀": 130.0, "天马之枪": 80.0, "天马之盔": 70.0, "双模机械臂": 82.0,
    "汲取者之镰": 80.0, "汲取者之心": 74.0, "动能加速器": 70.0, "不退者力场": 70.0,
    "佣兵名牌": 76.0, "终极维式重锤": 80.0, "伊比利亚骨刺刀": 66.0, "可靠怀表": 62.0,
    "精准狙击镜": 66.0, "源石溶剂": 58.0, "伪装服": 54.0, "蜂鸣器": 44.0,
    "突袭手雷": 48.0, "叙拉古正装": 58.0, "炎国短刀": 58.0, "谢拉格不融冰": 58.0,
    "萨尔贡浓茶": 54.0, "莱塔尼亚小鼓": 54.0, "卡西米尔竞技旗": 54.0, "乌萨斯呼吸器": 56.0,
    "迅捷作战粮": 52.0, "动能单手弩": 50.0, "驱逐者瓦斯": 54.0, "M3茧甲": 48.0,
    "护盾无人机": 48.0, "阿戈尔重刃": 46.0, "驱逐者警棍": 50.0, "多功能补剂": 62.0,
    "灵巧涡轮手套": 36.0, "聚合急救箱": 36.0, "不退者之盾": 36.0, "歌利亚头盔": 34.0,
    "坚守盾牌": 24.0, "维式重锤": 36.0, "奥术法阵": 30.0, "变形同构体": 32.0,
}


class BloodwolfGreedPolicy:
    """
    血狼破军·要钱不要命 纯规则全接管决策引擎：
      - 策略榜优先复奏/坎诺特/老鲤/拜松/杰西卡等极限经济核弹策；
      - 激进冲 5/6 本（先升本再合精锐 + 卖整备凑钱强跳 + 低本零付费刷店）；
      - 整备区三位一体「投资人 + 远见 + 奇迹」电表倒转套利引擎；
      - 复奏星极 2 合 1 + 吉星精锐卖 T5 + 理财玩偶储蓄罐全吃；
      - R11+ 火力全开扫神装，R14-R15 全员清仓梭哈，摆位复用 V4 NanaPlacer。
    """

    def __init__(
        self,
        *,
        placement_variant: str = "default",
        focus_faction: str | None = None,
        avoid_covenants: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.placement_variant = "default" if placement_variant == "default" else "fast"
        self.focus_faction = focus_faction
        self.avoid_covenants: frozenset[str] = frozenset(avoid_covenants or ())
        self.last_reason: str = ""
        self._locked_faction: str | None = None
        self._last_round_seen: int = 0
        self._last_flip_round: int = 0
        self._ethan_flips_this_round: int = 0
        self._arb_flips_this_round: int = 0
        self._pure_zero_flips_this_round: int = 0
        self._banked_in_round: dict[str, int] = {}
        self._pending_arb_sells: dict[str, int] = {}
        self._bought_non_arb_this_round: set[str] = set()
        self._wave_sig: tuple[int, int, int] = (-1, -1, -1)
        self._wave_plan: dict[int, tuple[int, int]] = {}

    def reset_episode_state(self) -> None:
        self._locked_faction = None
        self._last_round_seen = 0
        self._last_flip_round = 0
        self._ethan_flips_this_round = 0
        self._arb_flips_this_round = 0
        self._pure_zero_flips_this_round = 0
        self._banked_in_round = {}
        self._pending_arb_sells = {}
        self._bought_non_arb_this_round = set()
        self.last_reason = ""
        self._wave_sig = (-1, -1, -1)
        self._wave_plan = {}

    # =========================================================================
    # 摆位委托（复用 V4 NanaPlacer，纯公开状态）
    # =========================================================================
    def _select_placement_tile(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        pending = list(getattr(env, "_pending_place_units", ()) or ())
        placed_now = list(getattr(env, "_placed_this_wave", ()) or ())
        idx = len(placed_now)
        if idx >= len(pending):
            valid = np.flatnonzero(mask)
            return int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED

        sig = (int(env.round_num), len(pending), id(env.map_data))
        if idx == 0 or sig != self._wave_sig:
            counts = env._covenant_counts()
            active_map = dict(env._active_covenants(counts))
            sell_vals: dict[str, int] = {}
            for bu in env.board:
                sell_vals[bu.spec.name] = max(sell_vals.get(bu.spec.name, 0), int(bu.sell_value()))
            pub_ctx = {
                "round_num": int(env.round_num),
                "hp": int(env.hp),
                "level": int(env.level),
                "strategy_id": str(env.strategy_id or ""),
                "active_map": active_map,
                "layers": {k: int(v) for k, v in env.layers.items() if v > 0},
                "sell_vals": sell_vals,
                "difficulty_mode": str(getattr(env, "difficulty_mode", "mode_single_20")),
            }
            self._wave_plan = plan_wave_tiles_for_env(
                map_data=env.map_data,
                units=pending,
                preview=env.current_preview,
                public_ctx=pub_ctx,
                variant=self.placement_variant,
                strict_tile_only=True,
                guard_enabled=not bool(getattr(env, "pure_outcome_reward", False)),
            )
            self._wave_sig = sig

        target_cell = self._wave_plan.get(idx)
        if target_cell is not None:
            col, row = target_cell
            act = ACT_PLACE_START + row * BOARD_COLS + col
            if 0 <= act < len(mask) and bool(mask[act]):
                return act

        valid = np.flatnonzero(mask)
        return int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED

    # =========================================================================
    # 公开主入口：select_action(env)
    # =========================================================================
    def select_action(self, env: StrongholdRLEnv) -> int:
        mask = env.action_mask()
        if not mask.any():
            self.last_reason = "无合法动作，结束回合"
            return ACT_END_BALANCED

        cur_r = int(env.round_num)
        if cur_r < self._last_round_seen or (cur_r == 1 and env.in_strategy_pick):
            self.reset_episode_state()
        if cur_r != self._last_flip_round:
            self._last_flip_round = cur_r
            self._ethan_flips_this_round = 0
            self._arb_flips_this_round = 0
            self._pure_zero_flips_this_round = 0
            self._pending_arb_sells = {}
            self._bought_non_arb_this_round = set()
        self._last_round_seen = cur_r

        if env.in_placement_phase:
            act = self._select_placement_tile(env, mask)
            self.last_reason = f"血狼V4摆位->{act - ACT_PLACE_START}"
            return act

        if env.in_strategy_pick:
            return self._pick_opening_strategy(env, mask)

        target = self._resolve_target_faction(env)

        if env.in_promo_shop:
            return self._pick_promo_action(env, mask, target)

        act = self._select_rest_action(env, mask, target)
        if not (0 <= act < len(mask) and bool(mask[act])):
            valid = np.flatnonzero(mask)
            act = int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED
        return act

    # =========================================================================
    # 模块 A：要钱不要命开局选策 + 动态顺发牌锁核
    # =========================================================================
    def _open_core_factions(self, env: StrongholdRLEnv) -> list[str]:
        open_c = [c for c in env.catalog.core_covenants if c not in env.banned_core]
        if self.avoid_covenants:
            filtered = [c for c in open_c if c not in self.avoid_covenants]
            if filtered:
                return filtered
        return open_c

    def _pick_opening_strategy(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        open_cores = self._open_core_factions(env)
        pinned = self.focus_faction or env.focus_faction
        if pinned and pinned not in open_cores:
            pinned = None

        best_act = ACT_PICK_STRAT_START
        best_score = -1e9
        best_sid = ""
        cands = list(getattr(env, "strategy_candidates", ()) or ())
        for i, sid in enumerate(cands):
            act = ACT_PICK_STRAT_START + i
            if act >= len(mask) or not bool(mask[act]):
                continue
            sc = self._score_strategy_candidate(sid, open_cores, pinned)
            if sc > best_score:
                best_score = sc
                best_act = act
                best_sid = sid

        if not bool(mask[best_act]):
            valid = np.flatnonzero(mask)
            best_act = int(valid[0]) if len(valid) > 0 else ACT_PICK_STRAT_START

        self.last_reason = f"血狼贪策选定「{best_sid}」(score={best_score:.1f})"
        return best_act

    def _score_strategy_candidate(
        self,
        sid: str,
        open_cores: list[str],
        pinned: str | None,
    ) -> float:
        sc = BLOODWOLF_STRAT_SCORE.get(sid, 24.0)
        syn = BLOODWOLF_STRAT_SYNERGY.get(sid)
        if syn is not None:
            fac, pick_bonus, _ = syn
            if pinned is not None:
                sc += pick_bonus if fac == pinned else -8.0
            elif fac in open_cores:
                sc += pick_bonus
            else:
                sc -= 26.0
        return sc

    def _resolve_target_faction(self, env: StrongholdRLEnv) -> str:
        open_cores = self._open_core_factions(env)
        if not open_cores:
            open_cores = list(env.catalog.core_covenants)

        pinned = self.focus_faction or env.focus_faction
        if pinned and pinned in open_cores:
            self._locked_faction = pinned
            return pinned

        if self._locked_faction in open_cores:
            # R1-R6 仍允许顺发牌转去“提前开出的 T5/T6 真神大核”（仅在当前未成 3 核时）
            if env.round_num <= 6:
                cur_cnt = env._covenant_counts().get(self._locked_faction, 0)
                if cur_cnt < 3:
                    pivot = self._detect_early_god_pivot(env, open_cores)
                    if pivot is not None:
                        self._locked_faction = pivot
            return self._locked_faction

        # 优先看是否已经抽出 T5/T6 真神或已有 3 人激活
        pivot = self._detect_early_god_pivot(env, open_cores)
        if pivot is not None:
            self._locked_faction = pivot
            return pivot

        # 否则按策略协同 + 血狼阵营先验 + 已有班底锁定
        all_counts = env._covenant_counts()
        syn = BLOODWOLF_STRAT_SYNERGY.get(str(env.strategy_id or ""))
        syn_fac = syn[0] if syn is not None else None
        syn_bonus = syn[2] if syn is not None else 0.0

        best_fac = open_cores[0]
        best_val = -1e9
        for fac in open_cores:
            val = BLOODWOLF_FACTION_PRIOR.get(fac, 70.0)
            if fac == syn_fac:
                val += syn_bonus
            val += all_counts.get(fac, 0) * 14.0
            val += env.layers.get(fac, 0) * 0.6
            if val > best_val:
                best_val = val
                best_fac = fac

        self._locked_faction = best_fac
        return best_fac

    def _detect_early_god_pivot(self, env: StrongholdRLEnv, open_cores: list[str]) -> str | None:
        all_u = env._all_units()
        best_fac: str | None = None
        best_val = 0.0
        for u in all_u:
            if u.spec.tier >= 5 and u.spec.name in HIGH_TIER_PIVOT_GODS:
                fac = HIGH_TIER_PIVOT_GODS[u.spec.name]
                if fac in open_cores:
                    val = BLOODWOLF_FACTION_PRIOR.get(fac, 80.0) + u.spec.tier * 12.0 + (30.0 if u.elite else 0.0)
                    if val > best_val:
                        best_val = val
                        best_fac = fac
        return best_fac

    # =========================================================================
    # 状态分析与动态经济账本
    # =========================================================================
    @staticmethod
    def _rule_hits_cov(spec: OperatorSpec, target_covs: tuple[str, ...], cov: str) -> bool:
        if not target_covs or cov in target_covs:
            return True
        if "__CORES__" in target_covs:
            return True
        if ("__SELF__" in target_covs or "__SELF_ALL__" in target_covs) and cov in spec.all_covenants:
            return True
        return False

    @classmethod
    def _has_acquire_stack_for(cls, spec: OperatorSpec, cov: str) -> int:
        total = 0
        for rule in spec.n_stack_rules:
            trig, target_covs, amt = rule[0], rule[1], rule[2]
            if trig == "acquire" and cls._rule_hits_cov(spec, target_covs, cov):
                total += int(amt)
        return total

    def _roster_stats(self, env: StrongholdRLEnv, target: str) -> dict[str, Any]:
        all_u = env._all_units()
        board_counts = env._covenant_counts(env.board)
        all_counts = env._covenant_counts(all_u)
        active_board = dict(env._active_covenants(board_counts))
        active_all = dict(env._active_covenants(all_counts))

        owned_names = {u.spec.name for u in all_u}
        elite_names = {u.spec.name for u in all_u if u.elite}
        non_elite_counts: dict[str, int] = {}
        for u in all_u:
            if not u.elite:
                non_elite_counts[u.spec.name] = non_elite_counts.get(u.spec.name, 0) + 1

        has_harmony = any("调和" in u.effective_covenants() for u in all_u)
        target_distinct_raw = len({u.spec.name for u in all_u if target in u.effective_covenants()})
        target_eff_count = target_distinct_raw + (1 if (has_harmony and target_distinct_raw >= 1) else 0)

        healers = [u for u in all_u if u.spec.is_healer]
        melee_tanks = [u for u in all_u if u.spec.is_melee and not u.spec.is_healer]
        board_elites = sum(1 for u in env.board if u.elite)
        elites_total = sum(1 for u in all_u if u.elite)

        all_equips: list[EquipInst] = list(env.equip_bag)
        for u in all_u:
            all_equips.extend(u.equips)
        non_elite_eq_names = {e.spec.name for e in all_equips if not e.elite}
        all_eq_names = {e.spec.name for e in all_equips}
        open_equip_slots = sum(max(0, MAX_EQUIPS_PER_UNIT - len(u.equips)) for u in env.board)

        banned_add = set(getattr(env, "banned_add", ()) or ())
        inv_open = "投资人" not in banned_add
        fs_open = "远见" not in banned_add
        mir_open = "奇迹" not in banned_add

        inv_cnt = all_counts.get("投资人", 0)
        fs_cnt = all_counts.get("远见", 0)
        mir_cnt = all_counts.get("奇迹", 0)
        inv_mult = env._current_investor_mult(all_counts)

        # 三位一体电表状态判定
        meter_active = (
            inv_mult >= 2
            or (fs_open and env.layers.get("远见", 0) >= 80)
            or (mir_open and env.layers.get("奇迹", 0) >= 100)
        )

        return {
            "all_u": all_u,
            "board_counts": board_counts,
            "all_counts": all_counts,
            "active_board": active_board,
            "active_all": active_all,
            "owned_names": owned_names,
            "elite_names": elite_names,
            "non_elite_counts": non_elite_counts,
            "has_harmony": has_harmony,
            "target_eff_count": target_eff_count,
            "target_active_stage": active_all.get(target, 0),
            "healer_count": len(healers),
            "melee_count": len(melee_tanks),
            "has_touch": env.strategy_id == "band_amedic",
            "board_elites": board_elites,
            "elites_total": elites_total,
            "non_elite_eq_names": non_elite_eq_names,
            "all_eq_names": all_eq_names,
            "open_equip_slots": open_equip_slots,
            "has_damaztic": "变形同构体" in all_eq_names,
            "inv_open": inv_open,
            "fs_open": fs_open,
            "mir_open": mir_open,
            "inv_cnt": inv_cnt,
            "fs_cnt": fs_cnt,
            "mir_cnt": mir_cnt,
            "inv_mult": inv_mult,
            "fs_layers": env.layers.get("远见", 0),
            "mir_layers": env.layers.get("奇迹", 0),
            "inv_layers": env.layers.get("投资人", 0),
            "meter_active": meter_active,
            "board_full": len(env.board) >= env.deploy_cap,
            "free_space": (len(env.board) < env.deploy_cap) or (len(env.bench) < BENCH_CAPACITY),
            "bench_free": max(0, BENCH_CAPACITY - len(env.bench)),
        }

    def _cannot_interest_mode(self, env: StrongholdRLEnv) -> int:
        """坎诺特在 R1-R6 未上 4 本且资金 < 14g 时守 5 金滚利息；攒满 14g+ 或 R7/4 本立刻全额倾泻绝不憋死！"""
        if (
            env.strategy_id != "band_cannot"
            or env.round_num >= 7
            or env.level >= 4
            or env.hp <= 14
            or env.money >= 14
        ):
            return 0
        return 1

    def _would_stage2_hijack_tool(self, env: StrongholdRLEnv, op: OperatorSpec, st: dict[str, Any]) -> bool:
        """精确防劫持判定：防止买进伊桑/银行卡恰好点亮 2 档副盟约（如 2->3 奥术）被强拉上场无法秒卖。"""
        if not st["board_full"]:
            return True
        if op.name in st["owned_names"]:
            return False
        bc = st["board_counts"]
        for c in op.additional_covenants:
            if c in ("精准", "坚守", "助力", "不屈", "聚合", "奥术") and bc.get(c, 0) == 2:
                return True
        if op.name != "伊桑":
            for c in op.all_covenants:
                if c in ("奥术",) and bc.get(c, 0) == 1:
                    return True
        return False

    def _compute_arbitrage_metrics(
        self,
        env: StrongholdRLEnv,
        op: OperatorSpec,
        eff_price: int,
        st: dict[str, Any],
    ) -> tuple[float, float, float, float]:
        """
        实时计算买入该干员并立刻售出的精确电表套利账本：
          返回 (net_cash, free_ref_gain, equip_gain, foresight_gold_ev)
        """
        need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
        will_merge = st["non_elite_counts"].get(op.name, 0) >= need_m
        inv_mult = st["inv_mult"]

        coins_base, ref_base, eq_base = env._acquire_eco_amounts(op.name, elite=will_merge)
        imm_gold = coins_base * inv_mult
        if op.name == "温蒂":
            sell_back = 6 if will_merge else 3
        elif op.name == "铸铁":
            sell_back = 4 if will_merge else 2
        else:
            sell_back = 1
        net_cash = float(imm_gold + sell_back - eff_price)
        free_ref_gain = float(ref_base * inv_mult)
        equip_gain = float(eq_base * inv_mult)

        fs_gold_ev = 0.0
        if st["fs_open"] and st["fs_cnt"] >= 2:
            fs_acq = self._has_acquire_stack_for(op, "远见")
            if fs_acq > 0:
                mult_eff = inv_mult * (2 if will_merge else 1)
                fs_gold_ev = fs_acq * mult_eff * 0.20

        return net_cash, free_ref_gain, equip_gain, fs_gold_ev

    # =========================================================================
    # 模块 B：晋升三选一商店决策（高阶核 / 投资人 / 远见 / 奇迹 / 复奏连环）
    # =========================================================================
    def _pick_promo_action(self, env: StrongholdRLEnv, mask: np.ndarray, target: str) -> int:
        st = self._roster_stats(env, target)
        best_act: int | None = None
        best_sc = -1e9
        best_name = ""

        for s in range(min(SHOP_SLOTS, len(env.shop))):
            act = ACT_BUY_START + s
            if not bool(mask[act]):
                continue
            card = env.shop[s]
            if card.bought or not card.name:
                continue
            sc = self._score_shop_card(env, card, target, st, is_promo=True)
            if sc > best_sc:
                best_sc = sc
                best_act = act
                best_name = card.name

        if best_act is not None:
            self.last_reason = f"晋升白嫖「{best_name}」(score={best_sc:.1f}, L{env.level})"
            return best_act

        # 备战席全满兜底：卖掉最不值钱的整备卡腾格领免费三选一
        sell_act = self._find_expendable_bench_sell(env, mask, target, st, allow_bank=True, urgent=True)
        if sell_act is not None:
            u = env.bench[sell_act - ACT_SELL_START]
            self.last_reason = f"晋升满格腾位卖「{u.spec.name}」"
            return sell_act

        valid = np.flatnonzero(mask)
        return int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED

    # =========================================================================
    # 模块 C：卡片估值（理财神器 + 电表倒转 + 复奏星极吉星 + 高本真神）
    # =========================================================================
    def _score_shop_card(
        self,
        env: StrongholdRLEnv,
        card: ShopCard,
        target: str,
        st: dict[str, Any],
        *,
        is_promo: bool = False,
    ) -> float:
        eff_p = 0 if is_promo else int(env._effective_card_price(card))
        if card.kind == "equipment" and card.eq_spec is not None:
            return self._score_equipment_card(env, card.eq_spec, eff_p, target, st, is_promo=is_promo)
        if card.kind == "operator" and card.op_spec is not None:
            return self._score_operator_card(env, card.op_spec, eff_p, target, st, is_promo=is_promo)
        return -100.0

    def _score_equipment_card(
        self,
        env: StrongholdRLEnv,
        eq: EquipmentSpec,
        eff_price: int,
        target: str,
        st: dict[str, Any],
        *,
        is_promo: bool = False,
    ) -> float:
        name = eq.name
        if name in TOXIC_EQUIPS or eq.n_no_heal or eq.n_block < 0 or eq.n_hp < 0:
            return -220.0
        if name in NOOP_SHOP_EQUIPS:
            return -120.0
        if eq.is_coin:
            return 80.0 if eff_price == 0 else -15.0

        # ── 1. 血狼最高优先：理财神器与加人口 ──
        if name == "人事部文档":
            return 280.0 if env.deploy_cap < 9 else -60.0
        if name == "见钱眼开玩偶":
            if env.round_num >= TOTAL_ROUNDS:
                return -40.0
            return 220.0 if eff_price <= 1 else (90.0 if eff_price == 2 else -10.0)
        if name == "精打细算玩偶":
            rem_rounds = TOTAL_ROUNDS - env.round_num
            if rem_rounds >= 4:
                return 140.0 + rem_rounds * 10.0
            if rem_rounds >= 3:
                return 60.0
            return -30.0
        if name == "驮兽储蓄罐":
            if env.round_num >= TOTAL_ROUNDS:
                return -30.0
            return 125.0 if eff_price <= 3 else -20.0
        if name == "拟态物质":
            best_pair_t = 0
            best_pair_core = False
            for u in st["all_u"]:
                if (not u.elite) and st["non_elite_counts"].get(u.spec.name, 0) >= 2:
                    is_c = target in u.effective_covenants()
                    if (is_c and not best_pair_core) or (is_c == best_pair_core and u.spec.tier > best_pair_t):
                        best_pair_t = u.spec.tier
                        best_pair_core = is_c
            if best_pair_t >= 3 and best_pair_core:
                return 195.0
            if best_pair_core or best_pair_t >= 3:
                return 155.0
            if best_pair_t >= 1:
                return 105.0
            return 20.0 if env.round_num >= 11 else -20.0
        if name in ("寻呼模块", "简易通讯机"):
            if st["target_eff_count"] >= 1 and st["target_eff_count"] < 6:
                return 86.0 if name == "寻呼模块" else 68.0
            if env.level >= 4 and st["target_eff_count"] >= 3:
                return 64.0 if name == "寻呼模块" else 52.0
            return 22.0
        if eq.is_id_card:
            return 42.0 if st["target_active_stage"] >= 1 else 10.0
        if name == "多功能补剂":
            if env.round_num >= 12 and st["target_active_stage"] >= 1:
                return 118.0
            return 10.0

        # ── 2. 天马之耀神器 ──
        if name == "天马之盔" and "天马之枪" in st["all_eq_names"]:
            return 240.0
        if name == "天马之枪" and "天马之盔" in st["all_eq_names"]:
            return 250.0

        # ── 3. 常规装备：R1-R10 极度省钱冲本/倒转；R11+ 或高本/暴富火力全开 ──
        base_val = EQUIP_COMBAT_VALUE.get(name, 22.0 + 5.0 * eq.tier)
        can_merge_elite = (name not in NON_ELITE_EQUIPS) and (name in st["non_elite_eq_names"])

        trans_cov = TRANSFORM_EQUIP_COVENANT.get(name)
        if name == "变形同构体":
            has_partner = any(TRANSFORM_EQUIP_COVENANT.get(en) == target for en in st["all_eq_names"])
            if has_partner and st["target_eff_count"] == 5:
                base_val += 110.0
            else:
                base_val = 4.0
        elif trans_cov == target and st["has_damaztic"] and st["target_eff_count"] < 6:
            base_val += 95.0

        if can_merge_elite:
            base_val += 42.0 if env.round_num >= 7 else 20.0
        elif st["open_equip_slots"] <= 0:
            base_val -= 75.0

        luxury_ready = (
            env.round_num >= 11
            or (st["board_elites"] >= 4 and st["target_eff_count"] >= 6)
            or (env.level >= 5 and env.money >= 16)
            or st["meter_active"]
        )

        if eff_price <= 1 and name in ONE_GOLD_VALUE_EQUIPS:
            if env.round_num <= 3 and target != "维多利亚":
                base_val -= 10.0
            elif env.round_num >= 4:
                base_val += 22.0
        elif eff_price >= 2:
            if not luxury_ready and not can_merge_elite:
                base_val -= 38.0
            else:
                if name in S_TIER_PAID_EQUIPS:
                    base_val += 30.0
                elif (st["board_elites"] < 4 or st["target_eff_count"] < 6) and not can_merge_elite:
                    # 未满 4 精锐 6 核前，严防平庸散装截胡刷店合精锐的金币！
                    base_val -= 45.0
                if name == "精准狙击镜":
                    base_val += 14.0
        elif (
            (st["board_elites"] < 4 or st["target_eff_count"] < 6)
            and not can_merge_elite
            and name not in ONE_GOLD_VALUE_EQUIPS
            and name not in S_TIER_PAID_EQUIPS
        ):
            base_val -= 45.0

        if is_promo:
            return base_val
        price_w = 4.2 if luxury_ready else 7.0
        return base_val - eff_price * price_w

    def _score_operator_card(
        self,
        env: StrongholdRLEnv,
        op: OperatorSpec,
        eff_price: int,
        target: str,
        st: dict[str, Any],
        *,
        is_promo: bool = False,
    ) -> float:
        name = op.name
        is_target = target in op.core_covenants
        is_harmony = "调和" in op.all_covenants
        is_already_elite = name in st["elite_names"]
        non_el_cnt = st["non_elite_counts"].get(name, 0)
        need_m = 1 if name in TWO_MERGE_ELITE_OPS else 2
        will_merge = non_el_cnt >= need_m
        is_new_name = name not in st["owned_names"]
        is_bonus = env.strategy_id == "band_bonus"

        score = 0.0

        # ── 1. 魔王（T6 调和真神）──
        if is_harmony:
            if name == "魔王":
                if will_merge:
                    return 260.0
                return (180.0 if st["target_eff_count"] < 6 else 135.0) - (0.0 if is_promo else eff_price * 3.0)
            score += 92.0 if (is_new_name and st["target_eff_count"] < 6) else 34.0

        # ── 2. 电表倒转正现金流 / 免费刷新 / 多倍赠装套利 ──
        net_cash, free_ref_gain, equip_gain, fs_gold_ev = self._compute_arbitrage_metrics(env, op, eff_price, st)
        can_flip_after_buy = st["board_full"] and st["bench_free"] >= 1
        if (not is_promo) and (can_flip_after_buy or will_merge) and env.steps_this_round < 38:
            # 净赚金币（如 3x 投资人诗怀雅/乌有、或 2x 投资人合精锐印币！）
            if net_cash > 0.0:
                return 235.0 + net_cash * 30.0
            # 0 损且带叠层/装备/刷新/远见返利（2x 投资人诗怀雅/乌有、150层远见白嫖等）
            if net_cash >= 0.0 and (
                free_ref_gain > 0.0
                or equip_gain > 0.0
                or fs_gold_ev > 0.0
                or name in COIN_ACQUIRE_OPS
                or (st["fs_layers"] >= 150 and "远见" in op.all_covenants)
            ):
                if self._arb_flips_this_round < 18:
                    return 190.0 + free_ref_gain * 18.0 + equip_gain * 22.0 + fs_gold_ev * 20.0
            # 2x/3x 投资人下奥斯塔（2-9次免费刷新）/ 缪尔赛思（2-3个蛋）/ 承曦格雷伊 / 耶拉 / 凯瑟琳 / 车尔尼
            if st["inv_mult"] >= 2 and self._arb_flips_this_round < 16:
                if free_ref_gain >= 2.0:
                    return 165.0 + free_ref_gain * 15.0 - eff_price * 3.0
                if equip_gain >= 2.0 and (name == "缪尔赛思" or env.round_num >= 6):
                    return 150.0 + equip_gain * 22.0 - eff_price * 4.0
                if name == "锡人" and st["inv_open"] and st["inv_layers"] < 100 and env.round_num <= 12:
                    return 135.0 - eff_price * 4.0
                if name == "黍" and st["fs_open"] and st["fs_cnt"] >= 2 and env.round_num <= 13:
                    return 155.0 - eff_price * 3.0

        # ── 3. 直接合精锐（三合一 / 星极 2 合 1）──
        if will_merge:
            promo_bonus = 46.0 + 16.0 * env.level
            if is_bonus:
                promo_bonus *= 1.65
            if name in TWO_MERGE_ELITE_OPS:
                # 星极 2 合 1：复奏与高本的核动力印钞机！
                sc_xj = 148.0 + promo_bonus + (55.0 if is_bonus else 0.0)
                return sc_xj if is_promo else (sc_xj - eff_price * 3.0)
            if name == "吉星":
                # 精锐吉星售出直接白给 V 阶干员！
                sc_jx = 162.0 + promo_bonus + (45.0 if is_bonus else 0.0)
                return sc_jx if is_promo else (sc_jx - eff_price * 3.0)
            if is_target:
                sc_t = 158.0 + 14.0 * op.tier + promo_bonus
                if is_already_elite and op.tier <= 2:
                    sc_t -= 55.0
                return sc_t if is_promo else (sc_t - eff_price * 3.5)
            if op.tier >= 4:
                sc_hi = 118.0 + 10.0 * op.tier + promo_bonus
                return sc_hi if is_promo else (sc_hi - eff_price * 4.0)
            sc_lo = 82.0 + promo_bonus if (is_bonus or env.level >= 4 or env.round_num <= 10) else 28.0
            return sc_lo if is_promo else (sc_lo - eff_price * 4.5)

        # ── 4. 复奏星极 / 吉星攒三连 / 伊桑高本洗核 ──
        if name in TWO_MERGE_ELITE_OPS:
            if is_bonus and env.round_num <= 13:
                score += 88.0 if non_el_cnt == 0 else 150.0
            elif env.level >= 4 and env.round_num <= 12:
                score += 56.0
            elif st["mir_open"] and st["mir_cnt"] < 2 and env.round_num <= 11:
                score += 62.0
        elif name == "吉星":
            if env.level >= 3 and env.round_num <= 12:
                if non_el_cnt >= 1:
                    score += 78.0 + (22.0 if is_bonus else 0.0)
                elif st["mir_open"] and st["mir_cnt"] < 2:
                    score += 56.0
                elif is_bonus:
                    score += 48.0
        elif name == "伊桑":
            if (
                env.level >= 2
                and env.ethan_virtual_covenant() == target
                and st["board_full"]
                and not self._would_stage2_hijack_tool(env, op, st)
                and self._ethan_flips_this_round < 6
            ):
                score += 88.0 + 10.0 * env.level

        # ── 5. 整备区三位一体（投资人 / 远见 / 奇迹）精准猎杀（防买同名双锡人/盲买孤卡）──
        if env.round_num <= 12:
            if st["inv_open"] and "投资人" in op.all_covenants and is_new_name:
                if st["inv_cnt"] == 0:
                    if name in ("锡人", "老鲤", "凛御银灰") and (name != "老鲤" or env.round_num <= 8):
                        score += 50.0
                elif st["inv_cnt"] == 1:
                    if name != "老鲤" or env.round_num <= 10 or is_target:
                        score += 135.0  # 第 2 名不同投资人直接开启 2x 获得时！
                elif name in ("可露希尔", "凛御银灰") and st["target_eff_count"] >= 6:
                    score += 42.0
            if st["fs_open"] and "远见" in op.all_covenants and is_new_name:
                if st["fs_cnt"] == 0:
                    if name in ("渡桥", "凯瑟琳", "空弦", "纯烬艾雅法拉", "黍") and env.round_num <= 9:
                        score += 44.0
                elif st["fs_cnt"] == 1:
                    score += 120.0  # 第 2 名远见开启 10 层 +2 金印钞！
                elif st["fs_layers"] >= 80:
                    score += 42.0
            if st["mir_open"] and "奇迹" in op.all_covenants and is_new_name:
                if st["mir_cnt"] == 0:
                    if name in ("星极", "星源", "复奏", "吉星", "维娜·维多利亚"):
                        score += 48.0
                elif st["mir_cnt"] == 1:
                    score += 115.0  # 第 2 名奇迹开启免费刷店滚雪球！

        # ── 6. 成长银行与免费收租卡 ──
        if env.round_num <= 10:
            if name == "老鲤" and is_new_name and env.round_num <= 8:
                score += 48.0  # R9+ 买 4g 老鲤已不回本，仅前期抓！
            elif name == "海沫" and env.round_num <= 8 and st["board_full"] and not self._would_stage2_hijack_tool(env, op, st):
                score += 44.0
            elif name in ("真理", "至简") and eff_price <= 1 and not self._would_stage2_hijack_tool(env, op, st):
                score += 46.0 if env.round_num <= 5 else 22.0
            elif name == "白铁" and is_new_name and env.round_num <= 11 and (target == "维多利亚" or st["target_eff_count"] >= 6):
                score += 42.0

        # ── 7. 目标主阵营干员（死锁 6 核 + 本家对子以合养本绝对优先！）──
        if is_target:
            vip = FACTION_VIP_OPS.get(target, {}).get(name, 18.0 + op.tier * 4.0)
            if is_new_name:
                if st["target_eff_count"] < 3:
                    score += 122.0 + vip
                elif st["target_eff_count"] < 6:
                    step_b = 152.0 if st["target_eff_count"] == 5 else (132.0 if st["target_eff_count"] == 4 else 114.0)
                    score += step_b + vip
                else:
                    if op.tier >= 5 or vip >= 38.0:
                        score += 108.0 + vip
                    elif op.tier == 4 or vip >= 30.0:
                        score += 74.0 + vip
                    else:
                        score += 26.0 + vip * 0.45
            else:
                if not is_already_elite:
                    # 已有 1 张凑对子准备合精锐（L4/L5/L6 强化合 5 精锐动力！）
                    pair_b = 112.0 + 11.0 * op.tier + vip * 0.72
                    if is_bonus:
                        pair_b += 26.0
                    if st["board_elites"] < 5:
                        pair_b += 28.0 if env.level >= 4 else 20.0
                    score += pair_b
                else:
                    # 已精锐的本家 <获得时> 叠层循环卡
                    acq_l = self._has_acquire_stack_for(op, target)
                    if acq_l >= 2 and st["target_active_stage"] >= 1 and can_flip_after_buy:
                        score += 42.0 + acq_l * 7.5 * st["inv_mult"]

        # ── 8. 唯一急救奶妈 / 前 4-5 回合低费填人防猝死（特别照顾 18 血复奏！）──
        if not is_target:
            bonus_early = is_bonus and env.round_num <= 5 and len(env.board) < 6
            if op.is_healer and st["healer_count"] == 0 and not st["has_touch"]:
                heal_v = UNIVERSAL_HEALERS.get(name, 16.0)
                if env.round_num >= 3 or env.hp <= 18 or bonus_early:
                    score += 74.0 + heal_v + (16.0 if bonus_early else 0.0)
            elif op.is_melee and not op.is_healer and st["melee_count"] < 2 and env.round_num <= 5:
                score += (48.0 if st["melee_count"] == 0 else 28.0) + (16.0 if bonus_early else 0.0)
            if ((env.round_num <= 4 and len(env.board) < min(5, env.round_num + 2)) or bonus_early) and op.tier <= 3:
                aux_hit = sum(1 for c in op.additional_covenants if c in ("精准", "奥术", "灵巧", "坚守", "远见", "奇迹", "投资人"))
                score += 28.0 + aux_hit * 10.0 + op.tier * 3.0 + (16.0 if bonus_early else 0.0)
                if non_el_cnt == 1 and not is_already_elite:
                    score += 22.0

        if is_promo:
            return score
        price_w = 4.0 if (env.level >= 5 or env.money >= 15) else 5.2
        return score - eff_price * price_w

    # =========================================================================
    # 模块 D：休整阶段主决策流水线（要钱不要命主循环）
    # =========================================================================
    def _select_rest_action(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
    ) -> int:
        st = self._roster_stats(env, target)
        cannot_mode = self._cannot_interest_mode(env)

        # 硬步数安全阀：env.py 45 步上限，40 步起强制停手穿装开打！
        if env.steps_this_round >= 40:
            eq_act = self._pick_equip_action(env, mask, target, st, force=True)
            if eq_act is not None:
                return eq_act
            self.last_reason = "步数逼近45上限，穿装完毕开打"
            return ACT_END_BALANCED

        # ── Step 1: 最高优先即时清算（跨回合银行 / 电表套利秒卖 / 精锐吉星卖T5 / 伊桑洗核 / 决赛清仓）──
        instant_sell = self._find_greed_flip_sell(env, mask, target, st)
        if instant_sell is not None:
            return instant_sell

        # ── Step 2: 0 金免费升本 & 销毁毒装 & 背包防满穿装 ──
        if env.level < 6 and env.upgrade_cost == 0 and bool(mask[ACT_UPGRADE]):
            self.last_reason = f"0 金白嫖升至 {env.level + 1} 本！"
            return ACT_UPGRADE

        toxic_sell = self._maybe_sell_toxic_equip(env, mask)
        if toxic_sell is not None:
            return toxic_sell

        if len(env.equip_bag) >= EQUIP_BAG_CAPACITY - 1:
            eq_act = self._pick_equip_action(env, mask, target, st, force=True)
            if eq_act is not None:
                return eq_act

        # ── Step 3: 扫描商店卡片并估值排序 ──
        scored_cards: list[tuple[float, int, ShopCard, int, bool]] = []
        for s in range(min(SHOP_SLOTS, len(env.shop))):
            card = env.shop[s]
            if card.bought or not card.name:
                continue
            eff_p = int(env._effective_card_price(card))
            sc = self._score_shop_card(env, card, target, st, is_promo=False)
            can_buy_now = bool(mask[ACT_BUY_START + s])
            scored_cards.append((sc, s, card, eff_p, can_buy_now))
        scored_cards.sort(key=lambda x: (x[0], -x[3], -x[1]), reverse=True)

        # ── Step 4: 血狼绝活「先升本再合精锐」（复刻 seed=90047：L4->L5 需 R8+精锐>=1，L5->L6 需 R10+精锐>=2）──
        step4_ok = (
            env.level < 4
            or (env.level == 4 and env.round_num >= 8 and st["board_elites"] >= 1)
            or (env.level == 5 and env.round_num >= 10 and st["board_elites"] >= 2)
        )
        if env.level < 6 and step4_ok and len(env.board) >= 4 and env.round_num < TOTAL_ROUNDS and env.upgrade_cost <= 11:
            for sc, s, card, eff_p, _cb in scored_cards:
                if sc < 95.0 or card.kind != "operator" or card.op_spec is None:
                    continue
                need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                if st["non_elite_counts"].get(card.name, 0) < need_m:
                    continue
                total_need = env.upgrade_cost + eff_p
                if env.money >= total_need and bool(mask[ACT_UPGRADE]):
                    self.last_reason = f"先捅 {env.level + 1} 本再合「{card.name}」抢高阶三选一！"
                    return ACT_UPGRADE
                deficit = total_need - env.money
                if 0 < deficit <= 5:
                    liquid = self._liquid_bench_gold(env, mask, target, st, urgent=True)
                    if liquid >= deficit:
                        sell_act = self._find_bank_or_expendable_sell(env, mask, target, st, urgent=True)
                        if sell_act is not None:
                            u = env.bench[sell_act - ACT_SELL_START]
                            self.last_reason = f"卖「{u.spec.name}」凑钱先升 {env.level + 1} 本再合「{card.name}」"
                            return sell_act

        # ── Step 5: 理财神器与正现金流电表套利优先秒抢（玩偶/文档/印币卡绝不放过）──
        for sc, s, card, eff_p, can_buy_now in scored_cards:
            if sc < 140.0:
                break
            if can_buy_now:
                if card.kind == "operator" and card.op_spec is not None:
                    self._record_post_buy_arb(env, card.op_spec, eff_p, target, st)
                self.last_reason = f"血狼秒抢神器/印钞「{card.name}」(sc={sc:.0f}, {eff_p}g)"
                return ACT_BUY_START + s
            if env.money >= eff_p and card.kind == "operator" and not st["free_space"]:
                sell_act = self._find_expendable_bench_sell(env, mask, target, st, allow_bank=True, urgent=True)
                if sell_act is not None:
                    u = env.bench[sell_act - ACT_SELL_START]
                    self.last_reason = f"卖「{u.spec.name}」腾格秒抢「{card.name}」"
                    return sell_act
            deficit = eff_p - env.money
            if 0 < deficit <= 5:
                liquid = self._liquid_bench_gold(env, mask, target, st, urgent=True)
                if liquid >= deficit:
                    sell_act = self._find_bank_or_expendable_sell(env, mask, target, st, urgent=True)
                    if sell_act is not None:
                        u = env.bench[sell_act - ACT_SELL_START]
                        self.last_reason = f"卖「{u.spec.name}」凑钱秒抢「{card.name}」"
                        return sell_act

        # ── Step 6: 血狼核心「极速捅 5/6 本」主动抢升（含卖整备卡凑钱强升！）──
        upg_act = self._maybe_greed_upgrade(env, mask, target, st, scored_cards, cannot_mode)
        if upg_act is not None:
            return upg_act

        # ── Step 7: 高优卡购入（核心大核 / 投资人远见奇迹锚点 / 复奏星极吉星 / S级神装）──
        if env.round_num <= 4 and len(env.board) < min(5, env.round_num + 2):
            buy_floor = 14.0
        elif env.round_num >= 12:
            buy_floor = 16.0
        elif env.level >= 5:
            buy_floor = 22.0
        elif env.level == 4:
            buy_floor = 26.0
        else:
            buy_floor = 32.0
        for sc, s, card, eff_p, can_buy_now in scored_cards:
            if sc < buy_floor:
                break
            if can_buy_now:
                if cannot_mode >= 1 and (env.money - eff_p) < 5 and sc < 115.0:
                    continue
                if card.kind == "operator" and card.op_spec is not None:
                    self._record_post_buy_arb(env, card.op_spec, eff_p, target, st)
                self.last_reason = f"血狼购入「{card.name}」(sc={sc:.0f}, {eff_p}g)"
                return ACT_BUY_START + s
            if env.money >= eff_p and card.kind == "operator" and not st["free_space"] and sc >= 55.0:
                sell_act = self._find_expendable_bench_sell(env, mask, target, st, allow_bank=True, urgent=(sc >= 100.0))
                if sell_act is not None:
                    u = env.bench[sell_act - ACT_SELL_START]
                    self.last_reason = f"卖「{u.spec.name}」腾格买「{card.name}」"
                    return sell_act
            deficit = eff_p - env.money
            if 0 < deficit <= 5 and sc >= 88.0 and (cannot_mode == 0 or sc >= 125.0):
                liquid = self._liquid_bench_gold(env, mask, target, st, urgent=(sc >= 120.0))
                if liquid >= deficit:
                    sell_act = self._find_bank_or_expendable_sell(env, mask, target, st, urgent=(sc >= 120.0))
                    if sell_act is not None:
                        u = env.bench[sell_act - ACT_SELL_START]
                        self.last_reason = f"变现「{u.spec.name}」凑钱买「{card.name}」"
                        return sell_act

        # ── Step 8: 免费刷新白嫖（奇迹/奥斯塔）& 裁度首刷返 1 金 ──
        if bool(mask[ACT_REFRESH]):
            if env.free_refreshes > 0:
                if not (env.frozen and self._has_high_value_unaffordable_card(env, scored_cards, target, st)):
                    self.last_reason = f"免费刷新白嫖（余{env.free_refreshes}次）"
                    return ACT_REFRESH
            elif (
                env.strategy_id == "band_siracusa"
                and env.refreshes_this_round == 0
                and env.money >= env.refresh_cost
                and not (env.frozen and self._has_high_value_unaffordable_card(env, scored_cards, target, st))
            ):
                self.last_reason = "裁度首刷返1金白嫖刷新"
                return ACT_REFRESH

        # ── Step 9: 主动清理整备区废卡支援高本刷店 ──
        if env.round_num >= 6 and st["board_full"]:
            prune_min = 1 if env.round_num >= 14 else 2
            if len(env.bench) >= prune_min:
                prune_act = self._find_expendable_bench_sell(
                    env, mask, target, st, allow_bank=(env.round_num >= 14), urgent=False
                )
                if prune_act is not None:
                    u = env.bench[prune_act - ACT_SELL_START]
                    self.last_reason = f"变现整备「{u.spec.name}」(+{u.sell_value()}g)继续D牌"
                    return prune_act

        # ── Step 10: 高本疯狂 D 牌（严格禁止 Lv<=3 付费刷店！）──
        ref_act = self._maybe_greed_refresh(env, mask, target, st, scored_cards, cannot_mode)
        if ref_act is not None:
            return ref_act

        # ── Step 11: 战前穿戴背包全部有效装备 ──
        eq_act = self._pick_equip_action(env, mask, target, st, force=True)
        if eq_act is not None:
            return eq_act

        # ── Step 12: 「零废金」尾款跨回合存银行（褐果/波登可/1g卡/温蒂/尾款升本）──
        if cannot_mode == 0 and env.money > 0:
            rescue_act = self._rescue_leftover_gold(env, mask, target, st, scored_cards)
            if rescue_act is not None:
                return rescue_act

        # ── Step 13: 冻结买不起的超核心卡 / 玩偶 ──
        if (
            env.round_num < TOTAL_ROUNDS
            and (not env.frozen)
            and bool(mask[ACT_FREEZE])
            and self._has_high_value_unaffordable_card(env, scored_cards, target, st)
        ):
            self.last_reason = "冻结商店保留高优核心/玩偶"
            return ACT_FREEZE

        self.last_reason = f"血狼休整完毕(R{env.round_num} L{env.level} HP{env.hp} 余{env.money}g 核={target})"
        return ACT_END_BALANCED

    # =========================================================================
    # 子模块实现：极速捅 5/6 本 / 电表秒卖 / 刷新 / 穿装 / 存钱 / 整备保护
    # =========================================================================
    def _record_post_buy_arb(
        self,
        env: StrongholdRLEnv,
        op: OperatorSpec,
        eff_price: int,
        target: str,
        st: dict[str, Any],
    ) -> None:
        """若购入的是电表套利卡且将进入整备区，标记待下拍秒卖回笼资金；否则标记本回合已买防 Step 9 误卖。"""
        if not st["board_full"]:
            return
        if target in op.core_covenants and op.name not in st["elite_names"]:
            self._bought_non_arb_this_round.add(op.name)
            return
        net_cash, free_ref_gain, equip_gain, fs_gold_ev = self._compute_arbitrage_metrics(env, op, eff_price, st)
        is_arb = (
            net_cash >= 0.0
            or (st["inv_mult"] >= 2 and (free_ref_gain >= 2.0 or equip_gain >= 2.0 or op.name == "锡人"))
            or (op.name in ARBITRAGE_FLIP_OPS and op.name not in st["owned_names"])
        )
        if is_arb and op.name not in (INVESTOR_OPS - {"锡人"}):
            self._pending_arb_sells[op.name] = self._pending_arb_sells.get(op.name, 0) + 1
        elif op.name not in (TELEPORT_FLIP_OPS | {"伊桑", "吉星"}):
            self._bought_non_arb_this_round.add(op.name)

    def _maybe_greed_upgrade(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        scored_cards: list[tuple[float, int, ShopCard, int, bool]],
        cannot_mode: int,
    ) -> int | None:
        if env.level >= 6 or env.round_num >= TOTAL_ROUNDS:
            return None

        r = env.round_num
        lv = env.level
        uc = env.upgrade_cost
        board_n = len(env.board)
        hp = env.hp
        elites = st["board_elites"]
        t_cnt = st["target_eff_count"]

        want = False
        max_cost = 0
        urgent_sell_for_upg = False

        if lv == 1:
            if (r == 2 and board_n >= 2 and uc <= 4) or (r >= 3 and uc <= 5):
                want = True
                max_cost = 5
        elif lv == 2:
            if (r == 3 and env.strategy_id == "band_lmlee" and env.money >= uc + 6) or (r >= 4 and board_n >= 4) or (r >= 5 and board_n >= 3):
                want = True
                max_cost = 8
                urgent_sell_for_upg = r >= 5
        elif lv == 3:
            if (r == 5 and board_n >= 5 and hp >= 16 and uc <= 7) or (r >= 6 and board_n >= 6) or (r >= 7 and board_n >= 4):
                want = True
                max_cost = 10
                urgent_sell_for_upg = r >= 7
        elif lv == 4:
            # 精锐驱动火箭冲 5 本：彻底杜绝 0 精锐裸升稀释低阶卡池！
            if (
                (elites >= 2 and r >= 8)
                or (elites >= 1 and t_cnt >= 6 and r >= 10 and uc <= 8)
                or uc <= 5
            ):
                want = True
                max_cost = 11 if elites >= 2 else 8
                urgent_sell_for_upg = elites >= 2 and r >= 9
        elif lv == 5:
            # 高本捅穿 6 本收割真神！
            if (
                (t_cnt >= 6 and elites >= 3 and r >= 11 and uc <= 10)
                or (elites >= 4 and r >= 10 and uc <= 12)
                or (r >= 12 and elites >= 2 and uc <= 6)
            ):
                want = True
                max_cost = 12 if elites >= 4 else 10
                urgent_sell_for_upg = elites >= 3 and r >= 11

        if not want or uc > max_cost:
            return None

        # 坎诺特前期利息保护（仅在 R1-R5 且费用偏高时略微保 5g 利息，R6+ 照样强冲！）
        if cannot_mode >= 1 and r <= 5 and (env.money - uc) < 5 and uc > 3:
            return None

        if bool(mask[ACT_UPGRADE]):
            self.last_reason = f"血狼硬捅 L{lv}->L{lv + 1}！(R{r}, 费{uc}g, 精锐={elites}, 核={t_cnt})"
            return ACT_UPGRADE

        # 差 1..5 块钱直接卖整备卡凑钱强升本！
        deficit = uc - env.money
        if 0 < deficit <= 5 and (cannot_mode == 0 or r >= 6):
            liquid = self._liquid_bench_gold(env, mask, target, st, urgent=urgent_sell_for_upg)
            if liquid >= deficit:
                sell_act = self._find_bank_or_expendable_sell(env, mask, target, st, urgent=urgent_sell_for_upg)
                if sell_act is not None:
                    u = env.bench[sell_act - ACT_SELL_START]
                    self.last_reason = f"卖「{u.spec.name}」(+{u.sell_value()}g)强凑钱升 {lv + 1} 本！"
                    return sell_act
        return None

    def _find_greed_flip_sell(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
    ) -> int | None:
        if not env.bench:
            return None

        # 0. 跨回合存钱银行开局立刻变现
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if u.elite or u.equips or not bool(mask[act]):
                continue
            nm = u.spec.name
            if nm in LOSSLESS_BANK_OPS and target not in u.effective_covenants():
                stored_r = self._banked_in_round.get(nm, 0)
                if stored_r > 0 and stored_r < env.round_num:
                    self._banked_in_round.pop(nm, None)
                    self.last_reason = f"银行取款变现「{nm}」(+{u.sell_value()}g)"
                    return act

        # 1. 精锐吉星秒卖领 V 阶干员！普通吉星仅在 R13+ 或缺格时卖
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if u.spec.name == "吉星" and (not u.equips) and bool(mask[act]):
                if u.elite:
                    self.last_reason = "秒卖精锐「吉星」白嫖 V 阶干员三选一！"
                    return act
                if env.round_num >= 13 or st["bench_free"] <= 1 or env.level <= 2:
                    if not (st["mir_open"] and st["mir_cnt"] == 2 and env.round_num <= 12):
                        self.last_reason = "即卖「吉星」领免费招募"
                        return act

        # 2. 伊桑定向洗本家高阶核心
        if env.level >= 2 and self._ethan_flips_this_round < 6:
            if env.ethan_virtual_covenant() == target:
                for idx, u in enumerate(env.bench):
                    act = ACT_SELL_START + idx
                    if u.spec.name == "伊桑" and (not u.elite) and (not u.equips) and bool(mask[act]):
                        self._ethan_flips_this_round += 1
                        self.last_reason = f"秒卖「伊桑」洗 L{env.level}【{target}】大核！"
                        return act

        # 3. 褐果 / 波登可即卖跨回合传送 +1g
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if (
                u.spec.name in TELEPORT_FLIP_OPS
                and (not u.elite)
                and (not u.equips)
                and target not in u.effective_covenants()
                and bool(mask[act])
            ):
                self.last_reason = f"即卖「{u.spec.name}」下回合提前存款 +1g"
                return act

        # 4. 成长银行海沫(4g)/宴(3g) 养满即收割！
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if u.elite or u.equips or not bool(mask[act]):
                continue
            if u.spec.name == "海沫" and u.sell_value() >= 4 and target not in u.effective_covenants():
                self.last_reason = "收割满价「海沫」(+4g 净赚 +1g)！"
                return act
            if u.spec.name == "宴" and u.sell_value() >= 3 and env.round_num >= 7 and target not in u.effective_covenants():
                self.last_reason = "收割满价「宴」(+3g 零损)"
                return act

        # 5. 电表倒转待秒卖队列（诗怀雅/乌有/奥斯塔/缪尔赛思/承曦格雷伊/锡人/远见白嫖卡）
        if self._arb_flips_this_round < 18:
            for idx, u in enumerate(env.bench):
                act = ACT_SELL_START + idx
                if u.equips or not bool(mask[act]):
                    continue
                nm = u.spec.name
                if self._pending_arb_sells.get(nm, 0) > 0 and not self._is_protected_trinity_anchor(u, st, env.round_num):
                    self._pending_arb_sells[nm] -= 1
                    self._arb_flips_this_round += 1
                    self.last_reason = f"电表倒转秒卖「{nm}」(+{u.sell_value()}g)"
                    return act

        # 6. 非核心一次性 <获得时> 工具卡回笼（不破坏三位一体锚点）
        if self._arb_flips_this_round < 18:
            for idx, u in enumerate(env.bench):
                act = ACT_SELL_START + idx
                if u.elite or u.equips or not bool(mask[act]):
                    continue
                nm = u.spec.name
                if nm in ARBITRAGE_FLIP_OPS and target not in u.effective_covenants():
                    if not self._is_protected_trinity_anchor(u, st, env.round_num):
                        if st["non_elite_counts"].get(nm, 0) == 1:
                            self._arb_flips_this_round += 1
                            self.last_reason = f"倒转回笼工具卡「{nm}」(+{u.sell_value()}g)"
                            return act

        # 7. R14-R15 决战全员清仓梭哈！卖光所有非主阵营整备挂件（含投资人/远见/奇迹/银行）
        if env.round_num >= 14:
            for idx, u in enumerate(env.bench):
                act = ACT_SELL_START + idx
                if u.equips or not bool(mask[act]):
                    continue
                if target in u.effective_covenants() or "调和" in u.effective_covenants():
                    continue
                if not u.elite:
                    self.last_reason = f"决赛 R{env.round_num} 全员清仓卖「{u.spec.name}」(+{u.sell_value()}g)梭哈！"
                    return act
        return None

    def _is_protected_trinity_anchor(self, u: UnitInst, st: dict[str, Any], round_num: int) -> bool:
        """保护 R1-R13 整备区维持 2 投资人 / 2 远见 / 2 奇迹 的最后锚点不被误卖。"""
        if round_num >= 14:
            return False
        nm = u.spec.name
        same_cnt = sum(1 for x in st["all_u"] if x.spec.name == nm)
        if same_cnt >= 2:
            return False
        covs = u.effective_covenants()
        if st["inv_open"] and "投资人" in covs and st["inv_cnt"] <= 2:
            return True
        if st["fs_open"] and "远见" in covs and st["fs_cnt"] <= 2:
            return True
        if st["mir_open"] and "奇迹" in covs and st["mir_cnt"] <= 2:
            return True
        return False

    def _maybe_greed_refresh(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        scored_cards: list[tuple[float, int, ShopCard, int, bool]],
        cannot_mode: int,
    ) -> int | None:
        if not bool(mask[ACT_REFRESH]):
            return None
        if env.frozen and self._has_high_value_unaffordable_card(env, scored_cards, target, st):
            return None

        # 血狼铁律：Lv <= 3 绝不付费刷店！钱全留着冲高本！
        if env.level <= 3:
            return None

        # 坎诺特在守息期不付费刷店
        if cannot_mode >= 1 and (env.money - env.refresh_cost) < 5:
            return None

        # 统计整备区正在等待合精锐的本家对子数
        target_pairs_waiting = sum(
            1 for nm, cnt in st["non_elite_counts"].items()
            if cnt >= 2 and nm not in st["elite_names"]
            and any(u.spec.name == nm and target in u.effective_covenants() for u in st["all_u"])
        )

        # L4 积极搜 6 核与 2+ 精锐触发火箭升 5 本；L5/L6 全力狂 D！
        if env.level == 4:
            if (
                env.money >= env.refresh_cost + 2
                or ((st["target_eff_count"] < 6 or target_pairs_waiting >= 2) and env.money >= env.refresh_cost + 1)
                or (env.round_num >= 12 and env.money >= env.refresh_cost)
            ):
                self.last_reason = f"L4 以合养本搜核/精锐刷新({env.money}g)"
                return ACT_REFRESH
            return None

        # L5 / L6：有钱就猛刷，追 6 核 / 精锐大 C / 缪尔赛思 / 投资人电表！
        min_keep = 0 if env.round_num >= 12 else (1 if target_pairs_waiting >= 2 else 2)
        if env.money >= env.refresh_cost + min_keep:
            self.last_reason = f"L{env.level} 高本狂 D 电表搜核(余{env.money}g)"
            return ACT_REFRESH
        return None

    def _maybe_sell_toxic_equip(self, env: StrongholdRLEnv, mask: np.ndarray) -> int | None:
        if not env.equip_bag or not bool(mask[ACT_SELL_EQUIP]):
            return None
        for eq_i in env.equip_bag:
            if eq_i.spec.name in TOXIC_EQUIPS or eq_i.spec.n_no_heal or eq_i.spec.n_block < 0 or eq_i.spec.n_hp < 0:
                self.last_reason = f"销毁背包毒装「{eq_i.spec.name}」"
                return ACT_SELL_EQUIP
        return None

    def _pick_equip_action(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        *,
        force: bool = False,
    ) -> int | None:
        if not env.equip_bag:
            return None
        can_dps = bool(mask[ACT_EQUIP_DPS])
        can_tank = bool(mask[ACT_EQUIP_TANK])
        if not can_dps and not can_tank:
            return None

        # 过滤变形同构体（无配套转职装时暂留背包等配套）
        best_dps: EquipInst | None = None
        best_tank: EquipInst | None = None
        for eq_i in env.equip_bag:
            nm = eq_i.spec.name
            if nm in TOXIC_EQUIPS:
                continue
            if nm == "变形同构体":
                has_partner = any(TRANSFORM_EQUIP_COVENANT.get(en) == target for en in st["all_eq_names"])
                if not has_partner and not force:
                    continue
            if nm in TANK_PREFER_EQUIPS:
                best_tank = eq_i
            else:
                best_dps = eq_i

        if best_dps is not None and can_dps:
            self.last_reason = f"穿戴输出神装「{best_dps.spec.name}」"
            return ACT_EQUIP_DPS
        if best_tank is not None and can_tank:
            self.last_reason = f"穿戴防御神装「{best_tank.spec.name}」"
            return ACT_EQUIP_TANK
        if force and can_dps:
            self.last_reason = "战前清空背包穿戴装备"
            return ACT_EQUIP_DPS
        return None

    def _rescue_leftover_gold(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        scored_cards: list[tuple[float, int, ShopCard, int, bool]],
    ) -> int | None:
        # 1. 优先买褐果 / 波登可即卖传 +1g 至下回合，或买 1g/3g 零损银行跨回合存钱！
        if env.round_num < TOTAL_ROUNDS and st["board_full"] and st["bench_free"] >= 1:
            for sc, s, card, eff_p, can_buy in scored_cards:
                if not can_buy or card.kind != "operator" or card.op_spec is None:
                    continue
                if card.name in TELEPORT_FLIP_OPS and eff_p <= env.money:
                    self.last_reason = f"尾款买「{card.name}」准备传 +1g 至下回合"
                    return ACT_BUY_START + s
                if card.name in LOSSLESS_BANK_OPS and eff_p <= env.money and self._pure_zero_flips_this_round < 3:
                    self._banked_in_round[card.name] = env.round_num
                    self._pure_zero_flips_this_round += 1
                    self.last_reason = f"尾款跨回合存银行「{card.name}」({eff_p}g)"
                    return ACT_BUY_START + s

        # 2. 尾款买有效 1g 装备 / 身份牌
        for sc, s, card, eff_p, can_buy in scored_cards:
            if not can_buy or card.kind != "equipment" or card.eq_spec is None:
                continue
            if card.name in TOXIC_EQUIPS or card.name in NOOP_SHOP_EQUIPS or card.eq_spec.is_coin:
                continue
            if card.eq_spec.is_id_card or (
                (card.name in ONE_GOLD_VALUE_EQUIPS or sc > 0.0)
                and (st["open_equip_slots"] > 0 or card.name in st["non_elite_eq_names"])
            ):
                self.last_reason = f"尾款顺手拿装备「{card.name}」({eff_p}g)"
                return ACT_BUY_START + s

        # 3. 尾款顺手拿正收益干员或本家卡
        for sc, s, card, eff_p, can_buy in scored_cards:
            if not can_buy or card.kind != "operator" or card.op_spec is None:
                continue
            if sc > 8.0 or (target in card.op_spec.core_covenants and st["bench_free"] >= 1):
                self.last_reason = f"尾款购入「{card.name}」防废金({eff_p}g)"
                return ACT_BUY_START + s

        # 4. 尾款花不掉：高本优先刷一次看下回合冻结目标；否则能升本就升本防清零！
        if env.round_num < TOTAL_ROUNDS and env.level < 6 and bool(mask[ACT_UPGRADE]):
            self.last_reason = f"尾款顺手捅升 {env.level + 1} 本防清零({env.upgrade_cost}g)"
            return ACT_UPGRADE

        if (
            env.level >= 4
            and env.money >= env.refresh_cost
            and env.round_num < TOTAL_ROUNDS
            and bool(mask[ACT_REFRESH])
            and not (env.frozen and self._has_high_value_unaffordable_card(env, scored_cards, target, st))
        ):
            self.last_reason = f"尾款余 {env.money}g 刷一发看冻结目标"
            return ACT_REFRESH

        return None

    def _has_high_value_unaffordable_card(
        self,
        env: StrongholdRLEnv,
        scored_cards: list[tuple[float, int, ShopCard, int, bool]],
        target: str,
        st: dict[str, Any],
    ) -> bool:
        for sc, _s, card, eff_p, _cb in scored_cards:
            if eff_p <= env.money:
                continue
            if card.name in ("人事部文档", "精打细算玩偶", "见钱眼开玩偶", "魔王", "拟态物质", "天马之枪", "天马之盔"):
                return True
            if card.kind == "operator" and card.op_spec is not None:
                need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                if st["non_elite_counts"].get(card.name, 0) >= need_m and sc >= 75.0:
                    return True
                if sc >= 82.0:
                    return True
            elif card.kind == "equipment" and sc >= 75.0:
                return True
        return False

    # =========================================================================
    # 整备区变现优先级管理（严格保护带装 / 6核唯一 / 三位一体锚点）
    # =========================================================================
    def _bench_unit_keep_priority(
        self,
        env: StrongholdRLEnv,
        u: UnitInst,
        target: str,
        st: dict[str, Any],
    ) -> tuple[int, float]:
        name = u.spec.name
        is_target = target in u.effective_covenants()
        is_harmony = "调和" in u.effective_covenants()
        same_cnt = sum(1 for x in st["all_u"] if x.spec.name == name)

        if u.equips:
            return (5, 500.0 + u.combat_power)
        if name in self._bought_non_arb_this_round and env.round_num < 14:
            return (4, 340.0 + u.spec.tier * 10.0)
        if is_harmony:
            return (5, 460.0 + u.combat_power)
        if u.elite and is_target:
            return (5, 420.0 + u.spec.tier * 20.0)
        if is_target and same_cnt == 1 and st["target_eff_count"] <= 6:
            return (5, 360.0 + u.spec.tier * 15.0)
        if self._is_protected_trinity_anchor(u, st, env.round_num):
            return (4, 300.0)
        if u.spec.is_healer and st["healer_count"] <= 1 and not st["has_touch"]:
            return (4, 280.0)

        # 0 级：随时可卖变现的银行卡与成长卡
        if name in LOSSLESS_BANK_OPS and not u.elite:
            if (not is_target) or same_cnt >= 2 or st["target_eff_count"] > 6:
                return (0, -float(u.sell_value()))
        if name in GROWTH_BANK_OPS and not u.elite and (not is_target or st["target_eff_count"] > 6):
            return (0, 2.0 - float(u.sell_value()) * 0.5)

        # 保护正在攒 3 张的吉星与复奏星极
        if name == "吉星" and not u.elite and st["non_elite_counts"].get("吉星", 0) >= 2 and env.round_num <= 12:
            return (4, 270.0)
        if name in TWO_MERGE_ELITE_OPS and not u.elite and env.strategy_id == "band_bonus" and env.round_num <= 12:
            return (3, 180.0)

        if is_target:
            if name in st["elite_names"] and not u.elite:
                return (1, 14.0 + u.spec.tier * 2.0)
            if st["non_elite_counts"].get(name, 0) >= 2:
                return (4, 260.0 + u.spec.tier * 20.0)
            return (3, 120.0 + u.spec.tier * 15.0)

        if u.elite:
            # 非本家精锐星极在缺格/凑升本钱时可卖掉继续滚下一波
            if name in TWO_MERGE_ELITE_OPS and env.round_num >= 7:
                return (2, 40.0)
            return (3, 140.0 + u.spec.tier * 10.0)
        if st["non_elite_counts"].get(name, 0) >= 2 and u.spec.tier >= 3 and env.round_num < 14:
            return (2, 75.0 + u.spec.tier * 10.0)
        return (1, float(u.spec.tier) * 5.0 + u.combat_power * 0.1)

    def _liquid_bench_gold(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        *,
        urgent: bool = False,
    ) -> int:
        max_lvl = 2 if urgent else 1
        total = 0
        for idx, u in enumerate(env.bench):
            if not bool(mask[ACT_SELL_START + idx]):
                continue
            lvl, _ = self._bench_unit_keep_priority(env, u, target, st)
            if lvl <= max_lvl:
                total += int(u.sell_value())
        return total

    def _find_bank_or_expendable_sell(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        *,
        urgent: bool = False,
    ) -> int | None:
        max_lvl = 2 if urgent else 1
        best_act: int | None = None
        best_key: tuple[int, float, int] | None = None
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if not bool(mask[act]):
                continue
            lvl, sub = self._bench_unit_keep_priority(env, u, target, st)
            if lvl > max_lvl:
                continue
            key = (lvl, sub, idx)
            if best_key is None or key < best_key:
                best_key = key
                best_act = act
        return best_act

    def _find_expendable_bench_sell(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        target: str,
        st: dict[str, Any],
        *,
        allow_bank: bool = True,
        urgent: bool = False,
    ) -> int | None:
        max_lvl = 3 if urgent else 1
        best_act: int | None = None
        best_key: tuple[int, float, int] | None = None
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if not bool(mask[act]):
                continue
            lvl, sub = self._bench_unit_keep_priority(env, u, target, st)
            if (not allow_bank) and lvl == 0:
                continue
            if lvl > max_lvl:
                continue
            key = (lvl, sub, idx)
            if best_key is None or key < best_key:
                best_key = key
                best_act = act
        return best_act
