"""定向检索（简易通讯机 / 寻呼模块 / 人事部记录）与伊桑售出机制正反回归测试。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_PICK_STRAT_START,
    ACT_REFRESH,
    ACT_SELL_START,
    BENCH_CAPACITY,
    NUM_ACTIONS,
    RECRUITMENT_ITEMS,
    SHOP_SLOTS,
    SHOP_SLOTS_BY_LEVEL,
    V7_NUM_ACTIONS,
    EquipInst,
    ShopCard,
    StrongholdRLEnv,
    UnitInst,
    get_equipment_price,
)
from recruitment import choose_recruitment_target


DATA_DIR = Path(__file__).resolve().parent / "data"


def _make_rest_env(
    *,
    seed: int = 101,
    level: int = 5,
    focus_faction: str | None = None,
    enable_tile_placement: bool = False,
    enable_v8_obs: bool = False,
    strategy_id: str = "band_amiya",
) -> StrongholdRLEnv:
    env = StrongholdRLEnv(
        data_dir=DATA_DIR,
        seed=seed,
        focus_faction=focus_faction,
        enable_tile_placement=enable_tile_placement,
        enable_v8_obs=enable_v8_obs,
    )
    env.reset(seed=seed)
    env.in_strategy_pick = False
    env.strategy_id = strategy_id
    env.level = level
    env.money = 20
    env.board = []
    env.bench = []
    env.equip_bag = []
    env.pending_recruitment_items = []
    env.banned_core = set()
    env.banned_add = set()
    env.allowed_ops_by_tier = {
        t: [op for op in env.catalog.ops_by_tier[t] if not op.is_diy]
        for t in range(1, 7)
    }
    env.card_pool = {
        op.name: 25
        for t in range(1, 7)
        for op in env.allowed_ops_by_tier[t]
    }
    return env


class RecruitmentMechanicsTests(unittest.TestCase):
    def test_data_catalog_recruitment_items_and_no_radio(self) -> None:
        """按装备表核对检索物品，同时保留人事部文档的独立扩容能力。"""
        eq_doc = json.loads((DATA_DIR / "equipment.json").read_text(encoding="utf-8"))
        by_name = {item["name"]: item for item in eq_doc["equipment"]}
        self.assertEqual(RECRUITMENT_ITEMS, frozenset({"简易通讯机", "寻呼模块", "人事部记录"}))
        self.assertIn("随机获得1名拥有该干员第一盟约的干员", by_name["简易通讯机"]["normal"]["effectDescription"])
        self.assertIn("随机获得2名拥有该干员第一盟约的干员", by_name["简易通讯机"]["elite"]["effectDescription"])
        self.assertIn("至多3名拥有该干员第一盟约的干员", by_name["寻呼模块"]["normal"]["effectDescription"])
        self.assertEqual(by_name["寻呼模块"]["elite"]["effectDescription"], "")
        self.assertIn("立刻特殊刷新1次调度中心", by_name["人事部记录"]["normal"]["effectDescription"])
        self.assertEqual(by_name["人事部记录"]["elite"]["effectDescription"], "")
        self.assertIn("最大可部署人数变为9", by_name["人事部文档"]["normal"]["effectDescription"])

        self.assertTrue(RECRUITMENT_ITEMS.issubset(by_name))
        self.assertNotIn("电台", by_name)

        env = _make_rest_env(seed=102)
        env.board = [UnitInst(env.catalog.operators["灰喉"])]
        with self.assertRaises(ValueError):
            env.use_recruitment_item("电台")
        with self.assertRaises(ValueError):
            env.use_recruitment_item("人事部文档")

        # 人事部文档仍是独立扩容，不进入定向检索逻辑
        self.assertEqual(env.deploy_cap, 8)
        env._acquire_equipment(env.catalog.equipments["人事部文档"])
        self.assertEqual(env.deploy_cap, 9)
        self.assertEqual(env.pending_recruitment_items, [])

    def test_first_covenant_order_core_then_additional_and_no_core(self) -> None:
        """第一盟约按数据实际顺序（核心后附加），无核心干员取首个附加盟约，且不误用最强/最高人数。"""
        env = _make_rest_env(seed=103, level=6)
        # 伺夜: core=('叙拉古',), add=('精准',) -> 第一盟约 叙拉古
        # 逻各斯: core=(), add=('奥术', '远见') -> 第一盟约 奥术（纯附加盟约）
        # 场上再放 3 名高战力维多利亚精锐（人数最多且战力最强），显式指定逻各斯时仍必须只抽「奥术」
        vigil = UnitInst(env.catalog.operators["伺夜"])
        logos = UnitInst(env.catalog.operators["逻各斯"])
        vic_ops = [o for o in env.allowed_ops_by_tier[5] if "维多利亚" in o.core_covenants][:1] + [
            o for o in env.allowed_ops_by_tier[4] if "维多利亚" in o.core_covenants
        ][:2]
        env.board = [UnitInst(o, elite=True) for o in vic_ops] + [vigil, logos]
        self.assertEqual(env._unit_first_covenant(vigil), "叙拉古")
        self.assertEqual(env._unit_first_covenant(logos), "奥术")

        before_len = len(env._all_units())
        ok = env.use_recruitment_item("简易通讯机", target=logos)
        self.assertTrue(ok)
        self.assertEqual(len(env._all_units()), before_len + 1)
        new_units = [u for u in env._all_units() if u not in ([vigil, logos] + [x for x in env.board if x.elite])]
        self.assertEqual(len(new_units), 1)
        self.assertIn("奥术", new_units[0].spec.all_covenants)
        self.assertLessEqual(new_units[0].spec.tier, env.level)

        # 显式指定伺夜 -> 必须按其第一盟约「叙拉古」而不是附加盟约「精准」或人数最多的「维多利亚」
        before_names = [u.spec.name for u in env._all_units()]
        ok2 = env.use_recruitment_item("简易通讯机", target=vigil)
        self.assertTrue(ok2)
        after_names = [u.spec.name for u in env._all_units()]
        self.assertEqual(len(after_names), len(before_names) + 1)
        # 找新增的那个单位
        added_name = None
        tmp = list(before_names)
        for nm in after_names:
            if nm in tmp:
                tmp.remove(nm)
            else:
                added_name = nm
                break
        self.assertIsNotNone(added_name)
        self.assertIn("叙拉古", env.catalog.operators[added_name].all_covenants)

    def test_auto_target_uses_recruitment_api_and_never_fakes_unowned_focus(self) -> None:
        """无对应持有者时不假装可定向 focus_faction；有合法持有者时与 recruitment.choose_recruitment_target 一致。"""
        # 1) focus_faction='乌萨斯'，但场上只有「灰喉」（第一盟约=精准），绝不能偷抽乌萨斯！
        env = _make_rest_env(seed=104, level=4, focus_faction="乌萨斯")
        grey = UnitInst(env.catalog.operators["灰喉"])
        env.board = [grey]
        self.assertIs(choose_recruitment_target(env, "简易通讯机", env._all_units()), grey)

        env._acquire_equipment(env.catalog.equipments["简易通讯机"])
        self.assertEqual(len(env._all_units()), 2)
        drawn = next(u for u in env._all_units() if u is not grey)
        self.assertIn("精准", drawn.spec.all_covenants)

        # 2) 显式传入一个未拥有的乌萨斯 UnitInst，必须拒绝而不假装拥有
        fake_ursus = UnitInst(env.catalog.operators["折桠"])
        pool_before = dict(env.card_pool)
        count_before = len(env._all_units())
        self.assertFalse(env.use_recruitment_item("简易通讯机", target=fake_ursus))
        self.assertFalse(env.use_recruitment_item("寻呼模块", target=fake_ursus))
        self.assertFalse(env.use_recruitment_item("人事部记录", target=fake_ursus))
        self.assertEqual(len(env._all_units()), count_before)
        self.assertEqual(env.card_pool, pool_before)
        self.assertFalse(env.in_promo_shop)

    def test_no_legal_recipient_stores_pending_merges_and_fires_later(self) -> None:
        """拿到定向道具时无合法接收者：不向错误盟约随机抽，暂存待用；2 件普通通讯机合进阶；后续入队或显式使用可控触发。"""
        # 场景 A：空阵容拿到 2 件简易通讯机 -> 自动合进阶版并留在 pending_recruitment_items
        env = _make_rest_env(seed=105, level=4, focus_faction="乌萨斯")
        comm = env.catalog.equipments["简易通讯机"]
        merged1, _ = env._acquire_equipment(comm)
        self.assertFalse(merged1)
        self.assertEqual(len(env._all_units()), 0)
        self.assertEqual(len(env.pending_recruitment_items), 1)
        self.assertFalse(env.pending_recruitment_items[0].elite)

        merged2, _ = env._acquire_equipment(comm)
        self.assertTrue(merged2)
        self.assertEqual(len(env._all_units()), 0)
        self.assertEqual(len(env.pending_recruitment_items), 1)
        self.assertTrue(env.pending_recruitment_items[0].elite)

        # 手动放入灰喉后，显式消费待用进阶通讯机 -> 精准抽 2 名
        grey = UnitInst(env.catalog.operators["灰喉"])
        env.board = [grey]
        self.assertTrue(env.use_pending_recruitment_item(0, target=grey))
        self.assertEqual(env.pending_recruitment_items, [])
        added = [u for u in env._all_units() if u is not grey]
        self.assertEqual(len(added), 2)
        for u in added:
            self.assertIn("精准", u.spec.all_covenants)
            self.assertLessEqual(u.spec.tier, env.level)

        # 场景 B：仅有第一盟约被禁用的干员 -> 寻呼模块暂存不消耗；通过 step 买进合法干员后自动打开寻呼模块
        env2 = _make_rest_env(seed=106, level=4)
        env2.banned_add.add("精准")
        env2.board = [UnitInst(env2.catalog.operators["灰喉"])]
        env2._acquire_equipment(env2.catalog.equipments["寻呼模块"])
        self.assertFalse(env2.in_promo_shop)
        self.assertEqual(len(env2.pending_recruitment_items), 1)
        self.assertEqual(env2.pending_recruitment_items[0].spec.name, "寻呼模块")

        # 商店放入一名合法的乌萨斯干员「折桠」，通过 step 买入后自动消耗暂存的寻呼模块并打开乌萨斯免费候选
        zheya = env2.catalog.operators["折桠"]
        env2.shop = [
            ShopCard(slot=0, kind="operator", name=zheya.name, tier=zheya.tier, price=2, op_spec=zheya),
            *[ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(1, SHOP_SLOTS)],
        ]
        env2.step(ACT_BUY_START + 0)
        self.assertEqual(env2.pending_recruitment_items, [])
        self.assertTrue(env2.in_promo_shop)
        cands = [c for c in env2.shop if not c.bought and c.name]
        self.assertTrue(1 <= len(cands) <= 3)
        self.assertTrue(all("乌萨斯" in c.op_spec.all_covenants for c in cands))

    def test_simple_communicator_normal_and_elite_pool_and_level_filters(self) -> None:
        """简易通讯机普通 1 抽 / 进阶 2 抽：受等级、禁用、有限卡池约束，进阶版抽空后绝不凭空补第 2 张。"""
        env = _make_rest_env(seed=107, level=2)
        zheya = UnitInst(env.catalog.operators["折桠"])  # 第一盟约：乌萨斯
        env.board = [zheya]
        # 清空除 1 张 1 阶乌萨斯外的所有乌萨斯卡池（并确认 3+ 阶即便有余量也不会被抽中）
        ursus_low = [o for t in (1, 2) for o in env.allowed_ops_by_tier[t] if "乌萨斯" in o.all_covenants]
        self.assertTrue(ursus_low)
        only_op = ursus_low[0]
        for o in ursus_low:
            env.card_pool[o.name] = 1 if o.name == only_op.name else 0

        # 进阶通讯机应抽 2 次，但 <=2 阶乌萨斯池总共仅剩 1 张 -> 只给 1 张并把余量扣至 0，绝不越阶或凭空补空卡
        ok = env.use_recruitment_item("简易通讯机", target=zheya, elite=True)
        self.assertTrue(ok)
        self.assertEqual(env.card_pool[only_op.name], 0)
        added = [u for u in env._all_units() if u is not zheya]
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0].spec.name, only_op.name)

        # 卡池归零后再次调用必须返回 False 且不再加人
        self.assertFalse(env.use_recruitment_item("简易通讯机", target=zheya, elite=False))
        self.assertEqual(len(env._all_units()), 2)

        # 正常有余量时，通过 EquipInst(..., elite=True) 入口严格抽 2 名同盟约 <=level 干员
        env2 = _make_rest_env(seed=108, level=3)
        target_u = UnitInst(env2.catalog.operators["伺夜"])
        env2.board = [target_u]
        comm_elite = EquipInst(spec=env2.catalog.equipments["简易通讯机"], elite=True)
        self.assertTrue(env2.use_recruitment_item(comm_elite, target=target_u))
        drawn2 = [u for u in env2._all_units() if u is not target_u]
        self.assertEqual(len(drawn2), 2)
        for u in drawn2:
            self.assertIn("叙拉古", u.spec.all_covenants)
            self.assertLessEqual(u.spec.tier, 3)

    def test_pager_module_real_choice_restore_less_than_3_and_action_mask(self) -> None:
        """寻呼模块：最多 3 个不同免费候选、模型真选低星而非自动高星、不足 3 张不补假槽位、选后恢复原商店、动作维不变。"""
        env = _make_rest_env(seed=109, level=5, enable_tile_placement=True)
        self.assertEqual(env.num_actions, V7_NUM_ACTIONS)

        target_u = UnitInst(env.catalog.operators["伺夜"])  # 叙拉古
        env.board = [target_u]
        pager = env.catalog.equipments["寻呼模块"]
        other_op = env.catalog.operators["灰喉"]
        env.shop = [
            ShopCard(slot=0, kind="operator", name=other_op.name, tier=other_op.tier, price=2, op_spec=other_op),
            ShopCard(slot=1, kind="operator", name="", tier=1, price=99, bought=True),
            ShopCard(slot=2, kind="operator", name=other_op.name, tier=other_op.tier, price=2, op_spec=other_op),
            ShopCard(slot=3, kind="operator", name="", tier=1, price=99, bought=True),
            ShopCard(slot=4, kind="operator", name="", tier=1, price=99, bought=True),
            ShopCard(slot=5, kind="equipment", name=pager.name, tier=pager.tier, price=get_equipment_price(pager), eq_spec=pager),
        ]
        money_before = env.money

        # 买入 slot 5 的寻呼模块 -> 扣 1 次钱并弹出至多 3 名不同免费的叙拉古候选，绝不自动选高星入队
        env.step(ACT_BUY_START + 5)
        self.assertEqual(env.money, money_before - get_equipment_price(pager))
        self.assertEqual(len(env._all_units()), 1)
        self.assertTrue(env.in_promo_shop)
        cands = [c for c in env.shop if not c.bought and c.name]
        self.assertEqual(len(cands), 3)
        self.assertEqual(len({c.name for c in cands}), 3)
        for c in cands:
            self.assertEqual(c.price, 0)
            self.assertLessEqual(c.tier, 5)
            self.assertIn("叙拉古", c.op_spec.all_covenants)

        mask = env.action_mask()
        self.assertEqual(mask.shape, (V7_NUM_ACTIONS,))
        allowed_actions = [a for a, ok in enumerate(mask) if ok]
        self.assertEqual(allowed_actions, [ACT_BUY_START + c.slot for c in cands])

        # 故意选择战力/等阶最低的候选，确认真正由模型决定而非旧高星自动规则
        lowest = min(cands, key=lambda c: (c.tier, c.op_spec.normal_power))
        money_mid = env.money
        env.step(ACT_BUY_START + lowest.slot)
        self.assertFalse(env.in_promo_shop)
        self.assertEqual(env.money, money_mid)
        added = [u for u in env._all_units() if u is not target_u]
        self.assertEqual([u.spec.name for u in added], [lowest.name])
        # 原商店恢复：slot 0 和 slot 2 仍未购，slot 5（刚买走的寻呼模块）保持已购
        self.assertEqual(env.shop[0].name, other_op.name)
        self.assertFalse(env.shop[0].bought)
        self.assertFalse(env.shop[2].bought)
        self.assertTrue(env.shop[5].bought)

        # 不足 3 张候选（仅保留 2 名不同干员有余量）：只开放 2 个槽位，绝不重复填充第 3 个
        env2 = _make_rest_env(seed=110, level=5)
        self.assertEqual(env2.num_actions, NUM_ACTIONS)
        t2 = UnitInst(env2.catalog.operators["灰喉"])  # 精准
        env2.board = [t2]
        prec_ops = env2._recruitment_pool_for_bond("精准")
        non_grey_prec = [o for o in prec_ops if o.name != "灰喉"]
        self.assertGreaterEqual(len(non_grey_prec), 2)
        keep_two = {non_grey_prec[0].name, non_grey_prec[1].name}
        for o in prec_ops:
            if o.name not in keep_two:
                env2.card_pool[o.name] = 0

        self.assertTrue(env2.use_recruitment_item("寻呼模块", target=t2))
        self.assertTrue(env2.in_promo_shop)
        open_cands = [c for c in env2.shop if not c.bought and c.name]
        self.assertEqual(len(open_cands), 2)
        self.assertEqual({c.name for c in open_cands}, keep_two)
        mask2 = env2.action_mask()
        self.assertTrue(mask2[ACT_BUY_START + 3])
        self.assertTrue(mask2[ACT_BUY_START + 4])
        self.assertFalse(mask2[ACT_BUY_START + 5])

        # 非法空槽（slot 5）被掩码拦截后，step 按环境既有契约自动重定向至首个合法免费候选（slot 3），绝不扣 99 金也不拿空卡
        m_before_bad = env2.money
        slot3_name = env2.shop[3].name
        env2.step(ACT_BUY_START + 5)
        self.assertEqual(env2.money, m_before_bad)
        self.assertFalse(env2.in_promo_shop)
        self.assertTrue(any(u.spec.name == slot3_name for u in env2._all_units()))

        # 再开一次 2 候选寻呼模块，显式选第 2 个合法候选 slot 4 正常入队并恢复原商店
        self.assertTrue(env2.use_recruitment_item("寻呼模块", target=t2))
        self.assertTrue(env2.in_promo_shop)
        slot4_name = env2.shop[4].name
        env2.step(ACT_BUY_START + 4)
        self.assertFalse(env2.in_promo_shop)
        self.assertTrue(any(u.spec.name == slot4_name for u in env2._all_units()))

    def test_pager_module_nested_promotion_step_limit_and_full_roster(self) -> None:
        """寻呼模块：选卡触发三合一嵌套晋升、已有晋升时排队不覆写、steps_this_round>=45 与满编满整备均不卡死。"""
        # 1) 在第 44 步买入寻呼模块（steps_this_round 到达 45），且选卡触发三合一 + 二重奏双晋升嵌套
        env = _make_rest_env(seed=111, level=4, strategy_id="band_bonus")
        zheya_spec = env.catalog.operators["折桠"]
        # 仅保留 1 名乌萨斯候选「折桠」，且场上已有 2 张普通折桠 -> 选它必触发三合一 + 2 次 T5 嵌套晋升
        for o in env._recruitment_pool_for_bond("乌萨斯"):
            if o.name != zheya_spec.name:
                env.card_pool[o.name] = 0
        env.board = [UnitInst(zheya_spec), UnitInst(zheya_spec)]
        pager = env.catalog.equipments["寻呼模块"]
        sentinel = env.catalog.operators["灰喉"]
        env.shop = [
            ShopCard(slot=0, kind="operator", name=sentinel.name, tier=sentinel.tier, price=2, op_spec=sentinel),
            *[ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(1, 5)],
            ShopCard(slot=5, kind="equipment", name=pager.name, tier=pager.tier, price=get_equipment_price(pager), eq_spec=pager),
        ]
        env.steps_this_round = 44

        # 第 45 步买寻呼模块
        env.step(ACT_BUY_START + 5)
        self.assertEqual(env.steps_this_round, 45)
        self.assertTrue(env.in_promo_shop)
        # 虽然 steps_this_round == 45，免费候选仍合法可点，绝不卡死
        mask = env.action_mask()
        self.assertTrue(mask[ACT_BUY_START + 3])
        self.assertFalse(mask[ACT_BUY_START + 4])
        self.assertFalse(mask[ACT_END_BALANCED])

        # 选折桠 -> 合成精锐并立刻进入第 1 次 T5 晋升（队列中还有二重奏第 2 次 T5 晋升）
        env.step(ACT_BUY_START + 3)
        self.assertTrue(any(u.spec.name == "折桠" and u.elite for u in env._all_units()))
        self.assertTrue(env.in_promo_shop)
        self.assertEqual(env._pending_promo_tiers, [4])
        promo1 = [c for c in env.shop if not c.bought and c.name]
        self.assertTrue(all(c.tier == 5 and c.price == 0 for c in promo1))

        # 选第 1 次晋升 -> 自动切到第 2 次 T5 晋升
        env.step(ACT_BUY_START + promo1[0].slot)
        self.assertTrue(env.in_promo_shop)
        self.assertEqual(env._pending_promo_tiers, [])
        promo2 = [c for c in env.shop if not c.bought and c.name]
        self.assertTrue(all(c.tier == 5 and c.price == 0 for c in promo2))

        # 选第 2 次晋升 -> 全部完成，恢复最初常规商店（slot 0 灰喉未购，slot 5 寻呼模块已购）
        env.step(ACT_BUY_START + promo2[0].slot)
        self.assertFalse(env.in_promo_shop)
        self.assertEqual(env.shop[0].name, sentinel.name)
        self.assertFalse(env.shop[0].bought)
        self.assertTrue(env.shop[5].bought)

        # 2) 已在晋升商店内再获得寻呼模块 -> 排队到当前晋升之后，绝不覆写正在进行的晋升选择
        env2 = _make_rest_env(seed=112, level=4)
        u_grey = UnitInst(env2.catalog.operators["灰喉"])
        env2.board = [u_grey]
        env2._open_promo_shop(base_level=3)
        promo_before = [c.name for c in env2.shop if not c.bought and c.name]
        self.assertTrue(env2.use_recruitment_item("寻呼模块", target=u_grey))
        # 当前商店仍保持原晋升候选
        self.assertEqual([c.name for c in env2.shop if not c.bought and c.name], promo_before)
        # 选完原晋升后，紧接着自动打开排队的精准寻呼模块
        env2.step(ACT_BUY_START + 3)
        self.assertTrue(env2.in_promo_shop)
        queued_cands = [c for c in env2.shop if not c.bought and c.name]
        self.assertTrue(queued_cands and all("精准" in c.op_spec.all_covenants for c in queued_cands))
        env2.step(ACT_BUY_START + queued_cands[0].slot)
        self.assertFalse(env2.in_promo_shop)

        # 3) 场上与整备区全满且候选不能三合一 -> 允许卖出整备区腾位后再选，不卡死
        env3 = _make_rest_env(seed=113, level=4)
        filler_ops = [o for o in env3.allowed_ops_by_tier[1] if "精准" not in o.all_covenants]
        grey_u = UnitInst(env3.catalog.operators["灰喉"])
        env3.board = [grey_u] + [UnitInst(filler_ops[i % len(filler_ops)]) for i in range(env3.deploy_cap - 1)]
        env3.bench = [UnitInst(filler_ops[i % len(filler_ops)]) for i in range(BENCH_CAPACITY)]
        # 仅留 1 名未拥有的精准干员避免可三合一
        other_prec = next(o for o in env3._recruitment_pool_for_bond("精准") if o.name != "灰喉")
        for o in env3._recruitment_pool_for_bond("精准"):
            if o.name != other_prec.name:
                env3.card_pool[o.name] = 0
        self.assertTrue(env3.use_recruitment_item("寻呼模块", target=grey_u))
        m_full = env3.action_mask()
        self.assertFalse(m_full[ACT_BUY_START + 3])
        self.assertTrue(m_full[ACT_SELL_START + 0])
        env3.step(ACT_SELL_START + 0)
        self.assertTrue(env3.in_promo_shop)
        self.assertTrue(env3.action_mask()[ACT_BUY_START + 3])
        env3.step(ACT_BUY_START + 3)
        self.assertFalse(env3.in_promo_shop)
        self.assertTrue(any(u.spec.name == other_prec.name for u in env3._all_units()))

    def test_hr_record_immediate_special_refresh_and_all_protections(self) -> None:
        """人事部记录：立刻特殊刷新优先目标第一盟约，受等级/卡池/禁用/锁店/免费刷新计数/不二次扣钱/已购槽位覆盖保护。"""
        env = _make_rest_env(seed=114, level=4)
        target_u = UnitInst(env.catalog.operators["伺夜"])  # 叙拉古
        env.board = [target_u]
        hr = env.catalog.equipments["人事部记录"]
        hr_price = get_equipment_price(hr)

        # 刻意设置：钱刚好只够买人事部记录（买完后 money=0）、锁店中、有 2 次免费刷新、已有已购槽位
        env.money = hr_price
        env.frozen = True
        env.freeze_toggles_this_shop = 1
        env.free_refreshes = 2
        env.paid_refreshes_this_round = 3
        env.refreshes_this_round = 5
        env.shop = [
            ShopCard(slot=0, kind="operator", name="灰喉", tier=1, price=2, bought=True, op_spec=env.catalog.operators["灰喉"]),
            ShopCard(slot=1, kind="operator", name="灰喉", tier=1, price=2, bought=True, op_spec=env.catalog.operators["灰喉"]),
            ShopCard(slot=2, kind="operator", name="灰喉", tier=1, price=2, bought=False, op_spec=env.catalog.operators["灰喉"]),
            ShopCard(slot=3, kind="operator", name="灰喉", tier=1, price=2, bought=True, op_spec=env.catalog.operators["灰喉"]),
            ShopCard(slot=4, kind="operator", name="灰喉", tier=1, price=2, bought=False, op_spec=env.catalog.operators["灰喉"]),
            ShopCard(slot=5, kind="equipment", name=hr.name, tier=hr.tier, price=hr_price, bought=False, eq_spec=hr),
        ]

        env.step(ACT_BUY_START + 5)

        # 1) 不二次扣钱、不扣也不加免费刷新、不改付费刷新计数、解除锁店且允许对新店重新锁店
        self.assertEqual(env.money, 0)
        self.assertEqual(env.free_refreshes, 2)
        self.assertEqual(env.paid_refreshes_this_round, 3)
        self.assertEqual(env.refreshes_this_round, 5)
        self.assertFalse(env.frozen)
        self.assertEqual(env.freeze_toggles_this_shop, 0)

        # 2) 已购槽位（含原本 bought=True 的 0/1/3 与刚买走人事部记录的 5 槽）全部被刷新为新的未购槽位
        open_slots = SHOP_SLOTS_BY_LEVEL[env.level]
        self.assertEqual(open_slots, 6)
        self.assertTrue(all((not c.bought) and bool(c.name) for c in env.shop[:open_slots]))
        self.assertEqual(env.shop[5].kind, "equipment")
        self.assertLessEqual(env.shop[5].tier, env.level)

        # 3) 干员槽全部 <=level，优先出现目标第一盟约「叙拉古」且不重复（L4 叙拉古可用干员 >=5）
        chess_cards = env.shop[: open_slots - 1]
        self.assertTrue(all(c.kind == "operator" and c.op_spec is not None for c in chess_cards))
        self.assertTrue(all(c.tier <= env.level for c in chess_cards))
        self.assertTrue(all("叙拉古" in c.op_spec.all_covenants for c in chess_cards))
        self.assertEqual(len({c.name for c in chess_cards}), len(chess_cards))

        # 4) 目标盟约卡池不足 5 名（仅剩 2 名不同干员）时，这 2 名必须全部出现，其余干员槽回退到合法未禁有余量 <=level 干员
        env2 = _make_rest_env(seed=115, level=3)
        grey_u = UnitInst(env2.catalog.operators["灰喉"])
        env2.board = [grey_u]
        prec_ops = env2._recruitment_pool_for_bond("精准")
        keep = {prec_ops[0].name, prec_ops[1].name}
        for o in prec_ops:
            if o.name not in keep:
                env2.card_pool[o.name] = 0
        env2.banned_core.add("乌萨斯")
        self.assertTrue(env2.use_recruitment_item("人事部记录", target=grey_u))
        open3 = SHOP_SLOTS_BY_LEVEL[3]  # 5 槽：4 干员 + 1 装备
        chess3 = env2.shop[: open3 - 1]
        self.assertTrue(env2.shop[5].bought)  # L3 第 6 槽仍关闭
        shown_names = {c.name for c in chess3}
        self.assertTrue(keep.issubset(shown_names))
        for c in chess3:
            self.assertFalse(c.bought)
            self.assertLessEqual(c.tier, 3)
            self.assertGreater(env2.card_pool[c.name], 0)
            self.assertTrue(env2._is_op_allowed_in_match(c.op_spec))

        # 5) 在晋升商店开启期间触发人事部记录：刷新底层 _saved_shop_before_promo，绝不覆写当前免费选卡商店
        env3 = _make_rest_env(seed=116, level=4)
        u_sira = UnitInst(env3.catalog.operators["伺夜"])
        env3.board = [u_sira]
        env3._open_promo_shop(base_level=3)
        promo_names = [c.name for c in env3.shop if not c.bought and c.name]
        self.assertTrue(env3.use_recruitment_item("人事部记录", target=u_sira))
        self.assertEqual([c.name for c in env3.shop if not c.bought and c.name], promo_names)
        env3.step(ACT_BUY_START + 3)
        self.assertFalse(env3.in_promo_shop)
        self.assertTrue(all("叙拉古" in c.op_spec.all_covenants for c in env3.shop[:5]))

    def test_ethan_sell_rules_normal_elite_bans_empty_pool_level_and_self(self) -> None:
        """伊桑售出：保持按人数最多抽且不可指定目标，核对普通/精锐 1 抽、禁用、空池不补空卡、等级上限与本人剔除。"""
        ethan = _make_rest_env(seed=117).catalog.operators["伊桑"]

        # 1) 普通与精锐伊桑均只抽 1 名（非自身、<=level、属于人数最多盟约），且退还 1/3 份到牌库
        for is_elite, expected_return in ((False, 1), (True, 3)):
            env = _make_rest_env(seed=118 + int(is_elite), level=3)
            yan_ops = [o for o in env.allowed_ops_by_tier[1] + env.allowed_ops_by_tier[2] if "炎" in o.core_covenants][:3]
            env.board = [UnitInst(o, elite=True) for o in yan_ops]  # 炎=3, 绝技=3
            env.bench = [UnitInst(ethan, elite=is_elite)]
            env.card_pool["伊桑"] = 20
            before_names = [u.spec.name for u in env.board]
            env.step(ACT_SELL_START + 0)
            self.assertEqual(env.card_pool["伊桑"], 20 + expected_return)
            self.assertEqual(env.total_ethan_flips, 1)
            self.assertEqual(len(env._all_units()), len(before_names) + 1)
            drawn = [u for u in env._all_units() if u.spec.name not in before_names or (not u.elite)]
            self.assertEqual(len(drawn), 1)
            self.assertNotEqual(drawn[0].spec.name, "伊桑")
            self.assertIn("炎", drawn[0].spec.all_covenants)
            self.assertLessEqual(drawn[0].spec.tier, 3)

        # 2) 本人剔除：人数最多盟约是「奥术」，且 <=level 奥术池只剩伊桑本人 -> 绝不抽到伊桑或凭空补卡
        env_self = _make_rest_env(seed=120, level=3)
        arcane_ops = [o for o in env_self.catalog.operators.values() if "奥术" in o.all_covenants and o.name != "伊桑"][:2]
        env_self.board = [UnitInst(o) for o in arcane_ops]
        env_self.bench = [UnitInst(ethan)]
        for t in range(1, 7):
            for o in env_self.allowed_ops_by_tier[t]:
                if "奥术" in o.all_covenants and o.name != "伊桑":
                    env_self.card_pool[o.name] = 0
        top_c, pool_self = env_self._ethan_draw_pool()
        self.assertEqual(top_c, "奥术")
        self.assertEqual(pool_self, [])
        env_self.step(ACT_SELL_START + 0)
        self.assertEqual(len(env_self._all_units()), 2)
        self.assertFalse(any(u.spec.name == "伊桑" for u in env_self._all_units()))
        self.assertEqual(env_self.total_ethan_flips, 0)

        # 3) 最高人数盟约被禁用或牌库余量全归零 -> 绝不凭空补空卡，也不偷偷抽无关盟约
        env_ban = _make_rest_env(seed=121, level=5)
        ursus_ops = [o for o in env_ban.catalog.operators.values() if "乌萨斯" in o.core_covenants and not o.is_diy][:3]
        env_ban.board = [UnitInst(o) for o in ursus_ops]
        env_ban.bench = [UnitInst(ethan)]
        env_ban.banned_core.add("乌萨斯")
        env_ban.step(ACT_SELL_START + 0)
        self.assertEqual(len(env_ban._all_units()), 3)
        self.assertEqual(env_ban.total_ethan_flips, 0)

        env_empty = _make_rest_env(seed=122, level=5)
        env_empty.board = [UnitInst(o) for o in ursus_ops]
        env_empty.bench = [UnitInst(ethan)]
        for t in range(1, 7):
            for o in env_empty.allowed_ops_by_tier[t]:
                if "乌萨斯" in o.all_covenants:
                    env_empty.card_pool[o.name] = 0
        env_empty.step(ACT_SELL_START + 0)
        self.assertEqual(len(env_empty._all_units()), 3)
        self.assertEqual(env_empty.total_ethan_flips, 0)

        # 4) 场上无其他干员仅售出伊桑 -> 不凭空抽卡
        env_alone = _make_rest_env(seed=123, level=5)
        env_alone.bench = [UnitInst(ethan)]
        env_alone.step(ACT_SELL_START + 0)
        self.assertEqual(env_alone._all_units(), [])
        self.assertEqual(env_alone.total_ethan_flips, 0)

        # 5) 当前等级保护：最高人数盟约仅有高阶卡有余量时，低本售出伊桑绝不越阶抽卡
        env_lvl = _make_rest_env(seed=124, level=1)
        env_lvl.board = [UnitInst(o) for o in ursus_ops]
        env_lvl.bench = [UnitInst(ethan)]
        for o in env_lvl.allowed_ops_by_tier[1]:
            if "乌萨斯" in o.all_covenants:
                env_lvl.card_pool[o.name] = 0
        env_lvl.step(ACT_SELL_START + 0)
        self.assertEqual(len(env_lvl._all_units()), 3)
        self.assertEqual(env_lvl.total_ethan_flips, 0)


if __name__ == "__main__":
    unittest.main()
