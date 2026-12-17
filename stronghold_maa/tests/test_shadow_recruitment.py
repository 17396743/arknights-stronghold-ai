"""The workbench cannot invent a random reward before seeing the next frame."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.onnx_brain import OnnxStrongholdBrain
from env import ACT_BUY_START, ACT_SELL_START, EquipInst, ShopCard, UnitInst, EQUIP_BAG_CAPACITY
from recruitment import TARGET_ITEMS


def make_brain():
    brain = OnnxStrongholdBrain(brain_mode="rule")
    env = brain.env
    env.board = [UnitInst(env.catalog.operators[n]) for n in ("雪猎","银灰","初雪","慕斯")]
    env.bench = []
    env.equip_bag = []
    env.banned_core = set()
    env.banned_add = set()
    env.allowed_ops_by_tier = dict(env.catalog.ops_by_tier)
    env.level = 6
    env.money = 18
    env.strategy_id = "band_amiya"
    env.steps_this_round = 0
    env.in_strategy_pick = False
    brain._override_locked_fields.update(("board","bench"))
    return brain


def put(env,name,slot=0):
    eq=env.catalog.equipments[name]
    env.shop[slot] = ShopCard(slot=slot,kind="equipment",name=name,tier=eq.tier,price=eq.price,eq_spec=eq)
    return eq


@pytest.mark.parametrize("item",sorted(TARGET_ITEMS))
def test_purchase_of_targeted_item_only_records_the_item(item):
    brain = make_brain()
    env = brain.env
    eq = put(env,item)
    before = list(env._all_units())
    rng = env.rng.getstate()
    brain.apply_shadow_action(ACT_BUY_START)
    assert env.shop[0].bought and not env.in_promo_shop
    assert env.money == 18-eq.price and env.free_refreshes == 0
    assert env.rng.getstate() == rng and env._all_units() == before
    assert env.equip_bag == [EquipInst(eq)] and not env.pending_recruitment_items
    assert not env._equip_from_bag(False)
    assert env.equip_bag == [EquipInst(eq)] and all(not u.equips for u in env.board)


@pytest.mark.parametrize("item",sorted(TARGET_ITEMS))
def test_confirmed_shop_needs_space_except_mergeable_communicator(item):
    brain = make_brain()
    env = brain.env
    eq = put(env,item)
    env.equip_bag = [EquipInst(eq)] + [EquipInst(env.catalog.equipments["坚守盾牌"],True)
                                       for _ in range(EQUIP_BAG_CAPACITY-1)]
    assert bool(env.action_mask()[ACT_BUY_START]) == (item=="简易通讯机")
    if item == "简易通讯机":
        brain.apply_shadow_action(ACT_BUY_START)
        assert env.equip_bag[0].elite and len(env.equip_bag)==EQUIP_BAG_CAPACITY


def test_ethan_sale_defers_actual_new_operator_to_rescan():
    brain = make_brain()
    env = brain.env
    env.bench = [UnitInst(env.catalog.operators["伊桑"])]
    assert env._ethan_draw_pool()[1]
    rng = env.rng.getstate()
    before = list(env.board)
    brain.apply_shadow_action(ACT_SELL_START)
    assert not env.bench and env.board == before
    assert env.rng.getstate() == rng and not env.in_promo_shop
    assert brain._ethan_flips_this_round == 1 and env.total_ethan_flips == 0
