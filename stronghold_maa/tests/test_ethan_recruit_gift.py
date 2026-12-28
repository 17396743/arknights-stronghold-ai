"""M25 R12 - the sale returned Kjera and her gift on the same frame."""
from copy import deepcopy

import pytest

from agent.packet_fast import PacketMatchState
from agent.packet_receipts import PendingReceipt
from test_ethan_promotion_receipt import _unit
from test_packet_ocr_review import game, sync


def _r12():
    rows = [_unit(4, "伊桑", 955), _unit(5, "阿米娅", 486)]
    bag = [dict(slot=4, name="盟约之币", elite=False, entity_id=1100)]
    base = dict(my_seat=4, seat=4, mode_id="mode_multi_abyss", source_msg=306,
                round_num=12, level=5, is_rest_phase=True, is_decision_phase=False,
                inventory_observed=True, roster_known=True, is_ready=False, is_battle=False,
                frozen=False, in_promo_pick=False, units=[], shop_cards=[])
    before = sync(824, **base, money=11, bench=rows, equip_bag=bag)
    after = sync(825, **deepcopy(base), money=12, bench=[_unit(4, "耶拉", 1107), deepcopy(rows[1])],
                 equip_bag=[dict(slot=3, name="谢拉格不融冰", elite=False, entity_id=1108), *deepcopy(bag)])
    return before, after


@pytest.mark.parametrize("fault", ["none", "wrong_gift", "extra_gift", "other_slot", "duplicate",
                                   "missing_uid", "wrong_sale", "wrong_recruit", "stale", "wrong_seat",
                                   "not_full", "wrong_money", "changed_shop", "elite", "changed_old_item"])
def test_sell_refill_with_a_single_matching_acquisition_gift(fault):
    before, after = _r12()
    p = after.payload
    gift = p["equip_bag"][0]
    if fault == "wrong_sale":
        before.payload["bench"][0]["name"] = "卡达"
    elif fault == "extra_gift":
        p["equip_bag"].append(dict(gift, slot=1, entity_id=1256))
    elif fault == "wrong_gift":
        gift["name"] = "盾牌"
    elif fault == "other_slot":
        p["bench"][1]["entity_id"] = 778
    elif fault == "duplicate":
        gift["entity_id"] = 1107
    elif fault == "missing_uid":
        del gift["entity_id"]
    elif fault == "wrong_recruit":
        p["bench"][0]["name"] = "卡达"
    elif fault == "stale":
        p["bench"][0]["entity_id"] = 955
    elif fault == "wrong_seat":
        p["seat"] = 3
    elif fault == "not_full":
        p["inventory_observed"] = False
    elif fault == "wrong_money":
        p["money"] = 11
    elif fault == "changed_shop":
        p["shop_cards"] = [dict(slot=3, name="卡达", kind="operator", price=2)]
    elif fault == "elite":
        gift["elite"] = True
    elif fault == "changed_old_item":
        p["equip_bag"][1]["name"] = "盾牌"
    state = PacketMatchState()
    state.apply_event(before)
    pending = PendingReceipt(state, "sell", slot=4)
    state.apply_event(after)
    assert pending.matches(after, state) is (fault == "none")


def _merged_gift(mode="mode_single_20"):
    # 单人 R11：卖出伊桑后同槽补人，普通随身身份牌 #2 合为精锐 #4。
    common = dict(mode_id=mode, my_seat=1, seat=1, source_msg=306, round_num=11, level=4,
                  inventory_observed=True, roster_known=True, is_rest_phase=True, frozen=False,
                  is_decision_phase=False, is_battle=False, is_ready=False, in_promo_pick=False,
                  shop_cards=[dict(slot=3, name="慕斯", price=2, kind="operator")],
                  units=[dict(col=4, row=1, entity_id=126, name="伺夜", elite=False, equip_items=[])])
    original = dict(slot=2, entity_id=211, name="随身身份牌", elite=False)
    gloves = dict(slot=3, entity_id=210, name="灵巧涡轮手套", elite=False)
    units = [_unit(1, "华法琳", 206), _unit(5, "伊桑", 246),
             dict(_unit(7, "伺夜·召唤物", 126), is_summon=True)]
    before = sync(1154, **common, money=5, bench=units, equip_bag=[original, gloves])
    units = deepcopy(units)
    units[1] = _unit(5, "承曦格雷伊", 247)
    gift = dict(original, slot=4, entity_id=248, elite=True)
    after = sync(1155, **deepcopy(common), money=6, bench=units, equip_bag=[gift, deepcopy(gloves)])
    return before, after


def _accepted(before, after):
    s = PacketMatchState()
    s.apply_event(before)
    pending = PendingReceipt(s, "sell", slot=5)
    s.apply_event(after)
    return pending.matches(after, s)


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
@pytest.mark.parametrize("slot", [2, 4])
def test_ethan_same_slot_recruit_gift_combines_with_one_owned_item(mode, slot):
    before, after = _merged_gift(mode)
    after.payload["equip_bag"][0]["slot"] = slot
    assert _accepted(before, after)


@pytest.mark.parametrize("fault", [
    "unrelated", "wrong_operator", "wrong_recruit", "wrong_equipment", "wrong_original",
    "already_elite", "still_normal", "not_promotable", "ambiguous", "lost_other", "different_other",
    "missing_recruit_id", "missing_old_id", "missing_other_id", "missing_gift_id", "stale_id",
    "swapped_uid", "recruit_reuses_item", "reused_board_id", "reused_other_id", "changed_board_id",
    "changed_other_id", "other_bench_changed", "not_same_slot", "wrong_money", "changed_shop",
    "board_duplicate", "cross_zone_duplicate", "duplicate_new_ids", "old_board_unit",
    "changed_mode", "unknown_mode", "wrong_seat", "round", "no_roster", "partial", "promo", "ready", "error",
])
def test_recruit_and_equipment_promotion_must_both_be_proven(fault):
    before, after = _merged_gift()
    p0, p = before.payload, after.payload
    old, recruit = p0["bench"][1], p["bench"][1]
    original, other = p0["equip_bag"]
    gift, kept = p["equip_bag"]
    if fault == "unrelated":
        original["name"] = gift["name"] = "维式重锤"
    elif fault == "wrong_operator":
        old["name"] = "慕斯"
    elif fault == "wrong_recruit":
        recruit["name"] = "拜松"
    elif fault == "wrong_equipment":
        gift["name"] = "精准狙击镜"
    elif fault == "wrong_original":
        original["name"] = "精准狙击镜"
    elif fault == "already_elite":
        original["elite"] = True
    elif fault == "still_normal":
        gift["elite"] = False
    elif fault == "not_promotable":
        recruit["name"] = "缪尔赛思"
        original["name"] = gift["name"] = "变形同构体"
    elif fault == "ambiguous":
        other["name"] = kept["name"] = gift["name"]
    elif fault == "lost_other":
        p["equip_bag"].pop()
    elif fault == "different_other":
        kept["name"] = "精准狙击镜"
    elif fault == "missing_recruit_id":
        recruit.pop("entity_id")
    elif fault == "missing_old_id":
        original.pop("entity_id")
    elif fault == "missing_other_id":
        kept.pop("entity_id")
    elif fault == "missing_gift_id":
        gift.pop("entity_id")
    elif fault == "stale_id":
        gift["entity_id"] = original["entity_id"]
    elif fault == "swapped_uid":
        gift["entity_id"] = old["entity_id"]
    elif fault == "recruit_reuses_item":
        recruit["entity_id"] = original["entity_id"]
    elif fault == "reused_board_id":
        original["entity_id"] = 126
    elif fault == "reused_other_id":
        original["entity_id"] = other["entity_id"]
    elif fault == "board_duplicate":
        for group in (p0, p):
            group["units"].append(dict(group["units"][0], col=2))
    elif fault == "cross_zone_duplicate":
        p0["bench"][2]["is_summon"] = p["bench"][2]["is_summon"] = False
    elif fault == "duplicate_new_ids":
        recruit["entity_id"] = gift["entity_id"]
    elif fault == "old_board_unit":
        old["entity_id"] = 126
    elif fault == "changed_board_id":
        p["units"][0]["entity_id"] = 998
    elif fault == "changed_other_id":
        kept["entity_id"] = 998
    elif fault == "other_bench_changed":
        p["bench"][0]["entity_id"] = 997
    elif fault == "not_same_slot":
        # 原格换成旧干员，承曦格雷伊落在别处。原格确实消失则走既有的空格回执。
        recruit["slot"], p["bench"][0]["slot"] = 1, 5
    elif fault == "wrong_money":
        p["money"] += 1
    elif fault == "changed_shop":
        p["shop_cards"][0]["name"] = "拜松"
    elif fault == "changed_mode":
        p["mode_id"] = "mode_multi_abyss"
    elif fault == "unknown_mode":
        p["mode_id"] = p0["mode_id"] = "other"
    elif fault == "wrong_seat":
        p["seat"] = 3
    elif fault == "round":
        p["round_num"] = 12
    elif fault == "no_roster":
        p["roster_known"] = False
    elif fault == "partial":
        p["inventory_observed"] = False
    elif fault == "promo":
        p["in_promo_pick"] = True
    elif fault == "ready":
        p["is_ready"] = True
    elif fault == "error":
        p["error"] = "rejected"
    else:
        pytest.fail(f"缺少条件 {fault}")
    assert not _accepted(before, after)


def test_r11_replay_does_not_retry_or_trigger_ocr(game):
    g = game
    first, second = _merged_gift()
    g.pf.state = PacketMatchState()
    g.pf.state.apply_event(first)
    receipt = PendingReceipt(g.pf.state, "sell", slot=5)
    g.batches[:] = [[second]]
    ok, paused = g.pf._wait_ack_with_retry(
        1154, "卖出 #5 伊桑", g.retry, retries=2, pause_on_timeout=True, stop_event=g.stop,
        on_status=g.log.append, receipt=receipt,
    )
    assert ok and not paused and g.pf.trace.ack_timeouts == 0 and not g.pf.trace.ocr_calls
    g.retry.assert_not_called()
    g.owner.inspect_point_via_detail.assert_not_called()
    assert g.pf.state.bench_entity_ids[5] == 247 and g.pf.state.equip_entity_ids == {3: 210, 4: 248}
