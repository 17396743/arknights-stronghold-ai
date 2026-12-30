"""A mimic may copy an elite target by merging two ordinary reserves."""
from copy import deepcopy

import pytest

from agent.packet_fast import PacketMatchState
from agent.packet_receipts import PendingReceipt
from test_recruit_refill import event, frame


def greyy(mode="mode_multi_abyss"):
    def unit(uid, elite=False, **kw):
        return dict(name="承曦格雷伊", elite=elite, entity_id=uid,
                    is_summon=False, equips=[], equip_items=[], **kw)

    def item(slot, uid, name):
        return dict(slot=slot, entity_id=uid, name=name, kind="equipment", elite=False, occupied=True)

    before = frame()
    before.update(mode_id=mode, source_msg=306,
                  units=[unit(20, True, col=5, row=3, facing="left")],
                  bench=[unit(21, slot=2), unit(22, slot=3), dict(unit(23, slot=8), name="真理")],
                  equip_bag=[item(1, 24, "维式重锤"), item(4, 25, "拟态物质")])
    after = deepcopy(before)
    after.update(bench=[unit(31, True, slot=2), after["bench"][-1]], in_promo_pick=True,
                 shop_cards=[dict(slot=i, name=name, kind="operator", price=0, bought=False)
                             for i, name in enumerate(("风絮", "诗怀雅", "余"), 3)],
                 equip_bag=[before["equip_bag"][0].copy(), item(4, 32, "灵巧涡轮手套"),
                            item(2, 33, "精准狙击镜")])
    return before, after


def confirmed(before, after, recipient=(5, 3)):
    state = PacketMatchState()
    state.apply_event(event(before, 9))
    action = PendingReceipt.for_equip(state, 4, recipient, None)
    reply = event(after, 10)
    state.apply_event(reply)
    return action.matches(reply, state)


@pytest.mark.parametrize("mode", ["mode_single_abyss", "mode_multi_abyss"])
@pytest.mark.parametrize("gift", ["灵巧涡轮手套", "随身身份牌"])
def test_elite_target_unchanged_two_normal_reserves_merge_and_both_gifts_arrive(mode, gift):
    before, after = greyy(mode)
    after["equip_bag"][1]["name"] = gift
    assert confirmed(before, after)


@pytest.mark.parametrize("fault", [
    "other_item", "unknown", "same_id", "old_elite", "new_elite", "changed_bench", "lost_gear",
    "partial", "late", "foreign", "spectate", "spent", "another_mode", "wrong_turn", "hidden",
    "nonfree", "unrecognized", "one_gift", "changed_target", "extra", "duplicate", "other_gear",
    "moved", "no_ids", "not_mimic", "unconfirmed", "missing_bench", "ready", "stale",
])
def test_incomplete_mimic_or_unrelated_inventory_change_fails_closed(fault):
    pre, post = greyy()
    packet = {
        "partial": dict(incremental=True), "late": dict(source_msg=328),
        "foreign": dict(seat=1), "spectate": dict(view_seat=2), "spent": dict(money=9),
        "another_mode": dict(mode_id="mode_single_abyss"), "wrong_turn": dict(round_num=6),
        "hidden": dict(inventory_observed=False), "unrecognized": dict(unknown_ids=[3]),
        "unconfirmed": dict(in_promo_pick=False), "missing_bench": dict(bench=[]),
        "ready": dict(is_ready=True), "stale": dict(is_battle=True),
    }
    post.update(packet.get(fault, {}))
    if fault == "other_item":
        post["equip_bag"][1]["name"] = "维式重锤"
    elif fault == "unknown":
        post["equip_bag"][2]["name"] = ""
    elif fault == "same_id":
        post["equip_bag"][1]["entity_id"] = 25
    elif fault == "old_elite":
        pre["bench"][1]["elite"] = True
    elif fault == "new_elite":
        post["bench"][0]["elite"] = False
    elif fault == "changed_bench":
        post["bench"][1]["entity_id"] = 80
    elif fault == "lost_gear":
        pre["bench"][1].update(equips=["维式重锤"], equip_items=[{"name": "维式重锤", "elite": False}])
    elif fault == "nonfree":
        post["shop_cards"][1]["price"] = 2
    elif fault == "one_gift":
        post["equip_bag"].pop()
    elif fault == "changed_target":
        post["units"][0]["entity_id"] = 99
    elif fault == "extra":
        post["equip_bag"].append(dict(post["equip_bag"][-1], slot=3, entity_id=41))
    elif fault == "duplicate":
        post["equip_bag"][2]["entity_id"] = 32
    elif fault == "other_gear":
        post["equip_bag"][0]["entity_id"] = 90
    elif fault == "moved":
        post["bench"][0]["name"] = "真理"
    elif fault == "no_ids":
        del post["bench"][0]["entity_id"]
    elif fault == "not_mimic":
        pre["equip_bag"][1]["name"] = "简易通讯机"
    assert not confirmed(pre, post)


@pytest.mark.parametrize("late", [True, False])
@pytest.mark.parametrize("complete", [True, False])
def test_mimic_across_packet_controller_and_deferred_wait(late, complete):
    from unittest.mock import Mock

    from agent.main import StrongholdAgentController
    from agent.packet_fast import PacketFastController
    from agent.packet_wait import ReceiptWait

    owner = StrongholdAgentController()
    owner._save_ai_memory_snapshot = Mock()
    pf = PacketFastController(Mock(), owner=owner, brain=object())
    pf._check_source_unreadable = lambda: None
    before, after = greyy()
    if not complete:
        after["equip_bag"].pop()
    pf._consume_events([event(before, 9)])
    req = PendingReceipt.for_equip(pf.state, 4, (5, 3), None)
    ack = event(after, 10)
    if late:
        pf._receipt_wait = wait = ReceiptWait.begin(pf.state, req)
        pf._consume_events([ack])
        assert wait.confirmed is complete
    else:
        pf.source.poll_events.return_value = [ack]
        assert pf._wait_for_ack_or_delta(9, req, timeout=0.) is complete
