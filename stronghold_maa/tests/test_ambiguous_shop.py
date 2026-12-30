"""Two paid gear columns: preserve physical slots and never invent another trade."""
from copy import deepcopy
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.alphaark_policy import AlphaArkPriceMismatch
from agent.vision import ShopSlotReading
from test_alphaark_live import demo, game
from test_packet_price_review import game as packet_game
from test_recruit_refill import event, frame


def test_policy_keeps_operator_slots_without_learning_a_false_gear_column(demo):
    owner, brain, runner, st, _ = demo
    brain.gear = set(brain.gear) | {"维式重锤", "盟约之币"}
    st.shop_cards[4] = ShopSlotReading(4, "维式重锤", "equipment", price=2)
    st.shop_cards[2].price = 1
    brain.sync_live_state(st)
    prev = brain._equipment_slot
    seat = brain.observe(owner, st)
    assert seat.ambiguous_equipment == (2, 4)
    assert set(seat.slots.values()) == {3, 5} and brain._equipment_slot == prev
    assert all(row["kind"] == "operator" for row in seat.state["shop"])
    idx = next(i for i, slot in seat.slots.items() if slot == 3)
    runner.rows = [dict(kind="buy", idx=idx, price=1)]
    assert brain.decide(seat, st).slot == 3


def prepare(g, fault):
    pf = g.pf
    cards = [dict(slot=i, kind="equipment" if i in (2, 4) else "operator", name=n, price=1)
             for i, n in enumerate(("盟约之币", "拜松", "维式重锤", "深靛"), 2)]
    data = dict(frame(), source_msg=306, round_num=8, level=1, shop_capacity=4, shop_cards=cards,
                money=5, frozen=False, free_refreshes=0, shop_expanded=True, equip_bag=[], bench=[])
    if fault == "foreign":
        data["seat"] = 1
    elif fault == "partial":
        data["inventory_observed"] = False
    elif fault == "cache":
        data["restored_from_cache"] = True
    elif fault == "unidentified":
        del data["units"][0]["entity_id"]
    elif fault == "unknown":
        data["unknown_ids"] = [17]
    elif fault == "full":
        data["bench"] = [dict(slot=i, name="真理", entity_id=50+i, elite=False, equip_items=[])
                         for i in range(10)]
    pf._consume_events([event(data, 10)])
    g.seat.ambiguous_equipment = (2, 4)
    g.seat.slots = {0: 3, 2: 5}
    g.seat.unknown_board = {(3, 1)} if fault == "board" else set()
    g.brain.last_decision = {"rank": 2 if fault == "second" else 1}
    choice = Obj(kind=fault if fault in ("sell", "end", "refresh", "field") else "buy",
                 label="测试", slot=4 if fault == "gear" else 3, raw={"idx": 0, "price": 1})
    g.brain.decide.side_effect = AlphaArkPriceMismatch(3, "拜松", 1, 2) if fault == "price" else None
    g.brain.decide.return_value = choice
    pf._prepare_live_action_view = Mock(return_value=True)
    pf._execute_alphaark_choice = Mock(return_value=(True, None))
    pf._reposition_alphaark_board_packet_fast = Mock(return_value=(True, False))
    if fault == "no_ocr":
        pf._receipt_context = None
    if fault == "no_permission":
        g.control["click_inspect_uncertain"] = False
    reads = []

    def read(*a, **kw):
        view = deepcopy(pf.state.to_live_screen_state())
        reads.append(view)
        if len(reads) == 2:
            if fault == "disagree":
                view.shop_cards[3].name = "真理"
            elif fault == "ambiguous":
                view.uncertain_shop_slots.append(3)
            elif fault == "dirty":
                view.shop_layout_conflict = "conflict"
            elif fault == "switch":
                g.packets.append([event(dict(data, round_num=9), 11)])
            elif fault == "manual":
                g.control["paused"] = True
            elif fault == "money":
                view.money -= 1
            elif fault == "poor":
                view.shop_cards[3].confidence = .25
        return view

    g.vis.read_state.side_effect = read
    return reads


@pytest.mark.parametrize("fault", [
    None, "foreign", "partial", "cache", "unknown", "unidentified", "full", "board", "second",
    "gear", "sell", "field", "end", "refresh", "price", "no_ocr", "no_permission", "disagree",
    "ambiguous", "dirty", "switch", "manual", "money", "poor",
])
def test_only_a_verified_first_choice_can_pass(packet_game, fault):
    g = packet_game
    reads = prepare(g, fault)
    result = g.pf.execute_rest_turn_packet_fast({"max_actions_per_round": 1, "mode": "single"})
    if fault is None:
        assert len(reads) == 2
        g.pf._execute_alphaark_choice.assert_called_once()
        assert g.pf._execute_alphaark_choice.call_args.args[0].slot == 3
    else:
        g.pf._execute_alphaark_choice.assert_not_called()
        assert result.get("packet_wait") or result.get("degraded_reason") == "phase_changed"
    g.actor.click.assert_not_called()
    g.actor.click_ready.assert_not_called()


@pytest.mark.parametrize("fault", ["no_permission", "second", "partial", "gear", "sell", "error", "preview"])
def test_invalid_shop_choice_does_not_open_shop_or_lock_preview(packet_game, fault):
    g = packet_game
    reads = prepare(g, fault)
    if fault == "error":
        g.brain.decide.side_effect = RuntimeError("无合法候选")
    result = g.pf.execute_rest_turn_packet_fast({"mode": "single", "dry_run": fault == "preview"})
    g.pf._prepare_live_action_view.assert_not_called()
    g.pf._execute_alphaark_choice.assert_not_called()
    assert not reads and not result["ready_clicked"]
    assert (g.pf._receipt_wait is None) is (fault == "preview")
