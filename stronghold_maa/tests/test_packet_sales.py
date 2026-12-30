"""抓包交易只使用决策时的个人实体。所有输入均由替身记录。"""
from unittest.mock import Mock

import pytest

from agent.onnx_brain import OnnxStrongholdBrain
from agent.packet_capture import PacketEvent
from agent.packet_fast import ACT_SELL_START, PacketFastController, PacketMatchState
from agent.packet_receipts import PendingReceipt
from test_packet_fast import _make_controller, _ScriptedPacketSource


@pytest.fixture
def game(tmp_path):
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    pf = PacketFastController(_ScriptedPacketSource([]), owner=owner, brain=brain, actor=Mock())
    pf.state = PacketMatchState(is_rest_phase=True, round_num=2, level=2, money=5)
    pf.state._apply_bench_list([
        dict(slot=1, entity_id=101, name="星极", elite=True),
        dict(slot=5, entity_id=102, name="慕斯"),
    ])
    return pf


def project(pf):
    return pf.project_to_controller(save_snapshot=False, refresh_advisor=False)


@pytest.mark.parametrize("extra", [
    [], [dict(slot=0, name="渡桥·召唤物", is_summon=True, entity_id=103)],
    [dict(slot=3, name="渡桥·召唤物", is_summon=True, entity_id=103)],
    [dict(slot=0, name="未收录干员", entity_id=104)],
])
def test_sale_uses_same_dense_order_as_shadow_bench(game, extra):
    s = game.state
    s._apply_bench_list(extra, incremental=True)
    st = project(game)
    assert [u.spec.name for u in game.brain.env.bench] == ["星极", "慕斯"]
    assert not game._can_execute_onnx_action(ACT_SELL_START + 2)
    assert game._can_execute_onnx_action(ACT_SELL_START + 1)
    # A fast input adapter may already have delivered the removal before returning.
    game.actor.sell_bench_unit.side_effect = lambda *a, **kw: s._apply_bench_list([], incremental=False)
    r = game._execute_onnx_action(ACT_SELL_START + 1, st, dry_run=False)
    game.actor.sell_bench_unit.assert_called_once_with(5, shop_expanded=bool(st.shop_expanded))
    assert r.slot == 5 and r.bench_entity_ids[r.slot] == 102


@pytest.mark.parametrize("change", [
    "missing", "duplicate", "board", "same_name", "previous_removed", "earlier_inserted",
    "elite", "same_name_swapped", "brain_reordered", "new_match", "seat", "round", "locked",
    "uncertain", "equipment_id",
])
def test_sale_rechecks_projection_at_input_time(game, change):
    s = game.state
    if change == "same_name_swapped":
        s.bench_units[1].update(name="慕斯", elite=False)
    if change == "missing":
        del s.bench_entity_ids[5]
    if change == "duplicate":
        s.bench_entity_ids[1] = 102
    if change == "board":
        s._apply_board_list([dict(col=0, row=0, entity_id=102, name="慕斯")])
    st = project(game)
    act = ACT_SELL_START + 1
    if change not in ("missing", "duplicate", "board"):
        assert game._can_execute_onnx_action(act)
    if change == "same_name":
        s.bench_entity_ids[5] = 202
    if change == "previous_removed":
        s._apply_bench_list([dict(slot=1, occupied=False)], incremental=True)
    if change == "earlier_inserted":
        s._apply_bench_list([dict(slot=0, entity_id=301, name="慕斯")], incremental=True)
    if change == "elite":
        s.bench_units[5]["elite"] = True
    if change == "same_name_swapped":
        s.bench_entity_ids = {1: 102, 5: 101}
    if change == "brain_reordered":
        game.brain.env.bench.reverse()
    if change == "new_match":
        s.match_epoch += 1
    if change == "round":
        s.round_num += 1
    if change == "seat":
        s.my_seat = 3
    if change == "locked":
        game.brain._override_locked_fields = {"bench"}
    if change == "uncertain":
        s.bench_units[5]["uncertain"] = True
    if change == "equipment_id":
        s.equip_entity_ids[0] = 102
    assert not game._can_execute_onnx_action(act)
    assert game._execute_onnx_action(act, st, dry_run=False) is None
    game.actor.sell_bench_unit.assert_not_called()


def test_old_decision_cannot_follow_a_new_projection(game):
    old = project(game)
    game.state.bench_entity_ids[5] = 202
    new = project(game)
    act = ACT_SELL_START + 1
    assert game._execute_onnx_action(act, old, dry_run=False) is None
    game.actor.sell_bench_unit.assert_not_called()
    receipt = game._execute_onnx_action(act, new, dry_run=False)
    assert receipt.bench_entity_ids[receipt.slot] == 202


@pytest.mark.parametrize("origin", [None, (3, 2)])
@pytest.mark.parametrize("case", [
    "success", "bare_ack", "no_income", "no_balance", "moved_to_bench", "moved_to_board",
    "same_id_other_name", "other_seat", "missing_board", "missing_bench", "incomplete_ids",
])
def test_sale_receipt_needs_departure_and_refund(origin, case):
    s = PacketMatchState(is_rest_phase=True, round_num=4, money=3, my_seat=2)
    unit = dict(name="慕斯", entity_id=102)
    other = dict(slot=2, name="拜松", entity_id=103)
    s._apply_bench_list([other] if origin else [other, dict(unit, slot=4)])
    if origin:
        s._apply_board_list([dict(unit, col=3, row=2)])
    sale = PendingReceipt(s, "sell", slot=None if origin else 4, origin=origin)
    payload = dict(action="sell", my_seat=2, seat=2, round_num=4, money=4,
                   bench=[other], units=[])
    if case == "bare_ack":
        payload = dict(action="sell")
    if case == "no_income":
        payload["money"] = 3
    if case == "no_balance":
        del payload["money"]
    if case in ("moved_to_bench", "same_id_other_name"):
        payload["bench"].append(dict(unit, slot=7, name="慕斯" if case == "moved_to_bench" else "角峰"))
    if case == "moved_to_board":
        payload["units"].append(dict(unit, col=2, row=1))
    if case == "other_seat":
        payload["seat"] = 3
    if case == "missing_board":
        del payload["units"]
    if case == "missing_bench":
        del payload["bench"]
    if case == "incomplete_ids":
        payload["bench"].append(dict(slot=7, name="慕斯"))
    event = PacketEvent(seq=2, ts=2., kind="action_ack", payload=payload)
    s.apply_event(event)
    assert sale.matches(event, s) == (case == "success")


def test_same_name_replacement_is_not_a_retry_target(game):
    s = game.state
    r = PendingReceipt(s, "sell", slot=5)
    assert r.can_retry(s)
    s.bench_entity_ids[5] = 202
    assert not r.can_retry(s)


@pytest.mark.parametrize("case", ["ok", "missing", "summon", "wrong_name", "duplicate"])
def test_explicit_sale_target_is_checked_before_dispatch(game, case):
    from types import SimpleNamespace

    s = game.state
    if case == "missing":
        del s.bench_entity_ids[5]
    if case == "summon":
        s.bench_units[5]["is_summon"] = True
    if case == "duplicate":
        s.bench_entity_ids[1] = 102
    st = project(game)
    choice = SimpleNamespace(kind="sell", raw={"slot": 5, "name": "拜松" if case == "wrong_name" else "慕斯"})
    ok, receipt = game._execute_alphaark_choice(choice, st, dry_run=False)
    assert ok == (case == "ok")
    assert game.actor.sell_bench_unit.call_count == int(ok)
    assert (receipt is not None) == ok


@pytest.mark.parametrize("token", ["渡桥·召唤物", "其他召唤物"])
def test_board_unit_allows_only_its_own_summon_reference(game, token):
    from agent.packet_receipts import sale_entity

    game.state._apply_board_list([dict(col=3, row=2, name="渡桥", entity_id=200)])
    game.state._apply_bench_list([dict(slot=0, name=token, is_summon=True, entity_id=200)], incremental=True)
    assert sale_entity(game.state, slot=0) is None
    assert sale_entity(game.state, origin=(3, 2)) == (200 if token == "渡桥·召唤物" else None)


@pytest.mark.parametrize("case", ["unrelated", "same_name", "changed", "missing_before", "uncertain", "reused"])
def test_missing_id_on_board_can_only_exclude_a_known_unrelated_unit(case):
    state = PacketMatchState(is_rest_phase=True, round_num=4, money=3, my_seat=2)
    other = dict(name="慕斯" if case == "same_name" else "遥", col=3, row=2,
                 entity_id=None if case == "missing_before" else 41, uncertain=case == "uncertain")
    state._apply_board_list([other])
    state._apply_bench_list([dict(name="慕斯", entity_id=102, slot=4)])
    sale = PendingReceipt(state, "sell", slot=4)
    other.pop("entity_id")
    if case == "changed":
        other["col"] = 4
    payload = dict(my_seat=2, seat=2, round_num=4, money=4, units=[other], bench=[])
    if case == "reused":
        payload["bench"].append(dict(name="拜松", entity_id=41, slot=2))
    event = PacketEvent(seq=2, ts=2., kind="round_sync", payload=payload)
    state.apply_event(event)
    assert sale.matches(event, state) == (case == "unrelated")
    assert not state.board_entity_ids


def test_uncertain_board_unit_stays_unsellable_through_packet_mapping():
    from agent.packet_capture import StrongholdCatalogMapper
    from agent.packet_receipts import sale_entity

    payload = StrongholdCatalogMapper().normalize_payload("round_sync", {
        "units": [dict(name="慕斯", col=1, row=2, entity_id=32, uncertain=True)],
    })
    state = PacketMatchState(is_rest_phase=True, money=3)
    state._apply_board_list(payload["units"])
    assert state.board_entity_ids[(1, 2)] == 32
    assert sale_entity(state, origin=(1, 2)) is None
