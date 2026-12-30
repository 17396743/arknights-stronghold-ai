"""R15 补人和赠装合成。复现的是操作前后状态，未使用用户的对局文件。"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.packet_capture import PacketIngestStatus, StrongholdCatalogMapper
from agent.packet_fast import PacketFastController, PacketMatchState
from agent.packet_receipts import PendingReceipt
from agent.packet_wait import ReceiptWait
from test_recruit_refill import catalog, event, frame
from env import GameCatalog

DATA = Path(__file__).resolve().parents[2] / "stronghold_rl_ai" / "data"

SCOPE = "精准狙击镜"


def scene(mode, source, bearer="board", gear=SCOPE):
    before, after = frame(), frame(after=True)
    for data in (before, after):
        data.update(round_num=15, mode_id=mode, level=5, source_msg=306, money=5)
        data["equip_bag"][0]["entity_id"] = 639
        carrier = dict(name="塔露拉", entity_id=2019, elite=False, is_summon=False, occupied=True)
        item = dict(name=gear, elite=False)
        carrier.update(equip_items=[item] if data is before else [], equips=[gear] if data is before else [])
        if bearer == "board":
            data["units"].append(dict(carrier, col=3, row=0, facing="right"))
        else:
            data["bench"].append(dict(carrier, slot=0))
    after["bench"][1]["name"] = "承曦格雷伊"
    after["equip_bag"][1].update(name=gear, elite=True)
    if source == "communicator":
        return before, after
    before["equip_bag"].pop()
    if source == "ethan":
        before["bench"].append(dict(slot=9, occupied=True, entity_id=498, elite=False,
                                    equips=[], equip_items=[], name="伊桑"))
        after["money"] += 1
    else:
        price = 2 if source == "buy" else 0
        if not price:
            before.update(in_promo_pick=True, shop_cards=[])
        before["shop_cards"].append(dict(slot=4, kind="operator", price=price, name="承曦格雷伊"))
        after["money"] -= price
    return before, after


def settle(before, after, source):
    state = PacketMatchState()
    state.apply_event(event(before, 1))
    if source == "communicator":
        r = PendingReceipt.for_equip(state, 4, (5, 3), catalog())
    elif source == "ethan":
        r = PendingReceipt(state, "sell", slot=9)
    else:
        r = PendingReceipt(state, "buy", slot=4)
    wait = ReceiptWait.begin(state, deepcopy(r))
    reply = event(after)
    state.apply_event(reply)
    wait.observe(reply, state)
    return r.matches(reply, state), wait.confirmed


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
@pytest.mark.parametrize("source", ["communicator", "ethan", "buy", "promo"])
@pytest.mark.parametrize("bearer", ["board", "bench"])
@pytest.mark.parametrize("gear", [SCOPE, "灵巧涡轮手套", "随身身份牌"])
def test_one_worn_item_combined_with_greyy_gift(mode, source, bearer, gear):
    before, after = scene(mode, source, bearer, gear)
    assert settle(before, after, source) == (True, True)


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
@pytest.mark.parametrize("bad", [
    "other_seat", "other_view", "spectating", "mode", "round", "rolled", "no_roster", "partial", "wrong_debit", "forbidden",
    "wrong_new", "old_elite", "no_loss", "still_normal", "unrelated_change", "other_recruit",
    "carrier_id", "carrier_name", "id_recycled", "target_id", "no_id", "extra", "recipient_changed",
    "swapped", "gift_id_recycled", "mixed_ids", "unknown", "full_bag_moved",
])
def test_communicator_rejects_unrelated_gift_or_incomplete_inventory(mode, bad):
    before, after = scene(mode, "communicator")
    carrier, original = after["units"][-1], before["units"][-1]
    gift, recruit = after["equip_bag"][-1], after["bench"][-1]
    if bad == "other_seat":
        after["seat"] = 2
    elif bad == "other_view":
        after["view_seat"] = 2
    elif bad == "spectating":
        after["is_spectating"] = True
    elif bad == "mode":
        after["mode_id"] = "mode_multi_abyss" if mode.startswith("mode_single") else "mode_single_20"
    elif bad == "round":
        after["round_num"] -= 1
    elif bad == "rolled":
        after["shop_cards"][0]["name"] = "慕斯"
    elif bad == "no_roster":
        after["roster_known"] = False
    elif bad == "partial":
        after["inventory_observed"] = False
    elif bad == "wrong_debit":
        after["money"] += 1
    elif bad == "forbidden":
        before["level"] = after["level"] = 1
    elif bad == "wrong_new":
        gift["name"] = "灵巧涡轮手套"
    elif bad == "old_elite":
        original["equip_items"][0]["elite"] = True
    elif bad == "no_loss":
        carrier.update(deepcopy(original))
    elif bad == "still_normal":
        gift["elite"] = False
    elif bad == "unrelated_change":
        after["bench"][0]["elite"] = True
    elif bad == "other_recruit":
        recruit["name"] = "耶拉"
    elif bad == "carrier_id":
        carrier["entity_id"] += 1
    elif bad == "carrier_name":
        carrier["name"] = "铃兰"
    elif bad == "id_recycled":
        recruit["entity_id"] = before["equip_bag"][-1]["entity_id"]
    elif bad == "target_id":
        after["units"][0]["entity_id"] += 1
    elif bad == "no_id":
        original.pop("entity_id")
    elif bad == "extra":
        after["bench"].append(dict(recruit, slot=7, entity_id=496))
    elif bad == "recipient_changed":
        after["units"][0]["name"] = "霜叶"
    elif bad == "swapped":
        carrier["col"] = 2
    elif bad == "gift_id_recycled":
        gift["entity_id"] = before["equip_bag"][-1]["entity_id"]
    elif bad == "mixed_ids":
        gift["entity_id"] = recruit["entity_id"]
    elif bad == "unknown":
        after["unknown_ids"] = [700]
    elif bad == "full_bag_moved":
        after["equip_bag"][0]["slot"] = 3
    else:
        raise AssertionError(bad)
    assert settle(before, after, "communicator") == (False, False)


def roster(mode, outcome):
    before, after = scene(mode, "communicator")
    for data in (before, after):
        data["units"][1].update(col=4, row=2)
        for uid, (name, col, row) in enumerate([
            ("荒芜拉普兰德", 3, 0), ("慕斯", 2, 1), ("伊桑", 4, 1),
            ("霜叶", 5, 1), ("卡达", 1, 2), ("陨星", 2, 2),
        ], start=700):
            data["units"].append(dict(name=name, col=col, row=row, entity_id=uid, elite=False,
                                      facing="right", equip_items=[], equips=[]))
    if outcome == "worn":
        after["equip_bag"].pop()
        after["units"][1].update(equips=[SCOPE], equip_items=[dict(name=SCOPE, elite=True)])
    elif outcome == "other_slot":
        after["equip_bag"][-1]["slot"] = 3
    elif outcome == "normal":
        before["units"][1].update(equips=[], equip_items=[])
        after["equip_bag"][-1]["elite"] = False
    return before, after


def run_communicator_flow(before, after, late):
    mode = before["mode_id"]
    mapper = StrongholdCatalogMapper()
    source = Mock()
    source.status.return_value = PacketIngestStatus(state="active_plaintext", source_kind="passive_sniffer")
    brain = Obj(env=Obj(catalog=GameCatalog.load(DATA, difficulty_mode=mode)), record=Mock())
    owner = Obj(geo=Mock(), read_manual_control=lambda: {"force_continue": True})
    pf = PacketFastController(source, owner=owner, brain=brain, actor=Mock())
    pf.project_to_controller = Mock()
    pf.state.apply_event(event(before, 1, mapper=mapper))
    source.is_eof.return_value = False
    source.poll_events.return_value = []
    pf.ack_timeout_sec = 0
    choice = Obj(kind="equip", slot=4, raw={"item": 320, "target": 47})
    seat = Obj(pieces={320: {"slot": 4}, 47: {"cell": (5, 3)}})
    sent, r = pf._execute_alphaark_choice(choice, Obj(width=1280, height=720, shop_expanded=False),
                                         seat, dry_run=False)
    assert sent and r and r.recruit_gifts["承曦格雷伊"] == SCOPE
    reply = event(after, mapper=mapper)
    if not late:
        source.poll_events.side_effect = [[reply]]
    retry = Mock(side_effect=AssertionError("unexpected second drag"))
    result = pf._settle_action(1, "通讯机", retry, retries=1, is_equip_action=True,
                               pause_on_timeout=False, on_status=None, receipt=r, choice=choice)
    assert result == (not late, False)
    if late:
        assert pf._still_waiting(None)
        brain.record.assert_not_called()
        pf._consume_events([reply])
    else:
        pf._record_alphaark_receipt(choice, r)
    assert not pf._still_waiting(None) and not pf._still_waiting(None)
    brain.record.assert_called_once_with("equip")
    retry.assert_not_called()
    assert len(pf.actor.method_calls) == 1 and not r.can_retry(pf.state)
    pf.actor.click_ready.assert_not_called()
    assert pf.trace.ack_timeouts == int(late)
    return pf.state


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
@pytest.mark.parametrize("outcome", ["same_slot", "other_slot", "worn", "normal"])
@pytest.mark.parametrize("late", [False, True])
def test_r15_live_flow_stays_in_packet_mode_and_never_repeats_the_drag(mode, outcome, late):
    before, after = roster(mode, outcome)
    state = run_communicator_flow(before, after, late)
    field, bench = state.board_units, state.bench_units
    assert len(field) == 8 and len(bench) == 2
    assert bench[9]["name"] == "承曦格雷伊" and state.bench_entity_ids[9] == 322
    assert field[3, 0]["name"] == "荒芜拉普兰德"
    assert field[4, 2]["name"] == "塔露拉" and state.board_entity_ids[4, 2] == 2019
    if outcome == "worn":
        assert field[4, 2]["equip_items"] == [{"name": SCOPE, "elite": True}]
        assert 4 not in state.equip_bag
    else:
        gear = state.equip_bag[3 if outcome == "other_slot" else 4]
        assert gear["name"] == SCOPE and gear["elite"] is (outcome != "normal") and not field[4, 2]["equips"]


def reported_r14(mode):
    before, after = scene(mode, "communicator", bearer="bench")
    for snapshot in (before, after):
        snapshot.update(round_num=14, level=6)
        snapshot["units"][0]["name"] = "空弦"
        names = ([SCOPE] if snapshot is before else []) + ["变形同构体"]
        snapshot["bench"][-1].update(equips=names, equip_items=[dict(name=n, elite=False) for n in names])
    return before, after


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
@pytest.mark.parametrize("late", [False, True])
def test_r14_archetto_recruits_greyy_and_combines_a_reserve_scope(mode, late):
    before, after = reported_r14(mode)
    state = run_communicator_flow(before, after, late)
    assert state.board_units[5, 3]["name"] == "空弦" and state.board_entity_ids[5, 3] == 47
    assert state.bench_units[9]["name"] == "承曦格雷伊" and state.bench_entity_ids[9] == 322
    assert state.bench_units[0]["name"] == "塔露拉" and state.bench_entity_ids[0] == 2019
    assert state.bench_units[0]["equips"] == ["变形同构体"]
    assert state.equip_entity_ids[4] == 323 and state.equip_bag[4]["name"] == SCOPE
    assert state.equip_bag[4]["elite"] is True


@pytest.mark.parametrize("bad", ["before_overflow", "after_overflow", "removed", "stand_in", "wrong_mode"])
def test_r14_rejects_ambiguous_bench_combinations(bad):
    pre, post = reported_r14("mode_multi_abyss")
    if bad.endswith("_overflow"):
        frame = pre if bad.startswith("before") else post
        frame["overflow_bench"] = [dict(entity_id=818, name="伊桑", y=-11, elite=False)]
    elif bad == "removed":
        post["bench"][-1]["removed"] = True
    elif bad == "stand_in":
        post["bench"][1].update(is_stand_in=True, canonical_name="承曦格雷伊")
    elif bad == "wrong_mode":
        post["mode_id"] = "mode_multi_other"
    assert settle(pre, post, "communicator") == (False, False)


@pytest.mark.parametrize("bad", ["wrong_item", "wrong_id", "wrong_gift", "duplicate", "missing"])
def test_loss_of_communicator_does_not_prove_an_unrelated_upgrade(bad):
    pre, post = roster("mode_multi_abyss", "worn")
    row = post["units"][1]
    if bad == "wrong_item":
        row["equip_items"][0]["name"] = "随身身份牌"
    elif bad == "wrong_id":
        row["entity_id"] += 1
    elif bad == "wrong_gift":
        post["bench"][-1]["name"] = "耶拉"
    elif bad == "duplicate":
        row["equip_items"] *= 2
    elif bad == "missing":
        row["equip_items"] = []
        row["equips"] = []
    assert settle(pre, post, "communicator") == (False, False)


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
@pytest.mark.parametrize("outcome", ["same_slot", "other_slot", "worn", "normal"])
def test_third_greyy_must_not_appear_as_an_unrelated_normal_recruit(mode, outcome):
    pre, post = roster(mode, outcome)
    for p in (pre, post):
        for slot in (1, 3):
            p["bench"].append(dict(slot=slot, occupied=True, entity_id=444 + slot, name="承曦格雷伊",
                                   elite=False, is_summon=False, equips=[], equip_items=[]))
    assert settle(pre, post, "communicator") == (False, False)


@pytest.mark.parametrize("fault", [
    "round", "mode", "gold", "other_target", "wrong_view", "missing", "same_equipment",
    "reused", "ineligible", "unknown", "stale_unit", "wrong_gear", "swapped_slots",
])
@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
def test_normal_gift_needs_matching_new_ids_and_an_unchanged_roster(mode, fault):
    pre, post = roster(mode, "normal")
    if fault == "round":
        post["round_num"] -= 1
    elif fault == "mode":
        post["mode_id"] = "mode_multi_abyss" if mode.startswith("mode_single") else "mode_single_20"
    elif fault == "gold":
        post["money"] += 1
    elif fault == "other_target":
        post["units"][0]["entity_id"] = 222
    elif fault == "wrong_view":
        post["view_seat"] = 2
    elif fault == "missing":
        post["equip_bag"][-1].pop("entity_id")
    elif fault == "same_equipment":
        post["equip_bag"][-1]["entity_id"] = 320
    elif fault == "reused":
        post["bench"][-1]["entity_id"] = 320
    elif fault == "ineligible":
        post["bench"][-1]["name"] = "耶拉"
    elif fault == "unknown":
        post["unknown_ids"] = [99]
    elif fault == "stale_unit":
        post["equip_bag"][-1]["entity_id"] = 2019
    elif fault == "wrong_gear":
        post["equip_bag"][-1]["name"] = "乌萨斯呼吸器"
    elif fault == "swapped_slots":
        post["equip_bag"][0]["entity_id"] = 789
    else:
        raise AssertionError(fault)
    assert settle(pre, post, "communicator") == (False, False)


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
@pytest.mark.parametrize("bad", ["", "money", "unit", "gift", "price", "round", "old_item", "source"])
def test_proven_communicator_promotion_returns_gear_and_opens_free_selection(mode, bad):
    from test_live_stability_fixes import _comm_promo_events

    before, after = _comm_promo_events()
    before.payload["mode_id"] = after.payload["mode_id"] = mode
    p = after.payload
    if bad == "money":
        p["money"] += 1
    elif bad == "unit":
        p["units"][0]["name"] = "铃兰"
    elif bad == "gift":
        p["equip_bag"][0]["name"] = "随身身份牌"
    elif bad == "price":
        p["shop_cards"][0]["price"] = 1
    elif bad == "round":
        p["round_num"] += 1
    elif bad == "old_item":
        p["equip_bag"][0]["entity_id"] = 50
    elif bad == "source":
        before.payload["equip_bag"][0].pop("entity_id")
    st = PacketMatchState()
    st.apply_event(before)
    brain = Obj(env=Obj(catalog=GameCatalog.load(DATA, difficulty_mode=mode)))
    receipt = PendingReceipt.for_equip(st, 1, (2, 2), brain)
    wait = ReceiptWait.begin(st, deepcopy(receipt))
    st.apply_event(after)
    wait.observe(after, st)
    assert (receipt.matches(after, st), wait.confirmed) == (not bad, not bad)


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
def test_actual_communicator_rule_upgrades_talulah_before_automatic_placement(mode, monkeypatch):
    """Fix only the two draws. Use the project's own recruitment and combination rules."""
    from env import EquipInst, StrongholdRLEnv, UnitInst

    before, after = roster(mode, "worn")
    sim = StrongholdRLEnv(data_dir=DATA, seed=13, difficulty_mode=mode)
    sim.reset()
    sim.round_num, sim.level, sim.money = before["round_num"], before["level"], before["money"]
    ops, gear = sim.catalog.operators, sim.catalog.equipments
    sim.board = [UnitInst(spec=ops[u["name"]]) for u in before["units"]]
    sim.bench = [UnitInst(spec=ops[u["name"]]) for u in before["bench"]]
    sim.board[1].equips = [EquipInst(spec=gear[SCOPE])]
    sim.equip_bag = [EquipInst(spec=gear["维式重锤"])]
    greyy = "承曦格雷伊"

    def draw(pool, **kwargs):
        return next(spec for spec in pool if spec.name == greyy)

    monkeypatch.setattr(sim, "_weighted_draw_op", draw)
    monkeypatch.setattr(sim._equipment_rng, "choice", lambda pool: next(eq for eq in pool if eq.name == SCOPE))
    # The offline trainer immediately rearranges the roster, a separate action in live play.
    monkeypatch.setattr(sim, "_auto_select_roster", lambda: None)
    assert sim.use_recruitment_item("简易通讯机", sim.board[0])
    assert sim.total_equip_merged == 1 and sim.money == after["money"]
    assert [eq.spec.name for eq in sim.equip_bag] == ["维式重锤"]
    for rows, units in ((after["units"], sim.board), (after["bench"], sim.bench)):
        assert [u.spec.name for u in units] == [row["name"] for row in rows]
        for row, unit in zip(rows, units):
            assert unit.elite == row.get("elite", False)
            assert [(eq.spec.name, eq.elite) for eq in unit.equips] == [
                (eq["name"], eq["elite"]) for eq in row.get("equip_items", [])
            ]
    assert settle(before, after, "communicator") == (True, True)
