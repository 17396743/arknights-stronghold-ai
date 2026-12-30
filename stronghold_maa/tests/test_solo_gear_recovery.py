"""Single-player recovery. Full snapshots may close an item use. No repeat on doubt."""
from dataclasses import replace
from types import SimpleNamespace as Obj
from unittest.mock import Mock
import copy

import pytest

from agent.packet_capture import PacketEvent
from agent.packet_fast import BackgroundPacketBridge, PacketMatchState
from agent.packet_receipts import PendingReceipt


def unit(name, ident, at, *, elite=False, items=()):
    row = dict(name=name, elite=elite, entity_id=ident, is_summon=False,
               equips=[nm for nm, _ in items],
               equip_items=[dict(name=nm, elite=gold) for nm, gold in items])
    if isinstance(at, tuple):
        return dict(row, col=at[0], row=at[1], facing="right")
    return dict(row, slot=at, occupied=True)


def item(name, ident, slot, elite=False):
    return dict(name=name, entity_id=ident, slot=slot, elite=elite, kind="equipment", occupied=True)


def snap(seq, promo=False, done=False):
    rows = [unit("卡达", 82, (2, 1), elite=True)]
    if promo or done:
        rows += [unit("艾雅法拉", 395, (3, 1), elite=True)]
        bag = [item("伊比利亚骨刺刀", 363, 3, True), item("精准狙击镜", 215, 4)]
    else:
        rows += [unit("艾雅法拉", 133, (3, 1), items=[("精准狙击镜", False), ("伊比利亚骨刺刀", True)]),
                 unit("艾雅法拉", 321, (3, 3))]
        bag = [item("简易通讯机", 394, 4)]
    names = ("妮芙", "帕拉斯", "锏") if promo else ("归溟幽灵鲨", "山", "拜松", "赫德雷", "铸铁")
    stock = [dict(slot=i, name=name, kind="operator", price=0 if promo else 3,
                  uncertain=False, bought=False) for i, name in enumerate(names, 6-len(names))]
    wait = [unit("真理", 370, 8, elite=True)]
    if done:
        wait.append(unit("妮芙", 398, 1))
    data = dict(source_msg=306, seat=1, my_seat=1, round_num=15, mode_id="mode_single_20",
                money=0, level=5, hp=18, is_rest_phase=True, is_battle=False, is_ready=False,
                is_question_round=False, is_decision_phase=False, frozen=False, shop_capacity=6,
                inventory_observed=True, roster_known=True, in_promo_pick=promo,
                units=rows, bench=wait, overflow_bench=[], equip_bag=bag, shop_cards=stock)
    return PacketEvent(seq=seq, ts=seq, kind="round_sync", payload=data)


def receipt(state):
    ops = {"卡达": Obj(tier=1, all_covenants=("奥术", "灵巧")),
           "艾雅法拉": Obj(tier=4, all_covenants=("莱塔尼亚", "奥术"))}
    return PendingReceipt.for_equip(state, 4, (2, 1), Obj(env=Obj(catalog=Obj(operators=ops))))


def gift_brain():
    return Obj(env=Obj(catalog=Obj(operators={
        "地灵": Obj(tier=1, all_covenants=("莱塔尼亚", "独行")),
        "车尔尼": Obj(tier=3, all_covenants=("莱塔尼亚", "坚守")),
        "折光": Obj(tier=2, all_covenants=("莱塔尼亚", "精准")),
    })), record=Mock())


def gift_frames(board=False):
    a, b = snap(175), snap(176)
    for e in (a, b):
        p = e.payload
        p.update(round_num=6, level=3, hp=16, units=[unit("卡达", 77, (3, 1))],
                 bench=[unit("折光", 48, 5)], equip_bag=[item("盟约之币", 64, 3)])
        if board:
            p["units"].append(unit("地灵", 61, (2, 1)))
        else:
            p["bench"].append(unit("地灵", 61, 7))
    a.payload["equip_bag"].append(item("简易通讯机", 100, 4))
    b.payload["bench"].append(unit("车尔尼", 101, 6))
    b.payload["equip_bag"].append(item("莱塔尼亚小鼓", 102, 4))
    return a, b


@pytest.mark.parametrize("board", [False, True])
@pytest.mark.parametrize("other_pair", [False, True])
def test_recruit_gift_one_use_no_timeout_even_when_a_different_recruit_could_merge(board, other_pair):
    from agent.packet_fast import PacketFastController

    a, b = gift_frames(board)
    if other_pair:
        for e in (a, b):
            e.payload["bench"].append(unit("折光", 90, 8))
    source = Mock()
    source.status.return_value = Obj(state="running")
    brain = gift_brain()
    pf = PacketFastController(source, owner=Obj(geo=Mock()), brain=brain, actor=Mock())
    pf.state.apply_event(a)
    choice = Obj(kind="equip", raw={"item": 304, "target": 61}, slot=4)
    seat = Obj(pieces={304: {"slot": 4}, 61: {"cell": (2, 1)} if board else {"slot": 7}})
    ok, proof = pf._execute_alphaark_choice(choice, Obj(width=1280, height=720, shop_expanded=False),
                                           seat, dry_run=False)
    assert ok and proof and bool(proof.recruit_merges) == other_pair
    source.poll_events.side_effect = [[b]]
    retry = Mock(side_effect=AssertionError("would consume the new gift"))
    assert pf._wait_ack_with_retry(1, "equip", retry, retries=1, is_equip_action=True,
                                   pause_on_timeout=True, on_status=None, receipt=proof) == (True, False)
    pf._record_alphaark_receipt(choice, proof)
    assert pf.state.equip_entity_ids == {3: 64, 4: 102}
    assert pf.state.bench_entity_ids[6] == 101 and pf.state.bench_units[6]["name"] == "车尔尼"
    assert len(pf.actor.method_calls) == 1 and not proof.can_retry(pf.state)
    brain.record.assert_called_once_with("equip")
    assert pf.trace.ack_timeouts == 0
    retry.assert_not_called()


@pytest.mark.parametrize("bad", [
    "slot", "other_equipment", "gold_item", "identity", "reuse_consumed", "reuse_owner", "duplicate",
    "missing_item", "missing_operator", "same_occupant", "other_bench", "removed", "old_unit", "board",
    "unknown", "gift", "copy", "target", "tier", "bond", "stand_in", "contradiction", "elite", "summon",
    "money", "shop", "free", "ready", "different_mode", "different_seat", "stale", "incremental", "source",
    "missing", "overflow", "promo", "live_item", "rejected", "gear", "stale_level", "new_owner",
])
def test_solo_recruit_gift_needs_unique_personal_entities_and_known_trait(bad):
    a, b = gift_frames()
    brain = gift_brain()
    p = b.payload
    reward, person = p["equip_bag"][-1], p["bench"][-1]
    if bad == "slot": p["equip_bag"][0]["slot"], reward["slot"] = 4, 3
    if bad == "other_equipment": p["equip_bag"][0]["name"] = "见钱眼开玩偶"
    if bad == "gold_item": reward["elite"] = True
    if bad == "identity": p["equip_bag"][0]["entity_id"] = 111
    if bad == "reuse_consumed": reward["entity_id"] = 100
    if bad == "reuse_owner": person["entity_id"] = 61
    if bad == "duplicate": reward["entity_id"] = 101
    if bad == "missing_item": del reward["entity_id"]
    if bad == "missing_operator": del person["entity_id"]
    if bad == "same_occupant": p["bench"][0]["entity_id"] = 122
    if bad == "other_bench": p["bench"].append(unit("星源", 124, 9))
    if bad == "removed": del p["bench"][0]
    if bad == "old_unit": person["entity_id"] = 100
    if bad == "board": p["units"][0]["entity_id"] = 193
    if bad == "unknown": person["name"] = "新干员"
    if bad == "gift": reward["name"] = "萨尔贡浓茶"
    if bad == "copy":
        for e in (a, b):
            e.payload["bench"].extend([unit("车尔尼", 51, 1), unit("车尔尼", 52, 2)])
    if bad == "target": a.payload["bench"][1]["is_summon"] = True
    if bad == "tier": brain.env.catalog.operators["车尔尼"].tier = 4
    if bad == "bond": brain.env.catalog.operators["地灵"].all_covenants = ("奥术", "莱塔尼亚")
    if bad == "stand_in": person.update(is_stand_in=True, canonical_name="星源")
    if bad == "contradiction": p["is_question_round"] = True
    if bad == "elite": person["elite"] = True
    if bad == "summon": person["is_summon"] = True
    if bad == "money": p["money"] = 1
    if bad == "shop": p["shop_cards"][-1]["price"] += 1
    if bad == "free": p["free_refreshes"] = 1
    if bad == "ready": p["is_ready"] = True
    if bad == "different_mode": p["mode_id"] = "mode_single_1"
    if bad == "different_seat": p["seat"] = 2
    if bad == "stale": b = replace(b, seq=175)
    if bad == "incremental": p["incremental"] = True
    if bad == "source": p["source_msg"] = 354
    if bad == "missing": del p["inventory_observed"]
    if bad == "overflow": p["overflow_bench"] = [unit("星源", 181, 11)]
    if bad == "promo": p["in_promo_pick"] = True
    if bad == "live_item": reward["name"] = "简易通讯机"
    if bad == "gear": person.update(equips=["盟约之币"], equip_items=[dict(name="盟约之币", elite=False)])
    if bad == "stale_level": p["level"] = 4
    if bad == "new_owner": p["bench"][1]["name"] = "伊桑"
    state = PacketMatchState()
    state.apply_event(a)
    proof = PendingReceipt.for_equip(state, 4, 7, brain)
    if bad == "rejected": proof.rejected = True
    state.apply_event(b)
    assert not proof.matches(b, state)


def test_communicator_triple_returns_gear_in_consumed_slot():
    state = PacketMatchState()
    state.apply_event(snap(1))
    proof = receipt(state)
    e = snap(2, promo=True)
    state.apply_event(e)
    assert proof.matches(e, state)
    assert not proof.can_retry(state)


@pytest.mark.parametrize("bad", ["seat", "mode", "source", "wrong_gold", "dup", "elite_id", "no_promo",
                                  "other_sale", "wrong_gear", "unrelated", "old_item", "partial",
                                  "unknown", "new_gear", "wrong_target", "cancelled", "stale", "nonop", "same_card", "bad_slot", "extra"])
def test_triple_needs_personal_inventory_and_exact_returns(bad):
    s = PacketMatchState()
    s.apply_event(snap(1))
    r = receipt(s)
    e = snap(2, promo=True)
    p = e.payload
    if bad == "seat": p["seat"] = 2
    if bad == "mode": p["mode_id"] = "mode_multi_abyss"
    if bad == "source": p["source_msg"] = 310
    if bad == "wrong_gold": p["money"] = 1
    if bad == "dup": p["equip_bag"].append(copy.copy(p["equip_bag"][0]))
    if bad == "elite_id": p["units"][-1]["entity_id"] = 133
    if bad == "no_promo": p["in_promo_pick"] = False
    if bad == "other_sale": p["bench"].clear()
    if bad == "wrong_gear": p["equip_bag"][1]["name"] = "莱塔尼亚小鼓"
    if bad == "unrelated": p["units"][0]["entity_id"] = 9
    if bad == "old_item": p["equip_bag"][1]["entity_id"] = 394
    if bad == "partial": p["incremental"] = True
    if bad == "unknown": p["unknown_ids"] = [123456]
    if bad == "new_gear": p["equip_bag"][0]["elite"] = False
    if bad == "wrong_target": r = PendingReceipt.for_equip(s, 4, (0, 0), None)
    if bad == "nonop": p["shop_cards"][0]["kind"] = "equipment"
    if bad == "same_card": p["shop_cards"][0]["name"] = p["shop_cards"][1]["name"]
    if bad == "bad_slot": p["shop_cards"][0]["slot"] = 1
    if bad == "extra": p["equip_bag"].append(item("维式重锤", 601, 0))
    if bad == "cancelled": r.rejected = True
    if bad == "stale": e = replace(e, seq=1)
    s.apply_event(e)
    assert not r.matches(e, s)


def test_communicator_in_real_wait_loop_needs_one_gesture_and_zero_retries():
    from agent.packet_fast import PacketFastController
    source = Mock()
    source.status.return_value = Obj(state="running")
    brain = Obj(env=Obj(catalog=Obj(operators={
        "卡达": Obj(tier=1, all_covenants=("奥术", "灵巧")),
        "艾雅法拉": Obj(tier=4, all_covenants=("莱塔尼亚", "奥术")),
    })), record=Mock())
    pf = PacketFastController(source, owner=Obj(geo=Mock()), brain=brain, actor=Mock())
    pf.state.apply_event(snap(1))
    choice = Obj(kind="equip", raw={"item": 320, "target": 82}, slot=4)
    seat = Obj(pieces={320: {"slot": 4}, 82: {"cell": (2, 1)}})
    ok, proof = pf._execute_alphaark_choice(choice, Obj(width=1280, height=720, shop_expanded=False),
                                           seat, dry_run=False)
    assert ok and proof
    source.poll_events.side_effect = [[snap(2, promo=True)]]
    retry = Mock(side_effect=AssertionError("would equip the returned scope"))
    assert pf._wait_ack_with_retry(1, "equip", retry, retries=1, is_equip_action=True,
                                   pause_on_timeout=True, on_status=None, receipt=proof) == (True, False)
    pf._record_alphaark_receipt(choice, proof)
    assert len(pf.actor.method_calls) == 1 and pf.trace.ack_timeouts == 0
    assert pf.state.in_promo_pick and pf.state.equip_entity_ids[4] == 215
    retry.assert_not_called()
    source.poll_events.assert_called_once()
    brain.record.assert_called_once_with("equip")


def bridge():
    b = BackgroundPacketBridge(Mock())
    s = b.pf.state
    s.apply_event(snap(1))
    b._seen_match_epoch = s.match_epoch
    r = receipt(s)
    s.apply_event(snap(2, promo=True))
    turn = (s.match_epoch, s.round_num)
    b.pf._unconfirmed_equip = r
    mc = dict(force_continue=True, paused=False, pending_commands=[], click_inspect_uncertain=True)
    b.pf._read_manual_control_safe = Mock(side_effect=lambda: dict(mc))
    b.pf.project_to_controller = Mock()
    b.pf._check_source_unreadable = Mock(return_value=None)
    b._recover_turn(turn, "ack_timeout", {"failed_kind": "equip", "actions": []})
    return b, turn, mc


def push(b, event):
    b.pf.state.apply_event(event)
    b._handle_round_or_match_transition([event])
    return replace(b.pf.state.to_live_screen_state(), shop_expanded=True)


@pytest.mark.parametrize("msg", [306,354])
def test_ocr_releases_after_completed_gear_and_verified_paid_shop(msg):
    b, turn, mc = bridge()
    with b.suspend_projection_for_ocr():
        assert not b.resume_from_ocr(turn, push(b, snap(3, promo=True)))
        done = snap(4, done=True)
        if msg == 354:
            done.payload.update(source_msg=354, action="buy", ack_seq=24, replace_shop=True, incremental=False)
            done = replace(done, kind="action_ack")
        screen = push(b, done)
        assert b.resume_from_ocr(turn, screen)
        assert b._recovery_turn is None and b.pf._unconfirmed_equip is None
        assert not b.resume_from_ocr(turn, screen)
        b.pf.project_to_controller.assert_called_once()
        assert not b.pf.trace.degraded_reason


@pytest.mark.parametrize("fault", ["same_item", "same_id", "missing_id", "no_force", "paused",
                                    "seconds", "manual", "gap", "money", "hidden", "partial", "bad_seat",
                                    "shop", "new_round", "new_match", "lost", "move", "unknown", "slot",
                                    "conflict", "bad_mode", "wrong_name", "stale", "not_suspended"])
def test_ocr_must_not_give_control_to_stale_or_ambiguous_data(fault):
    b, turn, mc = bridge()
    e = snap(4, done=True)
    p = e.payload
    if fault == "same_item": p["equip_bag"] = [item("简易通讯机", 394, 1)]
    if fault == "same_id": p["equip_bag"][1]["entity_id"] = 394
    if fault == "missing_id": p["equip_bag"][1].pop("entity_id")
    if fault == "no_force": mc["force_continue"] = False
    if fault == "paused": mc["paused"] = True
    if fault == "manual": mc["pending_commands"] = ["x"]
    if fault == "gap": p["units"].append(copy.copy(p["units"][-1]))
    if fault == "partial": p["incremental"] = True
    if fault == "bad_seat": p["seat"] = 3
    if fault == "new_round": p["round_num"] = 1
    if fault == "new_match": b.pf.state.match_epoch += 1
    if fault == "lost": b.pf._check_source_unreadable.return_value = Obj()
    if fault == "move": b.pf._pending_move = PendingReceipt(b.pf.state,"layout")
    if fault == "unknown": p["unknown_ids"] = [1]
    if fault == "slot": p["equip_bag"].append(copy.copy(p["equip_bag"][0]))
    if fault == "bad_mode": p["mode_id"] = "mode_multi_abyss"
    if fault == "wrong_name": p["equip_bag"][0]["name"] = ""
    if fault == "stale": e = replace(e,seq=2)
    with b.suspend_projection_for_ocr():
        screen = push(b, e)
        if fault == "seconds" and b._recovery_sync_at: b._recovery_sync_at -= 15.
        if fault == "money": screen = replace(screen,money=12)
        if fault == "hidden": screen = replace(screen,shop_expanded=False)
        if fault == "shop": screen = replace(screen,shop_cards={})
        if fault == "conflict": push(b, replace(snap(5, done=True),kind="equip_sync"))
        if fault == "not_suspended": b._projection_suspended = False
        assert not b.resume_from_ocr(turn, screen)
        b.pf.project_to_controller.assert_not_called()
