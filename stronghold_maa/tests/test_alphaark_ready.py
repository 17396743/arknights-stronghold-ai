"""Independent examples of the AlphaArk purchase-end review, no device or model files."""
import math
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from agent.alphaark_policy import AlphaArkBrain, Seat
from agent.alphaark_ready import DEFAULT_READY_REVIEW_PCT, live_ready_threshold, normalize_ready_review_pct, ranked_probabilities


def case(kind="equip"):
    brain = AlphaArkBrain.__new__(AlphaArkBrain)
    brain.variant = "alphaark_carry_v23"
    brain._new_round(12)
    brain.upgrade_blocked_round = None
    rows = [dict(kind="end", logit=2.0256),
            dict(kind=kind, item=300, target=202, source=201, uid=109, logit=1.9759),
            dict(kind="sell", uid=109, logit=1.89)]
    brain.runner = Mock()
    brain.runner.request.return_value = dict(phase="econ", tokens=30, value=2., ranked=rows)
    seat = Seat(dict(promo=False, round=12, board=[], bag=[], bench=[], cap=8, unknown_bench=[]))
    seat.add("board", dict(uid=201, cell=[1, 0], name="华法琳", items=[]))
    seat.add("board", dict(uid=202, cell=[2, 0], name="承曦格雷伊", items=[{"name": "多功能补剂"}]))
    seat.add("bag", dict(uid=300, name="迅捷作战粮", slot=0))
    seat.add("bench", dict(uid=109, name="杰克", slot=9))
    seat.state.update(money=4, level=1, upgrade=3, free=0, unknown_bag=[])
    seat.slots[0] = 3
    st = NS(is_battle=False, is_ready=False, remaining_deploy=1, frozen=False,
            refresh_cost=1, upgrade_cost=3, shop_cards={3: NS(name="精准狙击镜", kind="equipment", price=2)})
    return brain, seat, st, rows


@pytest.mark.parametrize("preview", [False, True])
def test_full_bench_blocks_recall_until_space_reopens(preview):
    # 雷电 14 R11，账本只记得 8 格，当前识别确认 10 格占满，不能撤回。
    brain, seat, st, rows = case()
    for slot in (0, 2, 3, 4, 5, 6, 7):
        seat.add("bench", dict(uid=100 + slot, slot=slot, name="陨星"))
    rows[:] = [dict(kind="bench", uid=201, logit=3.072), dict(kind="refresh", logit=1.2)]
    st.hand_full = True
    assert brain.decide(seat, st, preview=preview).kind == "refresh"
    assert brain.eligible_probabilities(rows, seat, st) == {1: 1.0}
    st.hand_full = False
    assert brain.decide(seat, st, preview=preview).kind == "bench"
    seat.state["unknown_bench"] = [1, 8]
    assert brain.decide(seat, st, preview=preview).kind == "refresh"


def test_full_hand_does_not_allow_recall_as_end_replacement():
    brain, seat, st, rows = case()
    st.hand_full = True
    rows[:] = [dict(kind="end", logit=1.), dict(kind="bench", uid=201, logit=.9)]
    choice = brain.decide(seat, st, ready_review_pct=60, ready_review_actions={"bench"})
    assert choice.kind == "end"
    assert brain.eligible_probabilities(rows, seat, st) == {0: 1.0}
    st.hand_full = False
    assert brain.decide(seat, st, ready_review_pct=60, ready_review_actions={"bench"}).kind == "bench"


def test_threshold_exactly_half_and_disabled_leave_order_untouched():
    b, seat, st, rows = case()
    assert b.decide(seat, st, ready_review_pct=0).kind == "end"
    assert b.decide(seat, st, ready_review_pct=30).kind == "end"
    rows.pop()
    rows[0]["logit"] = rows[1]["logit"] = 2000.0
    assert ranked_probabilities(rows) == (0.5, 0.5)
    assert b.decide(seat, st, ready_review_pct=50).kind == "end"
    assert b.decide(seat, st, ready_review_pct=60).kind == "equip"


@pytest.mark.parametrize("pct,action", [(50, "equip"), (55, "equip"), (59.99, "equip"), (60, "end"), (60.01, "end")])
def test_default_at_sixty_percent(pct, action):
    assert DEFAULT_READY_REVIEW_PCT == 60
    b, seat, st, rows = case()
    rows.pop()
    rows[0]["logit"] = math.log(pct / 100.)
    rows[1]["logit"] = math.log(1. - pct / 100.)
    c = b.decide(seat, st, ready_review_pct=DEFAULT_READY_REVIEW_PCT)
    assert c.kind == action
    assert "门槛 60%" in c.ready_review


@pytest.mark.parametrize("threshold,expected", [(0, 0), (50, 1), (60, 2)])
def test_round_twelve_link_chain_recalculates_until_model_end(threshold, expected):
    """Reproduce the three end probabilities seen in the live trace and its replay."""
    b, seat, st, rows = case()
    b.env = Mock()
    seat.add("board", dict(uid=203, cell=[3, 0], name="圣聆初雪", items=[]))
    # The second link is below a third of End's probability, but still ranks second.
    for i, (end, link) in enumerate(((.2886, .1131), (.5067, .1319), (.9319, .04))):
        src, dst = [(201, 202), (202, 203), (203, 201)][i]
        # Split the rest of the mass across lower-priority actions.
        tail = [dict(kind=k, uid=uid) for uid in (201, 202, 203) for k in ("sell", "bench")]
        rows[:] = [dict(kind="end", logit=math.log(end)),
                   dict(kind="link", source=src, target=dst, logit=math.log(link))]
        rows.extend(dict(row, logit=math.log((1 - end - link) / len(tail))) for row in tail)
        choice = b.decide(seat, st, ready_review_pct=threshold)
        if choice.kind == "end":
            break
        assert choice.kind == "link"
        b.record("link", uid=choice.raw["source"], dest=choice.raw["target"])
    assert choice.kind == "end" and len(b.links) == expected
    assert b.runner.request.call_count == expected + 1


def test_review_repeats_after_new_actions_in_the_same_round():
    b, seat, st, rows = case()
    c = b.decide(seat, st, ready_review_pct=50)
    assert c.kind == "equip" and c.slot == 0 and c.raw is rows[1]
    assert b.last_decision["rank"] == 2 and b.last_decision["logit"] == rows[1]["logit"]
    assert "50%" in c.ready_review and "使用装备" in c.ready_review
    b.runner.request.assert_called_once_with("rank", seat.state)
    seat.pieces[202]["items"].append({"name": "迅捷作战粮"})
    seat.state["bag"].clear()
    seat.pieces.pop(300)
    rows[1] = dict(kind="link", source=201, target=202, logit=1.9759)
    assert b.decide(seat, st, ready_review_pct=50).kind == "link"
    b.links[201] = 202
    assert b.decide(seat, st, ready_review_pct=60).kind == "sell"
    seat.add("bag", dict(uid=303, slot=3, name="随身身份牌"))
    rows[1] = dict(kind="equip", item=303, target=201, logit=1.9759)
    assert b.decide(seat, st, ready_review_pct=50).kind == "equip"
    rows[0]["logit"] = 20
    assert b.decide(seat, st, ready_review_pct=50).kind == "end"


@pytest.mark.parametrize("kind", ["buy", "sell", "refresh", "level", "freeze", "field", "bench", "equip", "link"])
def test_any_legal_economic_action_can_replace_low_probability_end(kind):
    b, seat, st, rows = case(kind)
    b.layout = Mock(return_value={"plan": [dict(cell=[3, 0], dir="right")]})
    if kind == "bench":
        rows[1]["uid"] = 201
    if kind == "buy":
        rows[1].update(idx=0, price=2)
    if kind == "equip":
        seat.pieces[300]["name"] = "寻呼模块"
    c = b.decide(seat, st, ready_review_pct=50)
    assert c.kind == kind and c.raw is rows[1]
    assert b.last_decision["rank"] == 2
    if kind == "field":
        assert c.placement["cell"] == [3, 0]
        b.layout.assert_called_once_with(seat, 109)
    if kind == "buy":
        assert c.slot == 3


def test_even_a_distant_next_action_is_eligible():
    b, seat, st, rows = case("freeze")
    rows[1]["logit"] = 0.0
    rows[2:] = [dict(kind="sell", uid=109, logit=-.1) for _ in range(15)]
    p, p_next, *_ = ranked_probabilities(rows)
    assert p < .5 and p_next < p / 3
    assert b.decide(seat, st, ready_review_pct=50).kind == "freeze"


@pytest.mark.parametrize("what", ["off", "rejected", "locked", "unverified", "already_ready", "battle"])
def test_keep_normal_guards_and_fallback_to_ready_if_no_valid_actions(what):
    b, seat, st, rows = case()
    opts = dict(ready_review_pct=50)
    rows[2] = dict(kind="refresh", logit=1.8)
    seat.state["money"] = 0
    if what == "off":
        opts["auto_equip"] = False
    elif what == "rejected":
        opts["rejected_equips"] = {(0, None)}
    elif what == "locked":
        opts["locked"] = {"equip_bag"}
    elif what == "unverified":
        opts["blocked"] = {("unverified", 202)}
    elif what == "already_ready":
        st.is_ready = True
    elif what == "battle":
        st.is_battle = True
    c = b.decide(seat, st, **opts)
    assert c.kind == "end" and b.last_decision["rank"] == 1
    if what not in ("already_ready", "battle"):
        assert "没有其他可执行动作" in c.ready_review


def test_blocked_candidates_do_not_hide_a_later_legal_action():
    b, seat, st, rows = case("field")
    st.remaining_deploy = 0
    b.layout = Mock()
    rows[2:] = [dict(kind="equip", item=300, target=202, logit=1.89),
                dict(kind="refresh", logit=1.83)]
    c = b.decide(seat, st, auto_equip=False, ready_review_pct=60)
    b.layout.assert_not_called()
    assert c.kind == "refresh" and b.last_decision["rank"] == 4
    assert "第 4 名" in c.ready_review and b.last_decision["logit"] == 1.83


@pytest.mark.parametrize("available", [True, False])
def test_speculation_dice_remain_blocked_during_review(available):
    b, seat, st, rows = case("equip")
    seat.pieces[300]["name"] = "投机骰子"
    rows[2] = dict(kind="freeze", logit=1.89)
    st.frozen = not available
    c = b.decide(seat, st, ready_review_pct=60)
    assert c.kind == ("freeze" if available else "end")
    assert b.last_decision["rank"] == (3 if available else 1)
    assert "投机骰子会替换当前策略" in b.last_decision["reason"]


def test_do_not_replace_unconfirmed_sale_with_a_different_sale():
    b, seat, st, rows = case("sell")
    rows[2] = dict(kind="sell", uid=202, logit=1.89)
    c = b.decide(seat, st, blocked={("unverified", 109)}, ready_review_pct=50)
    assert c.kind == "end"
    assert "不改卖" in b.last_decision["reason"]


def test_cannot_sell_last_deployed_unit_to_defer_ready():
    b, seat, st, rows = case("sell")
    seat.state["board"].pop()
    rows[1]["uid"] = 201
    rows[2] = dict(kind="freeze", logit=1.89)
    st.frozen = True
    assert b.decide(seat, st, ready_review_pct=50).kind == "end"


def test_first_available_end_uses_eligible_mass_and_retains_original_rank():
    b, seat, st, rows = case()
    rows.insert(0, dict(kind="equip", item=300, target=202, logit=2.2))
    rows[2].update(kind="link")
    c = b.decide(seat, st, auto_equip=False, ready_review_pct=50)
    assert c.kind == "link" and b.last_decision["rank"] == 3
    assert f"{ranked_probabilities(rows[1:])[0]:.2%}" in c.ready_review


@pytest.mark.parametrize("target,cap", [(202, 2), (109, 2), (201, 6)])
def test_coupon_skips_full_board_or_bench_but_uses_the_last_free_slot(target, cap):
    b, seat, st, rows = case()
    seat.pieces[300]["name"] = "一次性促销券"
    if cap == 6:
        seat.pieces[target].update(name="补位干员", canonical_name="暴躁铁皮")
    items = seat.pieces[target]["items"] = [{"name": "聚合急救箱"}] * (cap - 1)
    rows[:] = [dict(kind="equip", item=300, target=target, logit=3),
               dict(kind="equip", item=300, target=201 if target != 201 else 202, logit=2),
               dict(kind="end", logit=1)]
    assert b.decide(seat, st, ready_review_pct=60).raw == rows[0]
    items.append({"name": "动能轰击弩"})
    assert b.decide(seat, st, ready_review_pct=60).raw == rows[1]
    assert "满装" in b.last_decision["reason"]


def test_r14_held_coupon_does_not_turn_a_ready_decision_into_a_sell_chain():
    b, seat, st, rows = case()
    seat.pieces[300].update(name="一次性促销券", slot=4)
    seat.pieces[109].update(name="陨星", items=[{"name": "聚合急救箱"}, {"name": "动能轰击弩"}])
    for i in range(13):
        area = "board" if i < 6 else "bench"
        seat.add(area, dict(uid=i, name="测试", items=[], **({"cell": [i, 1]} if i < 6 else {"slot": i - 6})))
    holds = {(4, None)}
    # 16 blocked coupon targets used to account for 98.82% of the ranking.
    targets = [uid for uid in seat.pieces if uid != 300]
    raw = .0082
    mass = raw / .6958
    rows[:] = [dict(kind="equip", item=300, target=uid, logit=math.log((1 - mass) / 16))
               for uid in targets]
    rows.extend([dict(kind="end", logit=math.log(raw)),
                 dict(kind="sell", uid=109, logit=math.log(mass * .2128)),
                 dict(kind="sell", uid=201, logit=math.log(mass * .0914))])
    assert ranked_probabilities(rows)[16] == pytest.approx(raw)
    c = b.decide(seat, st, rejected_equips=holds, ready_review_pct=60)
    assert c.kind == "end" and "69.58%" in c.ready_review and "排除 16" in c.ready_review
    assert b.last_decision["reason"].count("消耗情况不明") == 1
    assert b.decide(seat, st, rejected_equips=holds, ready_review_pct=70).kind == "sell"
    seat.add("bag", dict(name="伪装服", uid=303, slot=3))
    rows.insert(17, dict(kind="equip", item=303, target=201, logit=math.log(raw / .4927 - mass)))
    c = b.decide(seat, st, rejected_equips=holds, ready_review_pct=60)
    assert c.kind == "equip" and c.slot == 3 and "49.27%" in c.ready_review
    assert b.decide(seat, st, ready_review_pct=60).slot == 4


def test_masked_softmax_handles_extreme_scores_without_extra_layout():
    b, seat, st, rows = case("field")
    b.layout = Mock(side_effect=AssertionError("no placement for an unselected candidate"))
    rows[0]["logit"] = 4
    rows.insert(0, dict(kind="equip", item=300, target=201, logit=2000))
    ps = b.eligible_probabilities(rows, seat, st, rejected_equips={(0, 201)})
    assert list(ps) == [1, 2, 3] and sum(ps.values()) == pytest.approx(1)
    assert b.decide(seat, st, rejected_equips={(0, 201)}, ready_review_pct=60).kind == "end"
    b.layout.assert_not_called()


def test_unselected_price_conflict_is_ineligible_but_selected_one_still_reconciles():
    from agent.alphaark_policy import AlphaArkPriceMismatch
    b, seat, st, rows = case("buy")
    rows[1].update(idx=0, price=1)
    rows.pop()
    assert b.decide(seat, st, ready_review_pct=60).kind == "end"
    rows[0]["logit"] = 0
    rows.reverse()
    with pytest.raises(AlphaArkPriceMismatch):
        b.decide(seat, st, ready_review_pct=60)


def test_packet_advice_uses_same_holds_and_expires_them_with_round_and_match(monkeypatch):
    from agent.packet_fast import PacketFastController
    from agent.battle_advisor import BattleAdvisor
    from test_packet_fast import _ScriptedPacketSource
    b, seat, st, rows = case()
    seat.pieces[300]["name"] = "一次性促销券"
    st.round_num = seat.state["round"]
    rows[:] = [dict(kind="equip", item=300, target=201, logit=10),
               dict(kind="refresh", logit=8),
               dict(kind="end", logit=1),
               dict(kind="sell", uid=109, logit=0)]
    from agent.alphaark_policy import ACT_REFRESH
    b.env = NS(round_num=st.round_num)
    advisor = BattleAdvisor()
    monkeypatch.setattr(advisor, "_ensure_live_state", lambda *_: st)
    monkeypatch.setattr(advisor, "_extract_owner_view", lambda *_: dict(board_unit_records={}, auto_equip=True))
    monkeypatch.setattr(advisor, "_build_alphaark_readonly_seat", lambda *_: (seat, seat.state, set(), "m01"))
    pf = PacketFastController(_ScriptedPacketSource([]), owner=None, brain=b)
    pf.state.round_num = st.round_num
    monkeypatch.setattr(pf, "_get_advisor", lambda: advisor)
    monkeypatch.setattr(pf, "_state_for_alphaark_observe", lambda s: s)
    turn = (pf.state.match_epoch, st.round_num)
    pf._held_equip_slots[0] = turn
    pf._held_shop_actions[ACT_REFRESH] = turn
    pf._refresh_advisor(None, b, st)
    assert pf.last_advice.ready_probability == pytest.approx(1.0)
    assert pf.last_advice.ready_rank == 1
    assert [item.kind for item in pf.last_advice.advices] == ["end"]
    for epoch, rnd in [(turn[0], turn[1] + 1), (turn[0] + 1, turn[1])]:
        pf.state.match_epoch, pf.state.round_num = epoch, rnd
        st.round_num = seat.state["round"] = rnd
        pf._refresh_advisor(None, b, st)
        assert pf.last_advice.ready_rank == 3
        assert pf.last_advice.advices[0].kind == "equip"


def test_target_specific_advice_filters_do_not_leak_to_the_next_action():
    b, seat, st, rows = case()
    c = b.decide(seat, st, rejected_equips={(0, 202)}, ready_review_pct=50)
    assert c.kind == "end" and b.current_advice_limits(seat.state)[2] == {(0, 202)}
    assert not b.current_advice_limits(dict(seat.state, steps=1))[2]
    assert not b.current_advice_limits(dict(seat.state, bag=[]))[2]
    assert b.decide(seat, st, ready_review_pct=50).kind == "equip"
    assert not b.current_advice_limits(seat.state)[2]


def test_explicitly_disabled_review_keeps_first_available_end():
    b, seat, st, rows = case()
    rows.insert(0, dict(kind="equip", item=300, target=202, logit=2.2))
    c = b.decide(seat, st, auto_equip=False, ready_review_pct=0)
    assert c.kind == "end" and not c.ready_review and b.last_decision["rank"] == 2


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 8.0, None])
def test_invalid_or_unsorted_alternative_preserves_end(bad):
    b, seat, st, rows = case()
    rows[1]["logit"] = bad
    assert b.decide(seat, st, ready_review_pct=50).kind == "end"


def test_manual_control_and_old_preferences():
    def gate(**changes):
        return live_ready_threshold(dict(ready_review_enabled=True, ready_review_pct=50, **changes))
    assert gate() == 50
    assert gate(paused=True) == gate(pending_commands=["stop"]) == 0
    assert gate(control_unavailable=True) == 0
    assert not live_ready_threshold({"ready_review_pct": 60})
    assert normalize_ready_review_pct(99) == 99
    for bad in (True, [], None, "60", 0, 101):
        assert normalize_ready_review_pct(bad) == 60


@pytest.mark.parametrize("threshold,expected", [(60, 2), (50, 2), (0, 0)])
@pytest.mark.parametrize("remaining", [None, 19, 5])
def test_packet_runs_multiple_reviewed_links_and_then_readies(tmp_path, threshold, expected, remaining):
    import time
    from agent.coop_support import CoopPrepBudget, coop_turn_prep_limit_sec
    from agent.packet_capture import PacketEvent
    from agent.packet_fast import PacketFastController
    from test_packet_fast import _DummyActor, _ScriptedPacketSource, _make_controller

    source_budget = []

    class Runner:
        def request(self, op, payload=None):
            if op == "status":
                return {"ok": True}
            if op == "catalog":
                return {"operators": ["慕斯", "折桠", "霜叶"], "items": []}
            board = payload["board"]
            if op == "layout":
                return {"plan": [dict(uid=p["uid"], cell=p["cell"], dir=p["dir"]) for p in board]}
            assert op == "rank"
            source_budget.append(pf.state.current_prep)
            idx = len(payload["links"])
            top = [dict(kind="end", logit=1.0)]
            if idx < 2:
                top += [dict(kind="link", source=board[idx]["uid"], target=board[2]["uid"], logit=.9),
                        dict(kind="sell", uid=board[0]["uid"], logit=.8)]
            return dict(phase="econ", value=1., tokens=10, ranked=top)

    units = [dict(col=i+2, row=0, name=n, facing="right", elite=False)
             for i, n in enumerate(("慕斯", "折桠", "霜叶"))]
    start = PacketEvent(seq=1, ts=1., kind="round_sync", payload=dict(
        round=4, money=10, level=3, hp=18, upgrade_cost=4, refresh_cost=1, frozen=False,
        map_id="m01", is_rest_phase=True, shop_expanded=True, units=units,
        shop_cards=[dict(slot=2, name="慕斯", kind="operator", price=2)]))
    ready = PacketEvent(seq=2, ts=2., kind="action_ack",
                        payload=dict(action="ready", is_ready=True, is_rest_phase=False))
    owner = _make_controller(tmp_path)
    owner.read_manual_control = lambda: dict(ready_review_enabled=bool(threshold), ready_review_pct=threshold, auto_equip=True)
    b = AlphaArkBrain(data_dir=owner.data_dir, runner=Runner())
    b.enable_battle_sim_rerank = False
    actor = _DummyActor()
    pf = PacketFastController(_ScriptedPacketSource([[start], [ready]]), owner=owner, brain=b,
                              actor=actor, ack_timeout_sec=.3, poll_interval_sec=.01)
    if remaining is not None:
        # Same player and round, even with less than the old 20/14s reserves.
        pf.state.mode_id = "mode_multi_abyss"
        pf.state.my_seat = 2
        pf.state.prep_budget = CoopPrepBudget(
            4, time.monotonic() - coop_turn_prep_limit_sec(4) + remaining, pf.state.match_epoch, 2)
    logs = []
    result = pf.execute_rest_turn_packet_fast({"auto_ready": True}, on_status=logs.append)
    assert result["ready_clicked"] and result["ok"]
    if remaining is not None:
        assert pf.state.is_coop_mode
        assert source_budget and source_budget[0] is pf.state.prep_budget
    assert sum("[准备复核]" in s and "改选" in s for s in logs) == len(b.links) == expected
    assert sum("结束采购 100.00%" in s for s in logs) == int(threshold > 0)
    assert [c[0] for c in actor.calls] == ["click_ready"]


def test_packet_review_follows_purchase_sale_roll_upgrade_freeze_then_ready(tmp_path):
    """Model inputs after each decision are rebuilt from confirmed receipts."""
    from agent.packet_capture import PacketEvent
    from agent.packet_fast import PacketFastController
    from test_packet_fast import _DummyActor, _ScriptedPacketSource, _make_controller

    ranked_states = []

    class Runner:
        def request(self, op, payload=None):
            if op == "status":
                return {"ok": True}
            if op == "catalog":
                return {"operators": ["慕斯", "折桠", "霜叶"], "items": []}
            if op == "layout":
                return {"plan": [dict(uid=p["uid"], cell=p["cell"], dir=p["dir"]) for p in payload["board"]]}
            assert op == "rank"
            step = len(ranked_states)
            ranked_states.append((payload["money"], len(payload["bench"]), payload["level"], payload["frozen"]))
            ranked = [dict(kind="end", logit=1.)]
            if step < 5:
                action = dict(kind=["buy", "sell", "refresh", "level", "freeze"][step], logit=.95)
                if step == 0:
                    action.update(idx=payload["shop"][0]["idx"], price=2)
                if step == 1:
                    action.update(uid=payload["bench"][0]["uid"])
                ranked.extend([action, dict(kind="bench", uid=payload["board"][0]["uid"], logit=.8)])
            return dict(phase="econ", value=1., tokens=10, ranked=ranked)

    def event(i, action=None, **data):
        if action:
            data.update(action=action)
        return [PacketEvent(seq=i, ts=float(i), kind="action_ack" if action else "round_sync", payload=data)]

    board = [dict(col=2, row=0, name="折桠", entity_id=312, facing="right", elite=False)]
    source = _ScriptedPacketSource([
        event(1, round=4, money=10, level=3, hp=18, upgrade_cost=4, refresh_cost=1, frozen=False,
              map_id="m01", is_rest_phase=True, shop_expanded=True, units=board,
              shop_cards=[dict(slot=2, name="慕斯", kind="operator", price=2)]),
        event(2, "buy", money=8, shop_cards=[dict(slot=2, name="", bought=True)],
              bench=[dict(slot=9, name="慕斯", entity_id=313, elite=False)]),
        event(3, "sell", money=9, bench=[], units=board),
        event(4, "refresh", money=8, shop_cards=[dict(slot=2, name="霜叶", kind="operator", price=2)]),
        event(5, "upgrade", money=4, level=4, upgrade_cost=8),
        event(6, "freeze", frozen=True),
        event(7, "ready", is_ready=True, is_rest_phase=False),
    ])
    owner = _make_controller(tmp_path)
    owner.read_manual_control = lambda: dict(ready_review_enabled=True, ready_review_pct=60, auto_equip=True)
    brain = AlphaArkBrain(data_dir=owner.data_dir, runner=Runner())
    brain.enable_battle_sim_rerank = False
    actor = _DummyActor()
    pf = PacketFastController(source, owner=owner, brain=brain, actor=actor, ack_timeout_sec=.25, poll_interval_sec=.005)
    # The read-only advisor may rank the same frame independently.
    pf._get_advisor = Mock(return_value=None)
    logs = []
    result = pf.execute_rest_turn_packet_fast({"auto_ready": True}, on_status=logs.append)
    assert result["ok"] and result["ready_clicked"], logs
    assert [c[0] for c in actor.calls] == [
        "buy_shop_card", "sell_bench_unit", "refresh_shop", "upgrade_shop", "toggle_freeze", "click_ready"]
    assert ranked_states == [(10, 0, 3, False), (8, 1, 3, False), (9, 0, 3, False),
                             (8, 0, 3, False), (4, 0, 4, False), (4, 0, 4, True)]
    assert len([s for s in logs if "改选" in s]) == 5
    assert [item["kind"] for item in brain.last_decision["order"]["history"]] == [
        "buy", "sell", "refresh", "level", "freeze", "end"]
    assert pf.state.last_seq == 7 and pf.state.is_ready


@pytest.mark.parametrize("update", [
    {"is_battle": True, "is_rest_phase": False}, {"is_ready": True}, {"round_num": 5},
    {"my_seat": 3}, {"in_promo_pick": True}, {},
])
def test_active_ready_survives_until_the_game_advances(tmp_path, update):
    from agent.packet_capture import PacketEvent
    from agent.packet_fast import PacketFastController
    from test_packet_fast import _DummyActor, _ScriptedPacketSource, _make_controller

    owner = _make_controller(tmp_path)
    actor = _DummyActor()
    payload = dict(mode_id="mode_multi_abyss", round_num=4, my_seat=2, money=2, level=3, hp=18,
                   map_id="m01", roster_known=True, is_rest_phase=True, is_battle=False, is_ready=False)
    transition = PacketEvent(seq=2, ts=2., kind="round_sync", payload={**payload, **update})
    ready_ack = PacketEvent(seq=3, ts=3., kind="action_ack", payload=dict(
        action="ready", is_ready=True, is_rest_phase=False, round_num=4, my_seat=2))
    src = _ScriptedPacketSource([[], [transition], [ready_ack]])
    pf = PacketFastController(src, owner=owner, brain=None, actor=actor, ack_timeout_sec=.2)
    pf._receipt_context = object()
    pf.state.apply_event(PacketEvent(seq=1, ts=1., kind="round_sync", payload=payload))
    result = pf.execute_rest_turn_packet_fast({"auto_ready": True, "ready_only": True})
    assert result["ready_clicked"] is (not update)
    assert actor.calls == ([] if update else [("click_ready",)])
    assert not result.get("observe_aborted") and not result.get("degraded")
    assert pf.state.last_seq == (2 if update else 3)


def test_r14_link_and_deployment_memory_follow_confirmed_hops():
    brain, *_ = case()
    brain._new_round(14)
    brain.links = {208: 216, 223: 216}
    brain.fielded = {221}
    brain.benched = {104}
    held = {(0, 221), (1, None), (2, 208), (3, 104)}
    counts = brain.counts.copy()
    for source, landed in [
        ((3, 0), (4, 0)), ((1, 1), (3, 0)), ((2, 0), (1, 1)),
        ((0, 3), (2, 0)), ((2, 3), (4, 1)),
    ]:
        brain.record_reposition(source, landed, rejected_equips=held)
    # Another unit now occupies 208. Both relationships must follow the original operators.
    assert brain.links == {203: 216, 211: 216}
    assert brain.fielded == {202} and brain.benched == {104}
    assert held == {(0, 202), (1, None), (2, 203), (3, 104)}
    # R15-like swap through a vacant buffer, including a facing change in place.
    for src, dst in [((2, 2), (1, 0)), ((3, 0), (2, 2)), ((1, 0), (3, 0)), ((3, 0), (3, 0))]:
        brain.record_reposition(src, dst, rejected_equips=held)
    assert brain.links == {216: 203, 211: 203}
    assert held == {(0, 202), (1, None), (2, 216), (3, 104)}
    assert brain.counts == counts
    brain._new_round(15)
    assert not brain.links and not brain.fielded and not brain.benched


@pytest.mark.parametrize("scenario", ["continue", "end", "disabled", "paused", "expired", "no_ack"])
def test_packet_ready_on_final_layout_only(tmp_path, scenario):
    from agent.packet_capture import PacketEvent
    from agent.packet_fast import PacketFastController
    from test_packet_fast import _DummyActor, _ScriptedPacketSource, _make_controller

    rankings = []
    control = dict(ready_review_enabled=scenario != "disabled", ready_review_pct=60, auto_equip=True)

    class Runner:
        def request(self, op, payload=None):
            if op == "status":
                return {"ok": True}
            if op == "catalog":
                return {"operators": ["慕斯", "霜叶"], "items": []}
            assert op == "rank"
            rankings.append((sorted(row["uid"] for row in payload["board"]), payload["links"], payload["frozen"]))
            rows = [dict(kind="end", logit=1.)]
            if scenario == "continue" and len(rankings) == 2:
                rows.append(dict(kind="freeze", logit=.97))
            return dict(phase="econ", value=1., tokens=10, ranked=rows)

    class Actor(_DummyActor):
        def reposition_board_unit(self, sc, sr, dc, dr, facing, **kwargs):
            self.calls.append(("move", sc, sr, dc, dr))
            if scenario == "paused":
                control["paused"] = True

    def units(col):
        return [dict(col=col, row=0, name="慕斯", facing="right", elite=False),
                dict(col=4, row=0, name="霜叶", facing="right", elite=False)]

    def ack(i, action, **kw):
        return [PacketEvent(seq=i, ts=float(i), kind="action_ack", payload=dict(action=action, **kw))]

    batches = [[PacketEvent(seq=1, ts=1., kind="round_sync", payload=dict(
        round=14, money=1, level=3, hp=17, upgrade_cost=4, refresh_cost=1, frozen=False,
        map_id="m01", is_rest_phase=True, shop_expanded=False, units=units(2),
        shop_cards=[dict(slot=2, name="慕斯", kind="operator", price=2)]))]]
    if scenario != "no_ack":
        batches.append(ack(2, "layout", units=units(3), is_rest_phase=scenario != "expired",
                           is_battle=scenario == "expired"))
    if scenario == "continue":
        batches.append(ack(3, "freeze", frozen=True))
    if scenario in ("continue", "disabled", "end"):
        batches.append(ack(4, "ready", is_ready=True, is_rest_phase=False))
    owner = _make_controller(tmp_path)
    owner.read_manual_control = lambda: dict(control)
    brain = AlphaArkBrain(data_dir=owner.data_dir, runner=Runner())
    brain._new_round(14)
    brain.links = {202: 204}
    brain.layout = Mock(return_value=dict(plan=[
        dict(uid=202, cell=[3, 0], dir="right"), dict(uid=204, cell=[4, 0], dir="right")]))
    actor = Actor()
    pf = PacketFastController(_ScriptedPacketSource(batches), owner=owner, brain=brain, actor=actor,
                              ack_timeout_sec=.12, poll_interval_sec=.005)
    pf._get_advisor = Mock(return_value=None)
    logs = []
    snapshots = []

    def save(*, phase, **kwargs):
        if phase == "抓包决策":
            decision = owner.build_ai_memory_snapshot(phase=phase)["decision"]
            snapshots.append((len(actor.calls), decision["action"], decision["order"]["status"]))
        return True

    owner._save_ai_memory_snapshot = save
    result = pf.execute_rest_turn_packet_fast({"auto_ready": True}, on_status=logs.append)
    assert snapshots[0] == (0, "end", "off" if scenario == "disabled" else "only_end")
    if scenario == "continue":
        assert snapshots[1:] == [(1, "freeze", "substituted"), (2, "end", "only_end")]
    assert actor.calls[0] == ("move", 2, 0, 3, 0), logs
    assert brain.layout.call_count == 1
    assert rankings[0] == ([202, 204], [[202, 204]], False)
    if scenario in ("paused", "expired", "no_ack"):
        assert not result["ready_clicked"] and len(actor.calls) == 1 and len(rankings) == 1
        if scenario == "no_ack":
            assert brain.links == {202: 204}
        return
    assert brain.links == {203: 204}
    assert result["ok"] and result["ready_clicked"], logs
    expected = [([203, 204], [[203, 204]], False)] if scenario != "disabled" else []
    if scenario == "continue":
        expected.append(([203, 204], [[203, 204]], True))
    assert rankings[1:] == expected
    assert [c[0] for c in actor.calls] == (
        ["move", "toggle_freeze", "click_ready"] if scenario == "continue" else ["move", "click_ready"])
    assert sum("[摆位复核]" in line for line in logs) == int(scenario != "disabled")


def test_opt_in_migration_and_custom_threshold():
    from agent.alphaark_ready import apply_ready_review_patch, ready_review_settings, REVIEW_ACTIONS
    for raw in ({}, {"ready_review_pct": 60}, {"ready_review_pct": 0},
                {"ready_review_enabled": "true", "ready_review_pct": 60}):
        mc = ready_review_settings(raw)
        assert not mc["ready_review_enabled"] and live_ready_threshold(mc) == 0
    mc = apply_ready_review_patch(mc, {"ready_review_pct": 53, "ready_review_enabled": True,
                                       "ready_review_actions": ["sell", "equip", "equip"]})
    assert live_ready_threshold(mc) == 53 and mc["ready_review_actions"] == ["equip", "sell"]
    mc = apply_ready_review_patch(mc, {"ready_review_enabled": False})
    assert not live_ready_threshold(mc) and mc["ready_review_pct"] == 53
    assert apply_ready_review_patch(mc, {"ready_review_actions": []})["ready_review_actions"] == []
    assert len(ready_review_settings()["ready_review_actions"]) == len(REVIEW_ACTIONS) == 9
    assert not live_ready_threshold(ready_review_settings(dict(ready_review_enabled=True, ready_review_pct=150)))
    for bad in [{"ready_review_actions":["skipOffer"]}, {"ready_review_actions":"sell"},
                {"ready_review_enabled":1}, {"ready_review_pct":-1}, {"ready_review_pct":101},
                {"ready_review_pct":True}, {"ready_review_pct":60.5}]:
        with pytest.raises(ValueError):
            apply_ready_review_patch(mc, bad)


@pytest.mark.parametrize("allowed,kind,rank", [
    (["sell"], "sell", 3), (["buy"], "end", 1), ([], "end", 1),
    (["sell","equip"], "equip", 2), (["equip"], "equip", 2)])
def test_replacement_checklist_only_affects_deferred_end(allowed, kind, rank):
    b, seat, st, rows = case()
    before = ranked_probabilities(rows)
    c = b.decide(seat, st, ready_review_pct=60, ready_review_actions=allowed)
    trace = b.last_decision["order"]
    assert trace["selected_rank"] == rank and c.kind == kind
    assert trace["model_rank"] == 1
    assert [v["probability"] for v in trace["rows"]] == pytest.approx(before)
    assert trace["rows"][rank-1]["outcome"] == "selected"
    if allowed == ["sell"]:
        assert [x["outcome"] for x in trace["rows"]] == ["deferred","excluded","selected"]
    if rank==1:
        assert trace["status"]=="no_allowed"
    # Even a disabled sale category leaves an ordinary model-first sale alone.
    rows.insert(0, dict(kind="sell", uid=109, logit=4))
    assert b.decide(seat, st, ready_review_pct=60, ready_review_actions=[]).kind == "sell"
    assert b.last_decision["order"]["status"] == "normal"


def test_filtered_deployment_never_calls_layout_and_never_bypasses_guards():
    b, seat, st, rows = case("field")
    b.layout = Mock(side_effect=AssertionError("unselected field"))
    picked = b.decide(seat, st, ready_review_pct=60, ready_review_actions=["sell"])
    assert picked.kind == "sell"
    b.layout.assert_not_called()
    seat.pieces[300]["name"] = "投机骰子"
    rows[1]["kind"] = "equip"
    pick = b.decide(seat, st, ready_review_pct=99, ready_review_actions=["equip"])
    trace = b.last_decision["order"]
    assert pick.kind == "end" and trace["rows"][1]["outcome"] == "blocked"
    assert "投机骰子" in trace["rows"][1]["reason"]
    assert trace["rows"][1]["probability"] is None and trace["rows"][2]["outcome"] == "excluded"


def test_live_order_is_bounded_round_scoped_and_preview_never_takes_over():
    b, seat, st, rows = case()
    for n in range(15):
        seat.state["steps"] = n
        b.decide(seat, st)
    order=b.last_decision["order"]
    assert order["selected_rank"] == 1 and order["status"] == "off"
    assert len(order["history"]) == 12 and order["history"][0]["step"] == 4
    assert b.decide(seat, st, ready_review_pct=80, preview=True).kind == "end"
    assert b.last_decision["order"]["history"] == [] and b.last_decision["order"]["status"] == "preview"
    b._new_round(13)
    seat.state.update(round=13, steps=0)
    b.decide(seat, st)
    assert len(b.last_decision["order"]["history"]) == 1


@pytest.mark.parametrize("uid", [109, 201])
@pytest.mark.parametrize("reason", ["blocked", "shop", "cost"])
def test_skipped_refresh_never_falls_back_to_selling(uid, reason):
    from agent.alphaark_policy import ACT_REFRESH
    b, seat, st, rows = case()
    rows[:] = [dict(kind="refresh", logit=9), dict(kind="sell", uid=uid, logit=8),
               dict(kind="sell", uid=202, logit=7), dict(kind="end", logit=0)]
    opts = dict(blocked={ACT_REFRESH} if reason == "blocked" else set(),
                locked={"shop"} if reason == "shop" else set())
    if reason == "cost":
        st.refresh_cost = seat.state["money"] + 1
    for preview in (True, False, False):
        assert b.decide(seat, st, preview=preview, ready_review_pct=100,
                        ready_review_actions={"sell"}, **opts).kind == "end"
        assert b.eligible_probabilities(rows, seat, st, **opts) == {3: 1.0}
    assert "刷新" in b.last_decision["reason"]
    st.refresh_cost = 1
    assert b.decide(seat, st).kind == "refresh"
    rows.pop(0)
    assert b.decide(seat, st).kind == "sell"


def test_held_refresh_protects_even_when_model_omits_refresh_but_allows_safe_buy():
    from agent.alphaark_policy import ACT_REFRESH
    b, seat, st, rows = case()
    rows[:] = [dict(kind="sell", uid=201, logit=8), dict(kind="buy", idx=0, price=2, logit=5),
               dict(kind="end", logit=0)]
    assert b.decide(seat, st, blocked={ACT_REFRESH}).kind == "buy"
    assert b.decide(seat, st, blocked={ACT_REFRESH}).kind == "buy"
    assert b.decide(seat, st).kind == "sell"
