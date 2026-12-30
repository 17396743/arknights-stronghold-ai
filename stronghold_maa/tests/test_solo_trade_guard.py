"""A blocked roll must not cause an immediate paid round trip with no trigger."""
from copy import deepcopy
import json
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.alphaark_policy import Choice, Seat
from agent.packet_fast import ACT_REFRESH, PacketFastController, PacketMatchState
from agent.solo_trade_guard import would_resell


@pytest.fixture
def scene(tmp_path):
    triggers = {
        "delayed": dict(eventType="SERVER_PREP_START", desc="进入休整期"),
        "counter": dict(eventType="SERVER_PREP_FIN", desc="本回合每获得过一名干员"),
        "gain": dict(eventType="SERVER_GAIN"), "sold": dict(eventType="SERVER_CHESS_SOLD"),
        "other": dict(eventType="UNKNOWN_NEW_TRIGGER"),
    }
    rules = {"空弦": ["delayed"], "风絮": ["counter"], "车尔尼": ["gain"], "吉星": ["sold"],
             "混合": ["delayed", "gain"], "新特质": ["other"], "无表": [], "缺项": ["missing"]}
    rows = {name: dict(name=name, isGolden=False, isDiy=False, sellPrice=1,
                       chessType="PRESET" if name == "风絮" else "NORMAL", garrisonIds=effects)
            for name, effects in rules.items()}
    data = tmp_path / "data"
    data.mkdir()
    (data / "chess.json").write_text(json.dumps(rows))
    (data / "garrisons.json").write_text(json.dumps(triggers))
    q = dict(round=9, money=10, band="band_bonus", promo=False, seed=9090, steps=9, buys=4,
             board=[], bench=[dict(uid=100+i, slot=i, name=str(i)) for i in range(3, 10)],
             shop=[dict(idx=0, kind="operator", name="空弦"), dict(idx=1, kind="operator", name="吉星")])
    seat = Seat(q, slots={0: 1, 1: 2})
    st = Obj(round_num=9, money=10, shop_cards={1: Obj(name="空弦", kind="operator", price=3)})
    choice = Choice("buy", "购买 #1「空弦」(3金)", dict(kind="buy", idx=0, price=3), 1)
    seen = []

    def predict(action, sim):
        assert action == "rank"
        seen.append(sim)
        added, = (u for u in sim["bench"] if u["slot"] < 3)
        return dict(phase="econ", ranked=[dict(kind="refresh"), dict(kind="sell", uid=added["uid"])])

    brain = Obj(variant="uabq_gf_split", runner=Obj(request=Mock(side_effect=predict)),
                _asset_root=tmp_path)
    state = PacketMatchState(mode_id="mode_single_1", my_seat=1, is_rest_phase=True, round_num=9,
                             roster_known=True)
    pf = object.__new__(PacketFastController)
    pf.state, pf.brain = state, brain
    pf._held_shop_actions = {ACT_REFRESH: (state.match_epoch, 9)}
    pf._held_equip_slots = {}
    pf._missed_roll = (state.match_epoch, 9, 1)
    return Obj(**locals())


@pytest.mark.parametrize("name", ["空弦", "风絮"])
def test_independent_simulation_in_every_vacancy(scene, name):
    s = scene
    s.q["shop"][0]["name"] = s.st.shop_cards[1].name = name
    original = deepcopy(s.q)
    assert would_resell(s.brain, s.seat, s.st, s.choice)
    assert s.q == original
    assert len(s.seen) == 3
    for i, sim in enumerate(s.seen):
        assert sim["shop"] == [original["shop"][1]]
        assert (sim["seed"], sim["steps"], sim["buys"], sim["money"]) == (9091, 10, 5, 7)
        assert sim["bench"][0] == dict(uid=100+i, slot=i, name=name, elite=False, items=[])


@pytest.mark.parametrize("name", ["车尔尼", "吉星", "混合", "新特质", "无表", "缺项", "版本新增"])
def test_immediate_and_unknown_effects_are_allowed(scene, name):
    s = scene
    s.q["shop"][0]["name"] = s.st.shop_cards[1].name = name
    assert not would_resell(s.brain, s.seat, s.st, s.choice)
    s.brain.runner.request.assert_not_called()


@pytest.mark.parametrize("case", ["duplicate", "merge", "counter", "bench", "uncertain", "bag",
                                  "promo", "offer", "slot", "mapped", "price", "free", "no_loss",
                                  "other_model", "other_band", "stale", "reranker", "full", "gear",
                                  "skill", "board", "missing", "runner", "different", "field", "empty", "phase"])
def test_no_interference_with_other_strategies_or_unverified_inputs(scene, case):
    s = scene
    if case == "duplicate": s.q["board"] = [dict(name="空弦")]
    if case == "merge": s.q["board"] = [dict(name="空弦")] * 2
    if case == "counter": s.q["bench"][0]["name"] = "风絮"
    if case == "bench": s.q["bench"][0]["uid"] = 108
    if case == "uncertain": s.q["unknown_bench"] = [0]
    if case == "bag": s.q["unknown_bag"] = [0]
    if case == "promo": s.q["promo"] = True
    if case == "offer": s.choice.kind = "offer"
    if case == "slot": s.seat.slots[0] = 5
    if case == "mapped": s.st.shop_cards[1].name = "补位干员"
    if case == "price": s.st.shop_cards[1].price = 2
    if case == "free": s.st.shop_cards[1].price = s.choice.raw["price"] = 0
    if case == "no_loss": s.st.shop_cards[1].price = s.choice.raw["price"] = 1
    if case == "other_model": s.brain.variant = "alphaark"
    if case == "other_band": s.q["band"] = "band_other"
    if case == "stale": s.st.money = 9
    if case == "reranker": s.brain._economy_model = Obj()
    if case == "full": s.q["bench"].extend(dict(uid=100+i, slot=i, name=str(i)) for i in range(3))
    if case == "gear": s.st.shop_cards[1].kind = "equipment"
    if case == "skill": s.q["strategy_skill_ready"] = True
    if case == "board": s.seat.unknown_board = {(1, 1)}
    if case == "missing": s.brain._asset_root = s.tmp_path / "missing"
    if case == "runner": s.brain.runner.request.side_effect = RuntimeError("ranking failed")
    if case in {"different", "field", "empty", "phase"}:
        result = dict(phase="econ", ranked=[dict(kind="sell", uid=101)])
        if case == "different": result["ranked"][0]["uid"] = 103
        if case == "field": result["ranked"][0]["kind"] = "field"
        if case == "empty": result["ranked"] = []
        if case == "phase": result["phase"] = "offer"
        s.brain.runner.request.side_effect = [dict(phase="econ", ranked=[dict(kind="sell", uid=100)]), result]
    assert not would_resell(s.brain, s.seat, s.st, s.choice)


@pytest.mark.parametrize("case", ["miss", "manual", "no_hold", "unconfirmed", "multi", "round", "seat",
                                  "epoch", "battle", "spectator", "offer", "gear_hold", "extra", "model"])
def test_change_one_decision_only_after_verified_missed_solo_roll(scene, case):
    s = scene
    block = {ACT_REFRESH}
    if case == "no_hold": s.pf._held_shop_actions.clear()
    if case == "unconfirmed": s.pf._missed_roll = None
    if case == "multi": s.state.mode_id = "mode_multi_1"
    if case == "round": s.state.round_num = 10
    if case == "seat": s.state.my_seat = 2
    if case == "epoch": s.state.match_epoch += 1
    if case == "battle": s.state.is_battle = True
    if case == "spectator": s.state.is_spectating = True
    if case == "offer": s.state.in_promo_pick = True
    if case == "gear_hold": s.pf._held_equip_slots[1] = (s.state.match_epoch, 9)
    if case == "extra": block.add(2)
    if case == "model": s.brain.variant = "alphaark"
    before = (block.copy(), s.pf._held_shop_actions.copy(), deepcopy(s.q))
    other = Choice("end", "结束采购", {})
    s.brain.decide = Mock(side_effect=[s.choice, other])
    messages = []
    result = s.pf._decide_packet_choice(s.seat, s.st, blocked=block, on_status=messages.append,
                                        preview=case == "manual", auto_equip=True)
    assert before == (block, s.pf._held_shop_actions, s.q)
    if case == "miss":
        assert result is other and len(messages) == 1
        assert [c.kwargs["blocked"] for c in s.brain.decide.call_args_list] == [{ACT_REFRESH}, {ACT_REFRESH, 1}]
    else:
        assert result is s.choice and not messages
        s.brain.runner.request.assert_not_called()


@pytest.fixture
def terminal(scene):
    s = scene
    data = s.tmp_path / "data"
    mode = dict(modeId="mode_single_20", type="SINGLE", lastRound=14, hiddenRound=15,
                rounds={str(i): {} for i in range(1, 16)})
    s.mode = mode
    s.save_mode = lambda: (data / "config.json").write_text(json.dumps({"modes": {s.state.mode_id: mode}}))
    s.state.mode_id = mode["modeId"]
    s.save_mode()
    s.state.round_num = s.q["round"] = s.st.round_num = 15
    s.pf._held_shop_actions.clear()
    s.pf._missed_roll = None
    s.triggers["later"] = dict(eventType="SERVER_CHESS_SOLD", effectType="SERVER_ONCE_GOLD",
                               desc="<售出时>下回合额外获得1资金")
    s.triggers["unknown"] = dict(eventType="SERVER_CHESS_SOLD", effectType="SERVER_ONCE_GOLD",
                                 desc="<售出时>额外获得1资金")
    for name, fxs in {"甲": ["later"], "乙": ["unknown"], "丙": ["sold", "later"],
                      "丁": ["later", "missing"]}.items():
        s.rows[name] = dict(s.rows["空弦"], name=name, garrisonIds=fxs)
    (data / "chess.json").write_text(json.dumps(s.rows))
    (data / "garrisons.json").write_text(json.dumps(s.triggers))
    s.q["shop"][0]["name"] = s.st.shop_cards[1].name = "甲"
    s.brain.runner.request.side_effect = lambda key, q: dict(
        phase="econ", ranked=[dict(kind="sell", uid=q["bench"][0]["uid"])])
    s.other = Choice("end", "结束采购", {})
    s.brain.decide = Mock(side_effect=[s.choice, s.other])
    return s


@pytest.mark.parametrize("case", ["end", "no_hidden", "delayed", "different_length", "held", "early",
                                  "main_boss", "after", "ambiguous", "mixed", "missing", "free_refresh",
                                  "other", "blocked", "active_hold", "stale", "wrong_mode", "bad_type",
                                  "no_file", "incomplete", "future_round", "hidden_missing", "counter",
                                  "merge", "promo", "multi", "unconfirmed_hold", "different_slot"])
def test_terminal_sale_checks_known_mode_and_preserves_current_benefits(terminal, case):
    s = terminal
    blocked = set()
    if case in ("held", "unconfirmed_hold"):
        blocked.add(ACT_REFRESH)
        s.pf._held_shop_actions[ACT_REFRESH] = (s.state.match_epoch, 15)
        if case == "held":
            s.pf._missed_roll = (s.state.match_epoch, 15, 1)
    if case in ("no_hidden", "main_boss", "early", "after", "different_length"):
        s.state.round_num = s.q["round"] = s.st.round_num = {
            "no_hidden": 14, "main_boss": 14, "early": 8, "after": 16, "different_length": 16}[case]
    if case == "no_hidden":
        s.mode["hiddenRound"] = None
        del s.mode["rounds"]["15"]
    if case == "different_length":
        s.mode["hiddenRound"] = 16
        s.mode["rounds"]["16"] = {}
    if case == "wrong_mode": s.mode["modeId"] = "mode_single_1"
    if case == "bad_type": s.mode["type"] = "MULTI"
    if case == "incomplete": del s.mode["rounds"]["4"]
    if case == "future_round": s.mode["rounds"]["16"] = {}
    if case == "hidden_missing": del s.mode["hiddenRound"]
    if case == "multi": s.state.mode_id = s.mode["modeId"] = "mode_multi_1"
    s.save_mode()
    if case == "no_file": (s.tmp_path / "data/config.json").unlink()
    if case == "stale": s.state.round_num = 14
    if case == "promo": s.q["promo"] = True
    if case == "blocked": blocked.add(4)
    if case == "active_hold": s.pf._held_equip_slots[3] = (s.state.match_epoch, 15)
    if case == "counter": s.q["board"] = [dict(name="风絮")]
    if case == "merge": s.q["board"] = [dict(name="甲")] * 2
    if case == "different_slot":
        s.brain.runner.request.side_effect = lambda key, q: dict(
            phase="econ", ranked=[dict(kind="sell", uid=100)])
    if case in ("free_refresh", "held"):
        s.q["free"] = 1
        s.brain.runner.request.side_effect = s.predict
    names = {"delayed": "空弦", "ambiguous": "乙", "mixed": "丙", "missing": "丁", "other": "吉星"}
    if case in names: s.q["shop"][0]["name"] = s.st.shop_cards[1].name = names[case]
    original = deepcopy(s.q), blocked.copy()
    notes = []
    result = s.pf._decide_packet_choice(s.seat, s.st, blocked=blocked,
                                        on_status=notes.append, preview=False, auto_equip=True)
    assert original == (s.q, blocked)
    if case in ("end", "no_hidden", "delayed", "different_length", "held"):
        assert result is s.other and len(notes) == 1 and "最后一回合" in notes[0]
        assert s.brain.runner.request.call_count == 3
    else:
        assert result is s.choice and not notes
        if case not in ("free_refresh", "different_slot"):
            s.brain.runner.request.assert_not_called()


@pytest.mark.parametrize("case", ["loss", "prefer_refresh", "merge", "counter", "gain", "other_slot",
                                  "preview", "stale", "free", "offer", "held_equipment"])
def test_normal_shop_only_skips_unanimous_immediate_loss(scene, case):
    s = scene
    s.pf._held_shop_actions.clear()
    s.pf._missed_roll = None
    if case == "counter": s.q["board"] = [dict(name="风絮")]
    if case == "merge": s.q["bench"][1]["name"] = "空弦"
    if case == "gain": s.q["shop"][0]["name"] = s.st.shop_cards[1].name = "车尔尼"
    if case == "stale": s.st.round_num = 10
    if case == "offer": s.state.in_promo_pick = True
    if case == "held_equipment": s.pf._held_equip_slots[2] = (s.state.match_epoch, 9)
    if case == "free": s.q["free"] = 1

    def rank(key, q):
        row = s.predict(key, q)
        if case not in {"prefer_refresh", "free"}:
            row["ranked"].pop(0)
        if case == "other_slot" and q["bench"][0]["slot"] == 2:
            row["ranked"][0]["uid"] = 103
        return row

    s.brain.runner.request.side_effect = rank
    refresh = Choice("refresh", "刷新商店", dict(kind="refresh"))
    s.brain._decision_history = ["old"]

    def decide(seat, st, blocked, **kw):
        choice = refresh if blocked else s.choice
        s.brain._decision_history = [*s.brain._decision_history, choice.label]
        return choice

    s.brain.decide = Mock(side_effect=decide)
    original, notes, blocked = deepcopy(s.q), [], set()
    result = s.pf._decide_packet_choice(s.seat, s.st, blocked=blocked, on_status=notes.append,
                                        preview=case == "preview", auto_equip=True)
    assert s.q == original and not blocked
    assert result is (refresh if case == "loss" else s.choice)
    assert s.brain._decision_history == ["old", result.label]
    assert len(notes) == int(case == "loss")


@pytest.mark.parametrize("rule", [
    dict(effectType="SERVER_ADD_BOND_ROUND_COIN_COST"),
    dict(effectKey="SERVER_ADD_BOND_ROUND_COIN_COST"),
    dict(bbStr=dict(add_method="round_gain_char")),
    dict(bbStr=dict(add_method="round_coin_cost")),
    dict(desc="休整期结束时，本回合每消耗3资金，使已激活的盟约层数增加"),
])
@pytest.mark.parametrize("when", ["regular", "held", "last"])
@pytest.mark.parametrize("where", ["board", "bench"])
def test_indirect_progress_can_survive_buy_then_sell(scene, rule, when, where):
    s = scene
    # A future card may use the same mechanism under a new name or language.
    s.triggers["progress"] = dict(eventType="SERVER_PREP_FIN", **rule)
    s.rows["新计数干员"] = dict(name="新计数干员", garrisonIds=["progress"], isGolden=True)
    (s.data / "chess.json").write_text(json.dumps(s.rows))
    (s.data / "garrisons.json").write_text(json.dumps(s.triggers))
    if where == "bench":
        s.q["bench"][0]["name"] = "新计数干员"
    else:
        s.q["board"].append(dict(name="新计数干员"))
    s.brain.runner.request.side_effect = lambda key, q: dict(
        phase="econ", ranked=[dict(kind="sell", uid=q["bench"][0]["uid"])])
    assert not would_resell(s.brain, s.seat, s.st, s.choice, held_refresh=when == "held", last_round=when == "last")
    s.brain.runner.request.assert_not_called()
