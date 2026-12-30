"""Single-player last-slot refresh checks. All forecasts start before the purchase."""
from copy import deepcopy
import json
from types import SimpleNamespace as Obj

import pytest

from agent.alphaark_policy import Choice, Seat
from agent.packet_fast import ACT_BUY_START, PacketFastController, PacketMatchState


@pytest.fixture
def ctx(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    s = Obj(pref=[], calls=[], decisions=[], notes=[], mutate=lambda row, q: None)
    fx = dict(eventType="IN_BATTLE", desc="战斗中击倒敌人叠层")
    source = dict(name="战斗员", garrisonIds=["combat"], sellPrice=1, chessType="NORMAL")
    gear = dict(name="冻石", isGolden=True, itemType="EQUIP", duration=-1,
                canGiveBond=False, effectId="cold")
    buff = dict(countType="NONE", key="env_gbuff_new_with_verify", bb=dict(prob=.2, cold=1.5))
    cold = dict(effectType="EQUIP", name=gear["name"], counterType="NONE", buffs=[buff])
    s.files = {"chess": {"a": source}, "garrisons": {"combat": fx},
               "items": {"i": gear}, "effects": {"cold": cold}}
    board = [dict(name="甲", uid=200, items=[]), dict(name="乙", uid=201, items=[])]
    bench = [dict(name=f"预备{i}", uid=100+i, slot=i, items=[], elite=False) for i in range(1, 10)]
    sale = dict(kind="operator", name=source["name"], idx=1)
    other = dict(kind="operator", name="备选", idx=0)
    s.q = q = dict(bench=bench, board=board, shop=[other, sale], cap=2, seed=9089, steps=8,
                   refreshes=4, buys=3, money=4, linked=[], links=[], benched=[], free=0,
                   frozen=False, round=9, band="band_bonus", promo=False,
                   bag=[dict(uid=304, name=gear["name"], slot=4, elite=True)])
    s.seat = Seat(q, slots={1: 3})
    s.card = Obj(name=source["name"], kind="operator", price=3)
    s.buy = Choice("buy", "购买 #3「战斗员」(3金)", dict(kind="buy", idx=1, price=3), 3)
    s.refresh = Choice("refresh", "刷新商店(1金)", dict(kind="refresh"))
    s.alt = s.refresh
    s.st = Obj(round_num=9, money=4, refresh_cost=None, shop_cards={3: s.card})
    s.p = p = PacketMatchState(mode_id="mode_single_20", my_seat=1, roster_known=True, money=4,
                              is_rest_phase=True, round_num=9)
    p.bench_units = {v["slot"]: dict(name=v["name"]) for v in bench}
    p.bench_entity_ids = {i: 444+i for i in p.bench_units}
    p.board_units = {(0, i): dict(name=x["name"]) for i, x in enumerate(board)}
    p.shop_cards = {3: dict(name=s.card.name, price=3, bought=False)}
    s.first = dict(kind="buy", label=s.buy.label, probability=.506, outcome="selected")
    s.second = dict(kind="refresh", label=s.refresh.label, probability=.485, outcome="available")
    s.original = dict(action="buy", order=dict(status="off", rows=[s.first, s.second]))

    def rank(op, z):
        assert op == "rank"
        s.calls.append(deepcopy(z))
        if z["money"]:
            top = dict(kind="refresh")
        elif z["bag"]:
            top = dict(kind="equip", target=200, item=304)
        elif not z["links"]:
            top = dict(kind="link", source=200, target=201)
        else:
            top = dict(kind="sell", uid=100)
        answer = dict(phase="econ", ranked=[top], uabq_gf=dict(
            pref_active=False, emergency_override=False, strong_diy_bias_applied=False))
        s.mutate(answer, z)
        return answer

    def decide(seat, st, *, blocked, **kwargs):
        s.decisions.append((set(blocked), s.brain._decision_history))
        if not blocked:
            s.brain._decision_history = ["first"]
            s.brain.last_decision, s.brain.advice_limits = s.original, "before"
            return s.buy
        s.brain._decision_history = ["alternative"]
        s.brain.last_decision, s.brain.advice_limits = {}, "after"
        if s.alt is None:
            raise RuntimeError("unavailable")
        return s.alt

    runner = Obj(request=rank, _get_live_prefs=lambda: dict(pref_bonds=s.pref))
    s.brain = Obj(variant="uabq_gf_split", runner=runner, _asset_root=tmp_path,
                  decide=decide, _decision_history=[], advice_limits=None)
    pf = object.__new__(PacketFastController)
    pf.brain, pf.state = s.brain, p
    pf._held_shop_actions, pf._held_equip_slots, pf._missed_roll = {}, {}, None

    def run(**opts):
        for name, value in s.files.items():
            (data / (name + ".json")).write_text(json.dumps(value), encoding="utf8")
        before = deepcopy(q)
        blocked = set()
        result = pf._decide_packet_choice(s.seat, s.st, blocked=blocked, on_status=s.notes.append, **opts)
        assert q == before and not blocked and not pf._held_shop_actions
        return result

    s.run = run
    return s


def test_refresh_is_legal_second_choice_and_both_probes_sell_same_uid(ctx):
    s = ctx
    assert s.run() is s.refresh
    assert s.decisions == [(set(), []), ({ACT_BUY_START+3}, [])]
    assert s.brain._decision_history == ["alternative"]
    assert len(s.notes) == 1 and "两种刷新推演" in s.notes[0]
    assert [z["steps"] for z in s.calls] == [9, 10, 11, 12, 10, 11, 12]
    assert [z["money"] for z in s.calls] == [1, 0, 0, 0, 0, 0, 0]
    assert [len(z["shop"]) for z in s.calls] == [1, 0, 0, 0, 1, 1, 1]
    assert s.calls[4]["shop"] == s.q["shop"][:1]
    for j in (3, 6):
        z = s.calls[j]
        assert z["links"] == [[200, 201]] and z["linked"] == [200]
        assert not z["bag"] and z["board"][0]["items"] == [dict(name="冻石", elite=True)]
        assert z["refreshes"] == 5 and z["seed"] == 9093 and z["buys"] == 4


@pytest.mark.parametrize("case", [
    "target", "emergency", "gain", "on_roll", "counter", "duplicate", "stale_slot", "stale_id",
    "both_slots", "room", "uncertain", "money", "free", "frozen", "expensive", "skill", "held",
    "confidence", "weak_pair", "other_choice", "manual", "locked", "preview", "no_gear", "rejected",
    "other_variant", "coop", "full", "sold", "standin", "board", "no_price", "on_sale", "foreign",
    "other_sale", "keep", "limit", "item", "target_uid", "duration", "reward", "hidden", "stale",
    "branch_failure", "timeout", "alt", "alt_fail", "pref_change", "bias", "new_gear", "wrong_item"
])
def test_abstain_on_ambiguity_or_disagreement(ctx, case):
    s = ctx
    opts = {}
    if case == "target": s.pref = ["莱塔尼亚"]
    if case == "gain": s.files["garrisons"]["combat"]["eventType"] = "SERVER_GAIN"
    if case == "on_roll": s.files["garrisons"]["combat"]["eventType"] = "SERVER_REFRESH_SHOP"
    if case == "on_sale": s.files["garrisons"]["combat"]["eventType"] = "SERVER_CHESS_SOLD"
    if case == "counter":
        s.files["chess"]["b"] = dict(name="甲", garrisonIds=["counter"])
        s.files["garrisons"]["counter"] = dict(eventType="SERVER_PREP_FIN", desc="每消耗3资金")
    if case == "duplicate": s.q["board"][0]["name"] = s.card.name
    if case == "stale_slot": s.p.bench_units[3]["name"] = "换人"
    if case == "stale_id": del s.p.bench_entity_ids[1]
    if case == "both_slots": s.q["bench"].pop()
    if case == "room": s.q["cap"] = 3
    if case == "uncertain": s.q["unknown_bag"] = [4]
    if case == "money": s.q["money"] = 5
    if case == "free": s.p.free_refreshes = 1
    if case == "frozen": s.p.frozen = True
    if case == "expensive": s.st.refresh_cost = 2
    if case == "skill": s.q["strategy_skill_ready"] = True
    if case == "held": s.q["benched"] = [100]
    if case == "confidence": s.first["probability"] = .61
    if case == "weak_pair": s.first["probability"], s.second["probability"] = .34, .33
    if case == "other_choice": s.second["kind"] = "level"
    if case == "manual": s.p.decision_active = True
    if case == "locked": opts["locked"] = {"shop"}
    if case == "preview": opts["preview"] = True
    if case == "no_gear": opts["auto_equip"] = False
    if case == "rejected": opts["rejected_equips"] = {304}
    if case == "other_variant": s.brain.variant = "other"
    if case == "coop": s.p.mode_id = "mode_multi_abyss"
    if case == "full": s.p.hand_full = True
    if case == "sold": s.p.shop_cards[3]["bought"] = True
    if case == "standin": s.p.shop_cards[3]["is_stand_in"] = True
    if case == "board": s.p.board_units[(0, 1)]["is_summon"] = True
    if case == "no_price": del s.p.shop_cards[3]["price"]
    if case == "duration": s.files["items"]["i"]["duration"] = 1
    if case == "reward": s.files["items"]["i"]["canGiveBond"] = True
    if case == "foreign": s.files["effects"]["cold"]["buffs"][0]["bb"] = dict(free_refresh=1)
    if case == "limit": s.q["refreshes"] = 12
    if case == "item": s.q["board"][0]["items"] = [dict(name="装备")]
    if case == "alt": s.alt = Choice("end", "就绪", {})
    if case == "alt_fail": s.alt = None
    if case == "new_gear": s.q["bag"][0]["name"] = "新版未知物品"

    def mutate(answer, z):
        if z["money"]:
            return
        top = answer["ranked"][0]
        if case == "emergency": answer["uabq_gf"]["emergency_override"] = True
        if case == "bias": answer["uabq_gf"]["strong_diy_bias_applied"] = True
        if case == "other_sale" and z["shop"] and top["kind"] == "sell": top["uid"] = 102
        if case == "keep" and not z["shop"] and top["kind"] == "sell": top["kind"] = "end"
        if case == "target_uid" and top["kind"] == "equip": top["target"] = 100
        if case == "wrong_item": top["item"] = 303
        if case == "hidden": answer["phase"] = "offer"
        if case == "stale" and top["kind"] == "link": top["source"] = 100
        if case == "branch_failure": answer["ranked"] = []
        if case == "timeout": raise TimeoutError
        if case == "pref_change": s.pref = ["维多利亚"]

    s.mutate = mutate
    assert s.run(**opts) is s.buy
    assert not s.notes
    assert s.brain.last_decision is s.original
    assert s.brain._decision_history == ["first"] and s.brain.advice_limits == "before"
