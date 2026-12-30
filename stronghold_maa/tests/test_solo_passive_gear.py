"""Retain passive equipment only if two legal decisions agree on a single sale."""
from copy import deepcopy
import json
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.alphaark_policy import Seat, Choice
from agent.packet_fast import ACT_REFRESH, PacketFastController, PacketMatchState


@pytest.fixture
def gear(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    item = dict(name="技力配件", duration=-1, itemType="EQUIP", canGiveBond=False, isGolden=False, effectId="sp")
    fx = dict(name=item["name"], effectType="EQUIP", counterType="NONE",
              buffs=[dict(key="env_gbuff_new_with_verify", countType="NONE", bb={"sp_recovery_per_sec": .2})])
    equip = Choice("equip", "配件给甲", dict(kind="equip", item=304, target=108), 4)
    sell = Choice("sell", "卖出甲", dict(kind="sell", uid=108))
    q = dict(round=11, band="band_bonus", seed=18, steps=7, money=0, promo=False,
             bag=[dict(name=item["name"], elite=False, slot=4, uid=304)],
             bench=[dict(name="甲", elite=False, slot=8, uid=108, items=[])], board=[])
    st = Obj(round_num=11, money=0)
    seat = Seat(q, slots={})
    packet = PacketMatchState(mode_id="mode_single_20", my_seat=1, round_num=11,
                              money=0, roster_known=True, is_rest_phase=True)
    packet.equip_bag = {4: dict(name=item["name"], elite=False)}
    packet.equip_entity_ids = {4: 513}
    packet.bench_units = {8: dict(name="甲", elite=False)}
    packet.bench_entity_ids = {8: 618}
    reply = dict(phase="econ", ranked=[dict(kind="sell", uid=108)])
    brain = Obj(_asset_root=tmp_path, variant="uabq_gf_split", runner=Obj(request=Mock(return_value=reply)),
                _decision_history=["old"], advice_limits={}, last_decision={})
    pf = object.__new__(PacketFastController)
    pf.state, pf.brain = packet, brain
    pf._held_shop_actions, pf._held_equip_slots = {}, {}
    first = dict(kind="sell", outcome="available", label=sell.label)
    order = dict(status="off", rows=[dict(kind="equip", outcome="available", label=equip.label), first])
    cfg = Obj(alt=sell, fail=False, blocked=set(), options=dict(auto_equip=True, preview=False))
    notes = []

    def decide(seat, st, *, auto_equip, **opts):
        chosen = equip if auto_equip else cfg.alt
        brain._decision_history = [*brain._decision_history, chosen.label]
        brain.advice_limits = dict(action=chosen.kind)
        brain.last_decision = dict(label=chosen.label, order=order)
        if cfg.fail and not auto_equip:
            raise RuntimeError("no alternative")
        return chosen

    brain.decide = Mock(side_effect=decide)

    def choose():
        (data / "items.json").write_text(json.dumps({"i": item}))
        (data / "effects.json").write_text(json.dumps({"sp": fx}))
        original = deepcopy(q)
        result = pf._decide_packet_choice(seat, st, blocked=cfg.blocked, on_status=notes.append, **cfg.options)
        assert q == original
        assert brain._decision_history == ["old", result.label]
        assert brain.advice_limits == dict(action=result.kind)
        assert brain.last_decision["label"] == result.label
        return result

    return Obj(**locals())


def test_same_reserve_first_with_and_without_one_passive_item(gear):
    s = gear
    assert s.choose() is s.sell
    assert len(s.notes) == 1 and "抓包穿装复核" in s.notes[0]
    assert s.brain.decide.call_count == 2
    key, q = s.brain.runner.request.call_args.args
    assert key == "rank" and not q["bag"] and (q["seed"], q["steps"]) == (19, 8)
    assert q["bench"][0]["items"] == [dict(name=s.item["name"], elite=False)]
    assert s.packet.equip_entity_ids == {4: 513} and s.packet.bench_entity_ids == {8: 618}


@pytest.mark.parametrize("case", [
    "late", "field", "other", "rank", "merge", "coupon", "bond", "trigger", "future",
    "elite", "stand_in", "identity", "target", "item", "name", "extra", "coop", "stale",
    "skill", "held", "locked", "rejected", "preview", "offer", "ready", "model", "mismatch",
    "bad_uid", "error", "budget", "phase", "source", "advisor",
])
def test_keep_original_gear_when_any_check_fails(gear, case):
    s = gear
    if case == "late": s.first["kind"] = "field"
    if case == "field": s.reply["ranked"][0]["kind"] = "field"
    if case == "other": s.reply["ranked"][0]["uid"] = 107
    if case == "rank": s.brain.runner.request.side_effect = RuntimeError("stopped")
    if case == "merge": s.q["bench"][0]["items"].append(dict(name=s.item["name"]))
    if case == "coupon": s.item["duration"] = 1
    if case == "bond": s.item["canGiveBond"] = True
    if case == "trigger": s.fx["counterType"] = "NEW"
    if case == "future": s.fx["buffs"][0]["bb"]["new"] = True
    if case == "elite": s.packet.bench_units[8]["elite"] = True
    if case == "stand_in": s.packet.bench_units[8]["is_stand_in"] = True
    if case == "identity": s.packet.bench_entity_ids.clear()
    if case == "target": s.packet.bench_units[8]["name"] = "乙"
    if case == "item": s.packet.equip_entity_ids.clear()
    if case == "name": s.packet.equip_bag[4]["name"] = "消耗品"
    if case == "extra": s.q["bag"].append(dict(slot=5))
    if case == "coop": s.packet.mode_id = "mode_multi_1"
    if case == "stale": s.packet.money = 1
    if case == "skill": s.q["strategy_skill_ready"] = True
    if case == "held":
        s.pf._held_shop_actions[ACT_REFRESH] = (s.packet.match_epoch, 11)
        s.cfg.blocked.add(ACT_REFRESH)
    if case == "locked": s.cfg.options["locked"] = ("甲",)
    if case == "rejected": s.cfg.options["rejected_equips"] = {4}
    if case == "preview": s.cfg.options["preview"] = True
    if case == "offer": s.q["promo"] = True
    if case == "ready": s.packet.is_ready = True
    if case == "model": s.brain.variant = "alphaark"
    if case == "mismatch": s.cfg.alt = Choice("ready", "准备", {})
    if case == "bad_uid": s.cfg.alt = Choice("sell", s.sell.label, {"uid": 107})
    if case == "error": s.cfg.fail = True
    if case == "budget": s.order["status"] = "timeout"
    if case == "phase": s.reply["phase"] = "offer"
    if case == "source": s.packet.roster_known = False
    if case == "advisor": s.brain._economy_model = Obj()
    assert s.choose() is s.equip and not s.notes
    if case in {"mismatch", "bad_uid", "error"}:
        assert s.brain.decide.call_count == 2
    else:
        assert s.brain.decide.call_count == 1
