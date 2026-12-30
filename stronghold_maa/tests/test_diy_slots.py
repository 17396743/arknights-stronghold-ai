"""Synthetic packet → local loadout → bundled policy, with no game or live config."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from agent import stronghold_proto as proto
from agent.alphaark_policy import AlphaArkBrain, BUNDLED_POLICIES
from agent.diy_slots import DiyPickOrder, LocalDiySlots
from agent.packet_capture import PacketEvent, StrongholdCatalogMapper
from agent.packet_fast import PacketMatchState
from test_stronghold_proto import _build_300_payload, _build_302_payload, _build_802_payload


M, W, C = "char_4152_morphs", "char_1035_wisdel", "char_1050_chen3"
SLOTS = {"5:1": M, "5:2": W, "6:1": C}
PICKS = ["莫菲丝", "维什戴尔", "赤刃明霄陈"]
OTHER = {"5:1": C, "5:2": M, "6:1": W}


def _pool(slots):
    return [(f"chess_char_{key[0]}_diy{key[2]}_a", char, 3) for key, char in slots.items()]


def _opening(*pools, embedded=None, loose=(), mode=None):
    players = [dict(uid=str(12345678 + seat), seat=seat, nick="Test", band="band_bonus", pool=pool)
               for seat, pool in enumerate(pools, 1)]
    return _build_300_payload(
        mode_id=mode or ("mode_multi_abyss" if len(players) > 1 else "mode_single_20"),
        map_id="act3autochess_m10", boss_id="boss_1", hidden_boss_id="boss_2",
        banned_map={"sargonShip": [30]}, diy_entries=list(loose), players=players, embedded_302=embedded)


def _sync(dec, seat, rd=1):
    diy = dec.catalog.key_to_identifier["chess_char_6_diy1_a"]
    return _build_302_payload(
        receiver_seat=seat, code=3, round_num=rd,
        team_segs=[dict(seat=seat, hp=40, level=1, gold=6, price=5, offers=[(0, 4, diy, 0)],
                        chars=[(101, diy, [])], items=[], units=[(101, 5, 3, 0, 0)])],
        bond_ids=dec.catalog.bond_identifiers)


def _feed(dec, state, msg, data):
    mapper = StrongholdCatalogMapper()
    events = dec.feed_frame(proto.ProtoFrame(ts_ms=1000 + msg, dir="s2c", msg=msg, data=data,
                                             role="room" if msg == 802 else "battle"))
    for kind, payload, ts in events:
        state.apply_event(PacketEvent(seq=state.last_seq + 1, ts=ts, kind=kind,
                                      payload=mapper.normalize_payload(kind, payload)))
    return [payload for _, payload, _ in events]


@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("seat", [1, 2])
def test_only_confirmed_local_loadout_reaches_screen(embedded, seat):
    dec, state = proto.StrongholdBinaryDecoder(), PacketMatchState()
    sync = _sync(dec, seat)
    pools = [_pool(OTHER), _pool(OTHER)]
    pools[seat - 1] = _pool(SLOTS)[::-1]
    opening = _opening(*pools, embedded=sync if embedded else None, loose=[(5, 1, C)])
    events = _feed(dec, state, 300, opening)
    # A third occurrence of an ambiguous key must not bring it back.
    assert "5:1" not in events[0]["diy_map"]
    if not embedded:
        assert "local_diy_slots" not in events[0]
        assert state.local_diy_slots is None
        events += _feed(dec, state, 302, sync)
    assert events[-1]["local_diy_slots"] == SLOTS
    assert dec.catalog.diy_slot_char == SLOTS
    screen = state.to_live_screen_state()
    assert screen.local_diy_slots.seat == seat
    assert screen.local_diy_slots.epoch == state.match_epoch
    assert dict(replace(screen).local_diy_slots.entries) == SLOTS
    assert any(row.name == PICKS[2] for row in screen.shop_cards.values())
    events[-1]["local_diy_slots"].clear()
    assert dict(screen.local_diy_slots.entries) == SLOTS
    watched = _feed(dec, state, 302, _sync(dec, 3 - seat, 2))
    assert state.is_spectating and all("local_diy_slots" not in p for p in watched)
    assert state.to_live_screen_state().local_diy_slots is None


def test_room_sync_then_late_join_cannot_republish_previous_match_loadout():
    dec, state = proto.StrongholdBinaryDecoder(), PacketMatchState()
    _feed(dec, state, 300, _opening(_pool(SLOTS)))
    _feed(dec, state, 302, _sync(dec, 1, 4))
    assert state.local_diy_slots and dec.catalog.diy_slot_char == SLOTS
    before = state.match_epoch
    room = _build_802_payload(state=5, mode_id="mode_multi", sets=[{"yanShip": [10, 11]}])
    _feed(dec, state, 802, room)
    assert state.match_epoch > before and not state.local_diy_slots
    late = _feed(dec, state, 302, _sync(dec, 1, 2))
    assert not any("local_diy_slots" in p for p in late)
    assert not state.local_diy_slots and not dec.catalog.diy_slot_char
    assert all(row.name != PICKS[2] for row in state.to_live_screen_state().shop_cards.values())


def test_single_roster_with_wrong_seat_does_not_label_our_shop():
    dec, state = proto.StrongholdBinaryDecoder(), PacketMatchState()
    _feed(dec, state, 300, _opening([], mode="mode_multi", loose=[(6, 1, C)]))
    _feed(dec, state, 302, _sync(dec, 2))
    assert state.my_seat == 2
    assert not dec.catalog.diy_slot_char and state.local_diy_slots is None
    assert all(row.name != PICKS[2] for row in state.to_live_screen_state().shop_cards.values())


def test_solo_detached_table_is_not_a_coop_source_or_a_cross_match_cache(tmp_path):
    cache = tmp_path / "flow.json"
    dec, state = proto.StrongholdBinaryDecoder(context_cache_path=cache), PacketMatchState()
    loose = [(5, 1, M), (5, 2, W), (6, 1, C)]
    _feed(dec, state, 300, _opening([], loose=loose))
    assert dict(state.local_diy_slots.entries) == SLOTS
    previous = state.local_diy_slots
    dec._save_context_cache("same-flow")
    recovered = proto.StrongholdBinaryDecoder(context_cache_path=cache)
    assert recovered._try_hydrate_from_cache("same-flow", 100., [])
    assert recovered.catalog.diy_slot_char == SLOTS
    assert not any("local_diy_slots" in p for p in _feed(recovered, PacketMatchState(), 302, _sync(recovered, 1)))
    _feed(dec, state, 300, _opening([], loose=loose, mode="mode_multi_abyss"))
    _feed(dec, state, 302, _sync(dec, 1))
    assert state.local_diy_slots is None
    _feed(dec, state, 300, _opening([]))
    assert state.match_epoch > previous.epoch and state.local_diy_slots is None
    assert not dec.catalog.diy_slot_char
    dec._save_context_cache("same-flow")
    assert not json.loads(cache.read_bytes())["flows"]["same-flow"]["diy_map"]
    state.local_diy_slots = previous
    assert state.to_live_screen_state().local_diy_slots is None


@pytest.mark.parametrize("invalid", ["conflict", "wrong_type", "wrong_uid", "only_teammate"])
def test_bad_loadout_does_not_fall_back_to_a_whole_frame_scan(invalid, monkeypatch):
    dec, state = proto.StrongholdBinaryDecoder(), PacketMatchState()
    mine = _pool(SLOTS)
    if invalid == "conflict":
        mine.extend([("chess_char_6_diy1_b", M, 3), mine[2]])
    elif invalid == "wrong_type":
        mine[2] = (*mine[2][:2], 1)
    elif invalid == "wrong_uid":
        original = proto.parse_chess_loadouts
        monkeypatch.setattr(proto, "parse_chess_loadouts",
                            lambda data: [replace(g, uid="99999999") for g in original(data)])
    pools = [mine] if invalid != "only_teammate" else [[], _pool(OTHER)]
    _feed(dec, state, 300, _opening(*pools, loose=[(5, 1, M), (5, 2, W), (6, 1, C)]))
    _feed(dec, state, 302, _sync(dec, 1))
    assert not state.local_diy_slots
    assert not dec.catalog.diy_slot_char
    assert all(row.name not in PICKS for row in state.to_live_screen_state().shop_cards.values())


def test_bad_updates_cannot_replace_slots_and_seat_change_discards_them():
    state = PacketMatchState()
    base = dict(source_msg=302, my_seat=2, seat=2, local_diy_slots=SLOTS)
    state._apply_scalars(base)
    assert dict(state.local_diy_slots.entries) == SLOTS
    for patch in (dict(local_diy_slots={}), dict(local_diy_slots={**SLOTS, "6:2": 2}),
                  dict(seat=1), dict(view_seat=1), dict(source_msg=306), dict(is_spectating=True)):
        assert LocalDiySlots.from_packet(dict(base, **patch), 0, 2) is None
        state._apply_scalars(dict(base, **patch))
        assert dict(state.local_diy_slots.entries) == SLOTS
    for slots in ({"5:1": M}, OTHER):
        state._apply_scalars(dict(base, local_diy_slots=slots))
        assert dict(state.local_diy_slots.entries) == SLOTS
    state._apply_scalars(dict(my_seat=1, diy_map=OTHER))
    assert state.local_diy_slots is None


def _table():
    candidates = [dict(charId=key, name=name) for key, name in zip((M, W, C), PICKS)]
    return dict(bringLimits={"5": 2, "6": 2}, tiers={
        tier: dict(slots=[f"chess_char_{tier}_diy{i}_a" for i in (1, 2, 3)], cands=candidates)
        for tier in ("6", "5")})


@pytest.mark.parametrize("slots", [None, {"5:1": M, "6:1": C}, {"5:1": M}, {"5:1": M, "5:2": M},
                                    {**SLOTS, "5:2": "char_999_unknown"}, {**SLOTS, "6:3": C}])
def test_lossy_lists_stay_on_visible_fallback(slots):
    order = DiyPickOrder(_table())
    local = LocalDiySlots(1, 1, tuple(slots.items())) if slots else None
    state = dict(board=[], bench=[], shop=[dict(name=PICKS[2])], diy_map=SLOTS)
    notes = []
    order.apply(state, local, notes)
    assert "diy_picks" not in state and "推断" in notes[0]


def test_policy_slot_order_uses_its_own_table_even_when_catalog_is_complete(tmp_path, monkeypatch):
    (tmp_path / "diy_v3_1_1.json").write_text(json.dumps(_table()), encoding="utf-8")
    monkeypatch.setitem(BUNDLED_POLICIES, "test_bundle", SimpleNamespace())
    brain = SimpleNamespace(variant="test_bundle", _asset_root=tmp_path, ops=frozenset(PICKS),
                            env=SimpleNamespace(catalog=SimpleNamespace(operators=dict.fromkeys(PICKS))))
    AlphaArkBrain._load_diy(brain)
    state = dict(board=[dict(name=PICKS[0])], bench=[], shop=[dict(name=PICKS[2])])
    brain._diy_order.apply(state, LocalDiySlots(1, 1, tuple(reversed(SLOTS.items()))), [])
    assert state["diy_picks"] == PICKS
    brain.variant = "generic"
    AlphaArkBrain._load_diy(brain)
    assert brain._diy_order is None
