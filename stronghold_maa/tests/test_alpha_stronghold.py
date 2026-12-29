"""CPU actor boundary tests. No external weight, JS runtime or device is needed."""
from hashlib import sha256
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from agent import alpha_stronghold as ast, weight_bank as bank
from agent.brain_protocol import ProtocolError
from agent.economy_reranker import for_profile


def _input():
    return dict(ints=[0, 0, 0, 0, 0, 2, 7, 0, 0, 0, 4, 8, 0, 1, 0, 3, 1, 0, 0, 0],
                floats=[0.] * 96, ci=[1, 3, -1, 0], cf=[0.] * 16, ctx=[3, 4], index=[0])


def test_bind_items_remaps_candidate_refs_after_removing_equipped_rows():
    inp = _input()
    d = ast.batch(inp)
    assert d["rec_i"][:, 0].tolist() == [0, 2, 3]
    assert d["equip_i"][:, 1].tolist() == [8]
    assert d["owners"].tolist() == [[0.], [1.], [0.]]
    assert d["cand_i"].tolist() == [[1, 2, -1, 0]]
    assert d["cand_f"].dtype == np.float32 and d["rec_i"].dtype == np.int64
    assert inp == _input()


def test_no_equipment_neutral_column_and_reward_context():
    raw = _input()
    raw["ints"][10] = 2
    raw["ctx"] = [4, 7]
    d = ast.batch(raw)
    assert d["context"].tolist() == [4, 7]
    assert d["owners"].shape == (4, 1) and not d["owners"].any()
    assert d["equip_i"].shape == (1, 5) and not d["equip_i"].any()
    assert d["cand_i"][0][1] == 3


@pytest.mark.parametrize(("key", "where", "bad"), [
    ("ints", 0, 1), ("ints", 5, 9), ("ints", 13, -1), ("ints", 13, 2),
    ("ints", 13, 4), ("floats", 3, math.nan), ("ci", 0, 24), ("ci", 1, 4),
    ("ci", 2, -2), ("ci", 3, 4096), ("cf", 7, math.inf), ("ctx", 0, 6), ("ctx", 1, 8)])
def test_reject_incomplete_observation_or_untrusted_refs(key, where, bad):
    raw = _input()
    raw[key][where] = bad
    with pytest.raises(ProtocolError):
        ast.batch(raw)


def test_pool_ready_without_inventing_a_layout_or_candidate():
    choices = [dict(kind="end_prep"), dict(kind="buy_shop", slot=5), dict(kind="level_up")]
    ranked = ast.collapse(choices, [0, 1, 0, 0, 0], [900, 901, 900, 900, 900])
    assert [a.kind for a in ranked] == ["end_prep", "buy_shop"]
    assert ranked[0].fields == {} and ranked[0].score == pytest.approx(900 + math.log(4))
    assert ranked[1].fields == {"slot": 5}
    assert "score" not in choices[1]


@pytest.mark.parametrize(("indices", "scores"), [
    ([0, 0], [0., 1.]), ([1], [0.]), ([-1], [0.]), ([False], [1.]),
    ([0], [math.nan]), ([0], [math.inf])])
def test_cannot_add_or_duplicate_actions(indices, scores):
    with pytest.raises(ProtocolError):
        ast.collapse([dict(kind="refresh_shop")], indices, scores)


def test_reject_unsupported_and_incomplete_screens_before_loading_encoder():
    net = ast.AlphaStronghold.__new__(ast.AlphaStronghold)
    for doc in ({"phase": "placement"}, {"phase": "prep", "unknown_regions": ["shop"]}):
        with pytest.raises(ProtocolError, match="无法确认"):
            net.frame(doc)


def test_same_encoder_for_all_offline_and_party_difficulties():
    modes = ["mode_single_" + str(n) for n in (1, 5, 10, 15, 20)]
    modes += ["mode_multi_normal", "mode_multi_hard", "mode_multi_abyss"]
    for i, mode in enumerate(modes):
        env = SimpleNamespace(difficulty_mode=mode)
        assert ast.AlphaStronghold.context(env, SimpleNamespace(refresh_cost=0)) == {
            "mode_id": i, "refresh_cost": 0}


def test_only_complete_pinned_runtime_is_listed_and_selectable(tmp_path, monkeypatch):
    key = "siracusa_v23"
    raw = b"test files never executed"
    monkeypatch.setattr(ast, "PINNED", {rel: sha256(raw).hexdigest() for rel in ast.PINNED})
    for rel in ast.PINNED:
        assert not bank.list_weights(tmp_path, [])["economy"]
        with pytest.raises(ValueError):
            bank.selection(tmp_path, key, bank.V440)
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(raw)
    assert bank.list_weights(tmp_path, [])["economy"][0]["path"] == ast.BIN
    combo = bank.selection(tmp_path, key, bank.V440)
    assert combo["base"] == key and combo["placement"] == bank.ORIGINAL
    with pytest.raises(ValueError):
        bank.selection(tmp_path, "solo20", bank.V440)
    monkeypatch.setenv(bank.ENV, json.dumps(combo))
    assert for_profile("victoria_v1", tmp_path) is None
    f.write_bytes(b"modified")
    assert not bank.list_weights(tmp_path, [])["economy"]
    with pytest.raises(ValueError, match="校验"):
        ast.check_files(tmp_path, force=True)
