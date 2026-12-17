"""Selection accepts only the verified recipients and excludes impossible draws."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import BENCH_CAPACITY, StrongholdRLEnv, UnitInst
from recruitment import TARGET_ITEMS, choose_recruitment_target, rank_recruitment_targets, first_covenant


@pytest.fixture()
def setup():
    e = StrongholdRLEnv(enable_v8_obs=True, difficulty_mode="mode_single_20")
    e.reset(seed=9)
    e.level = 6
    e.banned_core = set()
    e.banned_add = set()
    e.allowed_ops_by_tier = {k:list(v) for k,v in e.catalog.ops_by_tier.items()}
    e.board = [UnitInst(e.catalog.operators[n]) for n in ("银灰", "伊桑", "慕斯")]
    return e


@pytest.mark.parametrize("item", sorted(TARGET_ITEMS))
def test_only_actual_holders_and_their_first_bond(setup, item):
    e = setup
    a, b, c = e.board
    assert first_covenant(b) == "奥术"
    assert first_covenant(a) == "谢拉格"
    e.focus_faction = "谢拉格"
    state = e.rng.getstate()
    assert choose_recruitment_target(e, item, [b, a]) is a
    assert choose_recruitment_target(e, item, [b]) is b
    assert rank_recruitment_targets(e, item, [b, a], priority=["伊桑"])[0] is b
    assert rank_recruitment_targets(e, item, [b, a], priority=["无此人", "无此人","伊桑"])[0] is b
    e.banned_core.add("谢拉格")
    assert choose_recruitment_target(e, item, [a, b]) is b
    e.banned_add.add("奥术")
    assert choose_recruitment_target(e, item, [b]) is None
    assert e.rng.getstate() == state


def test_no_recipients_or_exhausted_pool(setup):
    e = setup
    assert not rank_recruitment_targets(e, "人事部文档", e.board)
    assert not rank_recruitment_targets(e, "伊桑", e.board)
    for item in TARGET_ITEMS:
        assert choose_recruitment_target(e, item, []) is None
    e.card_pool = {n:0 for n in e.catalog.operators}
    assert not rank_recruitment_targets(e, "简易通讯机", e.board)
    e.card_pool["银灰"] = 2
    assert choose_recruitment_target(e, "寻呼模块", e.board) is e.board[0]
    e.level = e.catalog.operators["银灰"].tier - 1
    assert not rank_recruitment_targets(e, "寻呼模块", e.board)


def test_ethan_tie_is_not_a_guaranteed_target(setup, monkeypatch):
    e = setup
    monkeypatch.setattr(e, "_covenant_counts", lambda: {"炎": 3, "乌萨斯": 3, "绝技": 7})
    e.focus_faction = "炎"
    rng = e.rng.getstate()
    assert e.ethan_virtual_covenant() is None
    assert e._ethan_draw_pool()[0] in ("炎", "乌萨斯")
    assert e.rng.getstate() == rng
    e.rng.seed(131)
    assert {e._ethan_draw_pool(settle=True)[0] for _ in range(24)} == {"乌萨斯", "炎"}
    monkeypatch.setattr(e, "_covenant_counts", lambda: {"炎": 2, "独行": 1})
    assert e._ethan_draw_pool()[0] == "炎"


def test_communicator_does_not_lose_a_draw_on_full_roster(setup):
    e = setup
    holder = e.board[0]
    e.board += [UnitInst(e.catalog.operators["伊桑"], elite=True)
                for _ in range(e.deploy_cap - len(e.board))]
    e.bench = [UnitInst(e.catalog.operators["慕斯"], elite=True) for _ in range(BENCH_CAPACITY)]
    e.card_pool = {n: 0 for n in e.catalog.operators}
    e.card_pool["耶拉"] = 2
    rng = e.rng.getstate()
    comm = e.catalog.equipments["简易通讯机"]
    e._acquire_equipment(comm, elite=True, target=holder)
    assert len(e.pending_recruitment_items) == 1
    assert e.pending_recruitment_items[0].elite
    assert not e.use_pending_recruitment_item(0, holder)
    e.bench.pop()
    assert not e.use_pending_recruitment_item(0, holder)
    assert not rank_recruitment_targets(e, comm.name, [holder], elite=True)
    assert e.rng.getstate() == rng and e.card_pool["耶拉"] == 2
    e.bench.pop()
    assert e.use_pending_recruitment_item(0, holder)
    assert e._count_non_elite("耶拉") == 2 and e.card_pool["耶拉"] == 0
    assert not e.pending_recruitment_items
    # The very next copy is guaranteed to merge, so it needs no spare slot.
    e.card_pool["耶拉"] = 1
    assert e.use_recruitment_item(comm, target=holder)
    assert any(u.elite and u.spec.name == "耶拉" for u in e._all_units())


@pytest.mark.parametrize("rnd", [3, 4, 5, 7, 10, 13])
def test_jessica_pager_on_rest_without_changing_default_candidates(setup, rnd):
    e = setup
    assert "band_jesica" not in e.catalog.strategies
    e._apply_opening_strategy("band_jesica")
    assert e.hp == 22 and e.get_obs().shape == (2119,)
    e.external_recruitment = True
    e.hp = 99
    e.round_num = rnd - 1
    e._settle_round_and_advance("balanced")
    assert e.round_num == rnd
    assert sum(q.spec.name == "寻呼模块" for q in e.equip_bag) == int(rnd in (4, 7, 10, 13))
