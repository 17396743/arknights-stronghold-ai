"""A failed sale/recall receipt must not lead to a second drag or a needless full scan."""

from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from agent.actions import AutoInputStopped
from agent.alphaark_live import AlphaArkTurn
from agent.alphaark_runtime import AlphaArkError
from agent.drag_shop import OcrDragShop
from agent.vision import BoardScan, DetailPanelReading
from test_alphaark_live import demo, game, screen  # noqa: F401 -- shared offline fixtures


def make_turn(demo):
    owner, brain, _, st, device = demo
    device.image = np.full((720, 1280, 3), 70, np.uint8)
    st.round_num = 8
    owner._last_observed_ocr_round = 8
    turn = AlphaArkTurn(owner, brain, object(), device, 1., [])
    turn.st = st
    turn.locked = set()
    turn.actor = Mock(w=1280, h=720, history=[], dry_run=False)
    turn.actor.drag_view = OcrDragShop(owner, turn.context, st)
    turn.same_rest = lambda s: s.is_rest_phase and not s.is_ready and not s.is_battle and not s.in_promo_pick
    turn._confirm = Mock()
    owner._check_auto_input = Mock()
    owner.read_manual_control = Mock(return_value={"pending_commands": [], "click_inspect_uncertain": True})
    v = owner.vision
    v._has_free_pick_prices = Mock(return_value=False)
    v.same_frame_ocr = Mock(side_effect=lambda *a: nullcontext())
    v.has_facing_prompt = Mock(return_value=False)
    v.read_equip_replace_cancel = Mock(return_value=None)
    v.shop_toggle_expanded = Mock(return_value=False)
    v.read_money = Mock(return_value=st.money + 1)
    return turn, v, owner, brain


@pytest.mark.parametrize("area", ["board", "bench"])
@pytest.mark.parametrize("case", ["closed", "detail", "both", "transient"])
def test_confirm_one_sale_from_local_evidence(demo, case, area):
    t, v, o, b = make_turn(demo)
    closed = screen(round_num=8, shop_expanded=False)
    view = {"detail": case in ("detail", "both"), "closed": case in ("closed", "both")}
    piece = b.observe(o, t.st).identity(109 if area == "bench" else b.board_uid((3, 3)))
    before = True

    def read(*args, **kwargs):
        nonlocal before
        if before:
            before = False
            return t.st
        if case == "transient" and v.read_state.call_count == 2:
            return closed
        return closed if view["closed"] else t.st

    v.read_state = Mock(side_effect=read)
    v.has_detail_panel.side_effect = lambda _: not before and v.read_state.call_count > 1 and view["detail"]
    t.actor.ensure_shop_open.side_effect = lambda _: view.update(closed=False)
    t.actor.dismiss_detail.side_effect = lambda: view.update(detail=False)
    t._hand = Mock(side_effect=[{9}, set(), set()] if area == "bench" else [{9}] * 3)
    dep = Mock()
    dep._grid_frame.side_effect = [BoardScan((), {}, {s: .9 for s in cells})
                                   for cells in [[(3, 3), (4, 3)], [(4, 3)], [(4, 3)]]]
    t._deployment = Mock(return_value=dep)
    t._remove(piece, sale=True)
    assert t.actor.dismiss_detail.call_count == int(case in ("detail", "both"))
    assert t.actor.ensure_shop_open.call_count == int(case in ("closed", "both"))
    assert t.actor.sell_bench_unit.call_count == int(area == "bench")
    assert t.actor.sell_board_unit.call_count == int(area == "board")
    assert v.read_money.call_count == 2 and b.counts["sells"] == 1
    assert (9, "慕斯") not in o.live_bench_slots if area == "bench" else (3, 3) not in o.board_unit_records


@pytest.mark.parametrize("case", ["manual", "battle", "new_round", "modal", "facing", "unknown", "offer",
                                  "unclear", "no_credit", "still_occupied", "ignored", "one_good"])
def test_do_not_resend_or_commit_an_unconfirmed_sale(demo, case):
    t, v, o, b = make_turn(demo)
    piece = b.observe(o, t.st).identity(109)
    closed = screen(round_num=8, shop_expanded=False)
    failed = screen(round_num=9 if case == "new_round" else 8, shop_expanded=False, is_battle=case == "battle")
    views = [t.st, closed, failed]
    if case in ("no_credit", "still_occupied", "one_good"):
        views.extend([t.st] if case == "one_good" else [t.st] * 8)
    seq = iter(views)
    v.read_state = Mock(side_effect=lambda *a, **k: next(seq, failed))
    if case == "facing":
        v.has_facing_prompt.return_value = True
    if case == "modal":
        v.read_equip_replace_cancel.return_value = (1, 2)
    if case == "unclear":
        v.shop_toggle_expanded.return_value = None
    if case == "offer":
        v._has_free_pick_prices.return_value = True
    if case == "unknown":
        t.st.round_num = closed.round_num = failed.round_num = None
    if case == "manual":
        o.read_manual_control.side_effect = lambda: {
            "pending_commands": ["manual"] if v.read_state.call_count >= 3 else []
        }
    if case == "no_credit":
        v.read_money.return_value = t.st.money
    t._hand = Mock(side_effect=lambda _: {9} if case == "still_occupied" or t._hand.call_count == 1 else set())
    with pytest.raises((AlphaArkError, AutoInputStopped)):
        t._remove(piece, sale=True)
    assert t.actor.ensure_shop_open.call_count == int(case in ("ignored", "no_credit", "still_occupied", "one_good"))
    assert t.actor.sell_bench_unit.call_count == 1 and not t.actor.dismiss_detail.called
    assert o.live_bench_slots == [(9, "慕斯")] and not b.counts.get("sells")


@pytest.mark.parametrize("case", ["extra", "missing", "real", "no_count", "unverified", "wrong_dest", "wrong_elite",
                                  "wrong_equip", "source_lit", "second_delta", "interrupted", "ledger", "stale_count"])
def test_recall_confirms_only_one_unrelated_cell_and_new_reserve_slot(demo, case):
    t, v, o, b = make_turn(demo)
    src, other, delta = (3, 2), (1, 3), (5, 0)
    piece = dict(name="镜匠", cell=list(src), uid=b.board_uid(src), elite=True, items=[])
    o.board_unit_records = {src: "镜匠", other: "空弦"}
    if case == "real":
        o.board_unit_records[delta] = "霜叶"
    o.occupied_board_cells = set(o.board_unit_records)
    o.board_unit_meta = {cell: dict(name=name, elite=cell == src, equips=[], uncertain=False)
                         for cell, name in o.board_unit_records.items()}
    t.st.remaining_deploy = b.env.deploy_cap - len(o.board_unit_records)
    if case == "ledger":
        t.st.remaining_deploy += 1
    before = {src, other}
    after = {other}
    if case in ("missing", "real"):
        before.add(delta)
    else:
        after.add(delta)
    if case == "second_delta":
        after.add((5, 1))
    poses = iter([before])
    dep = Mock()
    dep._grid_frame.side_effect = lambda _: BoardScan((), {}, {cell: .95 for cell in next(poses, after)})
    t._deployment = Mock(return_value=dep)
    rem = t.st.remaining_deploy + 1
    ok = screen(round_num=8, remaining_deploy=None if case == "no_count" else rem)
    v.read_state = Mock(side_effect=lambda *a, **k: (
        t.st if v.read_state.call_count == 1 else
        screen(round_num=9) if case == "interrupted" and o.inspect_point_via_detail.call_count else
        screen(round_num=8, remaining_deploy=rem - 1) if case == "stale_count" and o.inspect_point_via_detail.call_count == 3 else ok
    ))
    t._hand = Mock(side_effect=lambda _: {9} if t._hand.call_count == 1 else {8, 9})
    empty = DetailPanelReading(None, None, panel_opened=False)
    title = DetailPanelReading("镜匠" if case != "wrong_dest" else "卡达", "operator", 1.,
                               panel_opened=True, elite=int(case != "wrong_elite"), exact_title=True,
                               equips=["维式重锤"] if case == "wrong_equip" else [])
    spot = (DetailPanelReading("霜叶", "operator", 1., panel_opened=True, elite=0, exact_title=True)
            if case == "real" else DetailPanelReading(None, None) if case == "unverified" else empty)
    o.inspect_point_via_detail = Mock(side_effect=[title, title if case == "source_lit" else empty, spot])
    if case in ("missing", "extra", "real"):
        t._remove(piece, sale=False)
        assert o.inspect_point_via_detail.call_count == 3
        assert src not in o.board_unit_records and (8, "镜匠") in o.live_bench_slots
        assert o.live_bench_meta[8]["elite"] is True
    else:
        with pytest.raises(AlphaArkError):
            t._remove(piece, sale=False)
        assert o.board_unit_records[src] == "镜匠" and (8, "镜匠") not in o.live_bench_slots
        assert o.inspect_point_via_detail.call_count <= 3
    t.actor.recall_from_board.assert_called_once()
    assert not t.actor.sell_board_unit.called
