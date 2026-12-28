"""雷电 14 单人雪原回放。真实接管前先用假控制器验证查名范围与交易次数。"""
from unittest.mock import Mock

import pytest

from agent.main import _AutoInputStopped
from agent.vision import DetailPanelReading, ShopSlotReading
from test_live_guards import _board_image, _landing_scene, _r3_purchase, game, screen


@pytest.mark.parametrize("issue", [
    "ok", "wrong_name", "not_exact", "equipped", "uncertain_rank", "wrong_slot", "no_panel",
    "unchanged_offer", "uncertain_offer", "new_round", "ambiguous_slots", "other_slot",
    "locked", "packet", "coop", "manual", "disabled", "takeover", "known", "summon",
])
def test_two_free_offers_with_one_untracked_slot(game, issue):
    ctrl, brain, fake = game
    ctrl._unattended = issue != "manual"
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": issue != "disabled"})
    ctrl.live_bench_slots = [(8, "摆渡人")]
    if issue == "known":
        ctrl.live_bench_slots.append((9, "拜松"))
    if issue == "summon":
        ctrl.live_bench_summon_slots[9] = {"name": "狼群"}
    tx, normal, selected, bought = _r3_purchase(game, name="仇白", promo=True, price=0)
    if issue == "coop":
        ctrl._play_mode = "coop"
    if issue == "packet":
        ctrl.info_source = "packet_fast"
    tx.roster_locked = issue == "locked"
    tx.before_slots = frozenset([7, 8, 9] if issue == "ambiguous_slots" else [8, 9])
    slots = sorted(tx.before_slots)
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: slots
    # 视觉上 #9 在购买前已占用，领取后从同一位置读到新人。旧页和新页都是三选一。
    rect = ctrl.geo.bench_slot_rect(8 if issue == "wrong_slot" else 9, 1280, 720)
    bought[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w] = 230
    next_card = ShopSlotReading(3, "仇白" if issue == "unchanged_offer" else "华法琳",
                                "operator", price=0, uncertain=issue == "uncertain_offer")
    page = screen(round_num=4 if issue == "new_round" else 3, in_promo_pick=True, shop_cards={3: next_card})
    ctrl.vision.read_state.side_effect = lambda _, img, **kw: page if img is bought else tx.state
    ctrl.vision.purchase_card_vacated.return_value = False
    ctrl.vision.purchase_card_vacated.side_effect = None
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if len(sim.clicks) == 1 else bought)

    def inspect(*args, **kwargs):
        if issue == "other_slot":
            slots.append(7)
        if issue == "takeover":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        return DetailPanelReading("华法琳" if issue == "wrong_name" else "仇白", "operator", 1.,
                                  elite=None if issue == "uncertain_rank" else 0,
                                  equips=["灵巧涡轮手套"] if issue == "equipped" else [],
                                  exact_title=issue != "not_exact", panel_opened=issue != "no_panel")

    ctrl.inspect_point_via_detail = Mock(side_effect=inspect)
    if issue == "ok":
        receipt = tx.run()
        assert receipt.confirmed and receipt.debit is None and receipt.new_slot == 9
        assert ctrl.live_bench_slots == [(8, "摆渡人")]
        assert ctrl.inspect_point_via_detail.call_args.args[3] == ctrl.geo.bench_slot_point(9, 1280, 720, shop_expanded=True)
        brain.sync_live_state(tx.state, map_id="m10")
        brain.apply_shadow_action = Mock()
        tx.commit(receipt, brain)
        assert dict(ctrl.live_bench_slots) == {8: "摆渡人", 9: "仇白"}
        with pytest.raises(RuntimeError):
            tx.commit(receipt, brain)
        brain.apply_shadow_action.assert_called_once()
    else:
        with pytest.raises(_AutoInputStopped):
            tx.run()
        assert "仇白" not in dict(ctrl.live_bench_slots).values()
    expect_inspect = {"ok", "wrong_name", "not_exact", "equipped", "uncertain_rank", "no_panel",
                      "other_slot", "takeover"}
    assert ctrl.inspect_point_via_detail.call_count == int(issue in expect_inspect)
    assert len(fake.clicks) == 2


@pytest.mark.parametrize("issue", [
    "ok", "known", "far", "more", "gained", "wrong_count", "wrong_name", "not_exact", "wrong_rank",
    "closed", "returned", "changed_board", "locked", "disabled", "coop", "packet", "manual",
])
def test_deploy_clears_adjacent_unnamed_shadow(game, issue):
    ctrl, _, device = game
    dep, actor = _landing_scene(game)
    dep.bench_locked = issue == "locked"
    ctrl._unattended = issue != "manual"
    if issue == "coop":
        ctrl._play_mode = "coop"
    if issue == "packet":
        ctrl.info_source = "packet_fast"
    if issue == "disabled":
        ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": False})
    ctrl.live_bench_slots = [(7, "野鬃"), (8, "折桠")]
    ctrl.live_bench_meta = {8: {"name": "折桠", "elite": False}}
    if issue == "known":
        ctrl.live_bench_slots.append((9, "摆渡人"))
    before = device.image
    ctrl.vision.detect_occupied_bench_slots.return_value = {
        "far": [8, 7, 5], "more": [9, 8, 7, 6], "gained": [8, 7],
    }.get(issue, [9, 8, 7])
    ctrl.vision.read_state = lambda _, im, **kw: screen(
        remaining_deploy=1 if im is before or issue == "wrong_count" else 0, raw_ready="准备就绪")

    def deploy(*args, **kwargs):
        device.image = _board_image(ctrl, (1, 3))
        ctrl.vision.detect_occupied_bench_slots.return_value = [7, 9] if issue == "gained" else [7]

    def inspect(*args, **kwargs):
        if issue == "returned":
            ctrl.vision.detect_occupied_bench_slots.return_value = [7, 9]
        elif issue == "changed_board":
            device.image = _board_image(ctrl)
        return DetailPanelReading("摆渡人" if issue == "wrong_name" else "折桠", "operator", 1.,
                                  elite=int(issue == "wrong_rank"), panel_opened=issue != "closed",
                                  exact_title=issue != "not_exact")

    actor.deploy_from_bench = Mock(side_effect=deploy)
    ctrl.inspect_point_via_detail = Mock(side_effect=inspect)
    if issue == "ok":
        assert dep.place(8, "折桠", (1, 3), "right", remaining=1) == ((1, 3), [7], None)
        assert dep.last_place_detail_verified
    else:
        with pytest.raises(_AutoInputStopped):
            dep.place(8, "折桠", (1, 3), "right", remaining=1)
    actor.deploy_from_bench.assert_called_once()
    checked = {"ok", "wrong_name", "wrong_rank", "not_exact", "closed", "returned", "changed_board"}
    assert ctrl.inspect_point_via_detail.call_count == int(issue in checked)
    assert not dep.confirmed_empty_slots
    assert dict(ctrl.live_bench_slots)[8] == "折桠" and not ctrl.board_unit_records


@pytest.mark.parametrize("issue", [
    "ok", "real_upper", "upper_uncertain", "upper_other", "bad_title", "empty", "not_exact",
    "lost_bench", "new_round", "wrong_count", "changed_board", "takeover", "packet", "coop",
])
def test_verified_empty_target_with_only_head_over_it(game, issue):
    ctrl, _, device = game
    dep, actor = _landing_scene(game)
    ctrl._unattended = True
    if issue == "packet":
        ctrl.info_source = "packet_fast"
    if issue == "coop":
        ctrl._play_mode = "coop"
    # 目标原先受下格干员遮挡，拖后目标块差值很低，只有上格是新分。
    target, upper, lower = (1, 2), (1, 1), (1, 3)
    ctrl._operator_tile_allowed = Mock(return_value=True)
    ctrl.live_bench_slots = [(5, "华法琳"), (6, "野鬃")]
    ctrl.live_bench_meta = {5: {"name": "华法琳", "elite": False}}
    ctrl.board_unit_records = {lower: "截云"}
    ctrl.occupied_board_cells.add(lower)
    device.image = before = _board_image(ctrl, target, lower)
    ctrl.vision.detect_occupied_bench_slots.return_value = [6, 5]
    ctrl.vision.read_state = lambda _, im, **kw: screen(
        round_num=6 if issue == "new_round" and im is not before else 5, raw_ready="准备就绪",
        remaining_deploy=1 if im is before or issue == "wrong_count" else 0)

    def drag(*args, **kwargs):
        device.image = _board_image(ctrl, target, lower, upper)
        ctrl.vision.detect_occupied_bench_slots.return_value = [6]

    def inspect(*args, **kwargs):
        label = kwargs["label"]
        if label.startswith("落格前"):
            return DetailPanelReading(None, None, panel_opened=False)
        if label.startswith("落点核对"):
            assert str(upper) in label
            if issue == "lost_bench":
                ctrl.vision.detect_occupied_bench_slots.return_value = []
            if issue == "takeover":
                ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
            if issue == "upper_other":
                return DetailPanelReading("截云", "operator", 1., elite=0, panel_opened=True, exact_title=True)
            if issue != "real_upper":
                return DetailPanelReading(None, None, panel_opened=None if issue == "upper_uncertain" else False)
        else:
            assert label == f"原定落点核对{target}"
            if issue == "changed_board":
                device.image = _board_image(ctrl, lower)
        return DetailPanelReading("截云" if issue == "bad_title" else "华法琳", "operator", 1., elite=0,
                                  panel_opened=issue != "empty", exact_title=issue != "not_exact")

    actor.deploy_from_bench = Mock(side_effect=drag)
    ctrl.inspect_point_via_detail = Mock(side_effect=inspect)
    if issue in ("ok", "real_upper"):
        expect = target if issue == "ok" else upper
        assert dep.place(5, "华法琳", target, "right", remaining=1) == (expect, [6], None)
        assert dep.last_place_detail_verified
    else:
        with pytest.raises(_AutoInputStopped):
            dep.place(5, "华法琳", target, "right", remaining=1)
    actor.deploy_from_bench.assert_called_once()
    extra = [x for x in ctrl.inspect_point_via_detail.call_args_list if "原定落点" in x.kwargs["label"]]
    assert len(extra) == int(issue in {"ok", "bad_title", "empty", "not_exact", "changed_board"})
    assert ctrl.board_unit_records == {lower: "截云"}
