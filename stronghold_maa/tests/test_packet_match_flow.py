"""抓包快速休整入口与跨局连续结算状态机回归测试（纯假设备 + 模拟桥接器，全离线零网络）。"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.main import StrongholdAgentController
from agent.vision import OcrBox, StrongholdVision


SETTLEMENT_BOX = (964, 590, 294, 130)


class _FakeJob:
    def __init__(self, result: Any = None) -> None:
        self._result = result

    def wait(self) -> "_FakeJob":
        return self

    def get(self) -> Any:
        return self._result


class _FakeController:
    def __init__(self, image: np.ndarray) -> None:
        self.image = image
        self.clicks: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int, int]] = []

    def post_screencap(self) -> _FakeJob:
        return _FakeJob(self.image)

    def post_click(self, x: int, y: int) -> _FakeJob:
        self.clicks.append((x, y))
        return _FakeJob(True)

    def post_swipe(self, x1: int, y1: int, x2: int, y2: int, dur: int) -> _FakeJob:
        self.swipes.append((x1, y1, x2, y2, dur))
        return _FakeJob(True)


class _FakePacketBridge:
    """模拟抓包桥接器：严格复用 is_rest_turn_ready / execute_rest_turn 契约。"""

    def __init__(self, owner: StrongholdAgentController, *, with_pf_state: bool = False) -> None:
        self.owner = owner
        self.ready = False
        self.reason = "当前协议状态尚未切入休整期"
        self.in_battle = False
        self.ready_checks = 0
        self.rest_calls = 0
        self.ocr_suspends = 0
        self._next_handler: Callable[[Any, dict[str, Any]], dict[str, Any]] | None = None
        self.pf = (
            SimpleNamespace(
                state=SimpleNamespace(
                    round_num=None,
                    roster_known=True,
                    is_rest_phase=False,
                    in_promo_pick=False,
                )
            )
            if with_pf_state
            else None
        )

    def arm_rest_turn(
        self,
        *,
        round_num: int | None = 14,
        strategy_id: str = "band_bonus",
        custom_result: dict[str, Any] | None = None,
        on_exec: Callable[["_FakePacketBridge"], None] | None = None,
    ) -> None:
        self.ready = True
        self.reason = ""
        self.in_battle = False
        if self.pf is not None:
            self.pf.state.round_num = round_num
            self.pf.state.roster_known = True
            self.pf.state.is_rest_phase = True
            self.pf.state.in_promo_pick = False

        def _run(_ctrl: Any, cfg: dict[str, Any]) -> dict[str, Any]:
            self.ready = False
            if on_exec is not None:
                on_exec(self)
            if custom_result is not None:
                return dict(custom_result)
            eff_strategy = str(self.owner.match_strategy_id or cfg.get("strategy_id") or strategy_id)
            self.owner.match_strategy_id = eff_strategy
            self.owner._last_turn_round = round_num
            self.owner.occupied_board_cells.add((2, 1))
            self.owner.board_unit_records[(2, 1)] = "能天使"
            if self.pf is not None:
                self.pf.state.is_rest_phase = False
            return {
                "ok": True,
                "degraded": False,
                "degraded_reason": "",
                "observe_aborted": False,
                "actions": ["准备就绪"],
                "ready_clicked": True,
                "round": round_num,
            }

        self._next_handler = _run

    def is_rest_turn_ready(self) -> tuple[bool, str]:
        self.ready_checks += 1
        return self.ready, self.reason

    def is_in_battle(self) -> bool:
        return self.in_battle

    @contextmanager
    def suspend_projection_for_ocr(self):
        self.ocr_suspends += 1
        yield

    def execute_rest_turn(self, controller: Any, cfg: dict[str, Any]) -> dict[str, Any]:
        self.rest_calls += 1
        if self._next_handler is not None:
            return self._next_handler(controller, cfg)
        return {"ok": False, "degraded": True, "degraded_reason": "unarmed"}


def _make_controller(tmp_path: Path, ocr_label_ref: list[str]) -> StrongholdAgentController:
    dbg = tmp_path / "debug"
    dbg.mkdir(parents=True, exist_ok=True)
    core = StrongholdAgentController(
        preview_path=dbg / "last_self_check.png",
        control_path=dbg / "manual_control.json",
        state_path=dbg / "ai_memory_state.json",
        override_path=dbg / "memory_override.json",
        preset_path=tmp_path / "presets" / "custom_presets.json",
    )
    core.vision = StrongholdVision(
        core.geo,
        core.data_dir,
        ocr_fn=lambda _im, _rect: ([OcrBox(ocr_label_ref[0], 100, 200, 200, 60)] if ocr_label_ref[0] else []),
    )
    return core


def test_packet_fast_three_matches_repeated_settlement_and_strategy_inheritance(tmp_path: Path) -> None:
    """连续 3 局快速休整 + 跨局继承策略 + 每局 2 次同一结算动画：每局记 1 次、清旧局、不误报卡住。"""
    ocr_text = [""]
    core = _make_controller(tmp_path, ocr_text)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctrl = _FakeController(img)
    bridge = _FakePacketBridge(core)
    core._packet_bridge = bridge
    core._get_brain("rule", "")

    rest_cfg = {
        "brain": "rule",
        "model_path": "",
        "strategy_id": "band_bonus",
        "auto_ready": True,
    }
    expected_outcomes = ["模拟完成", "模拟中断", "模拟完成"]

    for match_idx, outcome in enumerate(expected_outcomes, start=1):
        core._strategy_attempts = 2
        bridge.arm_rest_turn(round_num=14, strategy_id="band_bonus")
        prev_ready_checks = bridge.ready_checks

        rest_res = core.execute_rest_turn(None, ctrl, rest_cfg)
        assert rest_res["ok"] is True
        assert bridge.rest_calls == match_idx
        assert bridge.ready_checks == prev_ready_checks + 1
        assert bridge.ocr_suspends == 0
        # 确认进入新回合后：跨局策略与局内状态正常继承/保留，上局结算去重与流程计数全部解除
        assert core.match_strategy_id == "band_bonus"
        assert core._last_turn_round == 14
        assert (2, 1) in core.occupied_board_cells
        assert core._match_settled is False
        assert core._strategy_attempts == 0
        assert core._flow_last_step == ""
        assert core._flow_repeat == 0

        ocr_text[0] = outcome
        settle_param = {"step": "settlement", "label": "返回主页", "auto_next": True}
        s1 = core.execute_match_flow(None, ctrl, settle_param, box=SETTLEMENT_BOX)
        assert s1["clicked"] is True
        assert s1["repeat"] == 1
        assert core._flow_repeat == 1
        assert core._flow_last_step == "settlement"
        assert core._matches_finished == match_idx
        assert core._match_settled is True
        assert core._last_turn_round == 0
        assert core.match_strategy_id is None
        assert core.occupied_board_cells == set()
        assert core.board_unit_records == {}

        # 结算动画未退完期间发生普通轮询（无新的就绪休整）+ 第 2 次命中同一结算动画：只补点不重复计数
        ocr_text[0] = ""
        hit_poll, _ = core.check_rest_phase(None, img)
        assert hit_poll is False
        assert core._match_settled is True

        ocr_text[0] = outcome
        s2 = core.execute_match_flow(None, ctrl, settle_param, box=SETTLEMENT_BOX)
        assert s2["clicked"] is True
        assert s2["repeat"] == 2
        assert core._flow_repeat == 2
        assert core._matches_finished == match_idx
        assert core._match_results == expected_outcomes[:match_idx]

    assert core._matches_finished == 3
    assert core._match_results == ["模拟完成", "模拟中断", "模拟完成"]
    assert len(ctrl.clicks) == 6
    assert list((tmp_path / "debug").glob("flow_stuck_*.png")) == []


def test_auto_next_false_keeps_settlement_without_click_or_recount(tmp_path: Path) -> None:
    """auto_next=False 结算只记 1 次战绩并清空局内状态，不点击返回且重复识别不重复计数。"""
    ocr_text = ["模拟中断"]
    core = _make_controller(tmp_path, ocr_text)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctrl = _FakeController(img)
    bridge = _FakePacketBridge(core)
    core._packet_bridge = bridge

    bridge.arm_rest_turn(round_num=11, strategy_id="band_bonus")
    core.execute_rest_turn(None, ctrl, {"brain": "rule", "strategy_id": "band_bonus"})
    assert core._last_turn_round == 11
    assert core._match_settled is False

    res1 = core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": False},
        box=SETTLEMENT_BOX,
    )
    assert res1["clicked"] is False
    assert res1["reason"] == "report_kept"
    assert ctrl.clicks == []
    assert core._matches_finished == 1
    assert core._match_results == ["模拟中断"]
    assert core._last_turn_round == 0
    assert core._match_settled is True

    res2 = core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": False},
        box=SETTLEMENT_BOX,
    )
    assert res2["clicked"] is False
    assert res2["reason"] == "report_kept"
    assert ctrl.clicks == []
    assert core._matches_finished == 1
    assert core._match_results == ["模拟中断"]


def test_empty_poll_failure_or_pause_cannot_forge_new_match(tmp_path: Path) -> None:
    """空轮询、降级失败、观测中止或人工暂停均不得伪造新对局解除 _match_settled。"""
    ocr_text = ["模拟完成"]
    core = _make_controller(tmp_path, ocr_text)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctrl = _FakeController(img)
    bridge = _FakePacketBridge(core, with_pf_state=True)
    core._packet_bridge = bridge

    # 第 1 局正常快速休整并完成结算
    bridge.arm_rest_turn(round_num=14, strategy_id="band_bonus")
    core.execute_rest_turn(None, ctrl, {"brain": "rule", "strategy_id": "band_bonus"})
    core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": True},
        box=SETTLEMENT_BOX,
    )
    assert core._matches_finished == 1
    assert core._match_settled is True
    assert core._last_turn_round == 0

    # 1) 降级/超时失败不能重置 _match_settled
    bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": False, "degraded": True, "degraded_reason": "ack_timeout", "actions": [], "ready_clicked": False},
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True

    # 2) AlphaArk 观测中止不能重置 _match_settled
    bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": True, "observe_aborted": True, "actions": [], "ready_clicked": False},
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True

    # 3) 排空报文后离开休整期/无有效回合的空轮询（含带 pf.state 与纯模拟 bridge 两种形态）不能重置 _match_settled
    bridge.arm_rest_turn(
        round_num=14,
        custom_result={"ok": True, "degraded": False, "degraded_reason": "", "actions": [], "ready_clicked": False},
        on_exec=lambda b: setattr(b.pf.state, "is_rest_phase", False),
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True

    bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": True, "actions": [], "ready_clicked": False, "round": None},
        on_exec=lambda b: setattr(b.pf.state, "round_num", None),
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True

    plain_bridge = _FakePacketBridge(core, with_pf_state=False)
    core._packet_bridge = plain_bridge
    plain_bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": True, "actions": [], "ready_clicked": False},
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True
    core._packet_bridge = bridge

    # 4) 人工暂停期间不能绕过暂停重置 _match_settled
    core._control_path.write_text(json.dumps({"paused": True}), encoding="utf-8")
    bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": True, "actions": ["准备就绪"], "ready_clicked": True, "round": 1},
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True
    core._control_path.write_text(json.dumps({"paused": False}), encoding="utf-8")

    # 期间未进入真实新回合：重复命中结算画面仍不重复计数
    core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": True},
        box=SETTLEMENT_BOX,
    )
    assert core._matches_finished == 1
    assert core._match_results == ["模拟完成"]

    # 真正进入第 2 局有效休整回合后才解除结算锁并允许第 2 局正常计分
    bridge.arm_rest_turn(round_num=1, strategy_id="band_bonus")
    core.execute_rest_turn(None, ctrl, {"brain": "rule", "strategy_id": "band_bonus"})
    assert core._match_settled is False
    ocr_text[0] = "模拟中断"
    core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": True},
        box=SETTLEMENT_BOX,
    )
    assert core._matches_finished == 2
    assert core._match_results == ["模拟完成", "模拟中断"]
    assert core._last_turn_round == 0
