"""棋盘干员换位破环（先挪空位再交换）回归测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.board_swap import select_next_board_reposition_move
from agent.main import StrongholdAgentController
from agent.packet_capture import PacketEvent, PacketIngestStatus, PacketSource
from agent.packet_fast import PacketFastController


def _run_pure_swap(
    pos: dict[Any, tuple[int, int]],
    targets: dict[Any, tuple[tuple[int, int], str]],
    legal_tiles: set[tuple[int, int]],
    *,
    occupied_extra: set[tuple[int, int]] | None = None,
    can_stand_fn=None,
    cur_dirs: dict[Any, str] | None = None,
    pinned_units: set[Any] | None = None,
    visual_blocks: set[tuple[int, int]] | None = None,
    allow_in_place_turn: bool = True,
    max_steps: int = 12,
) -> list[Any]:
    """用纯算法循环推演换位序列，并断言每一步目标格在落子时刻均合法且为空（或原地转向）。"""
    cur_pos = dict(pos)
    dirs = dict(cur_dirs or {u: "right" for u in pos})
    extra = set(occupied_extra or ())
    pinned = set(pinned_units or ())
    pending = {u for u, (t_cell, t_dir) in targets.items() if u in cur_pos and (cur_pos[u] != t_cell or dirs.get(u) != t_dir)}
    buffered: set[Any] = set()
    stand = can_stand_fn or (lambda _u, _c: True)
    steps: list[Any] = []

    for idx in range(max_steps):
        if not pending:
            break
        step = select_next_board_reposition_move(
            cur_pos,
            targets,
            pending,
            buffered,
            extra,
            legal_tiles,
            stand,
            cur_dirs=dirs,
            pinned_units=pinned,
            visual_blocks=visual_blocks,
            allow_in_place_turn=allow_in_place_turn,
            remaining_budget=max_steps - idx,
        )
        if step is None:
            break
        assert step.src_cell == cur_pos[step.unit_key]
        occupied_now = set(cur_pos.values()) | extra
        if step.dest_cell == step.src_cell:
            assert allow_in_place_turn
        else:
            assert step.dest_cell not in occupied_now, f"目标格 {step.dest_cell} 在第 {idx + 1} 步仍被占用"
        assert step.dest_cell in legal_tiles
        assert stand(step.unit_key, step.dest_cell)
        cur_pos[step.unit_key] = step.dest_cell
        dirs[step.unit_key] = step.dest_dir
        if step.is_final:
            pending.discard(step.unit_key)
            buffered.discard(step.unit_key)
        elif step.is_buffer:
            buffered.add(step.unit_key)
        steps.append(step)

    return steps


def test_pure_two_unit_swap_moves_active_blocker_to_buffer_first() -> None:
    """两人互换（A<->B）应先把挡住 A 目标格的 B 挪到空位，再 A->B、B->A 共 3 步完成。"""
    pos = {"A": (1, 1), "B": (2, 1)}
    targets = {"A": ((2, 1), "left"), "B": ((1, 1), "up")}
    legal = {(1, 1), (2, 1), (3, 1)}

    steps = _run_pure_swap(pos, targets, legal)

    assert len(steps) == 3
    # A 键序靠前，其目标格 (2,1) 被 B 占用，因此第 1 步先挪动挡位的 B 到空位 (3,1)
    assert steps[0].unit_key == "B" and steps[0].dest_cell == (3, 1) and steps[0].is_buffer and not steps[0].is_final
    assert steps[0].unblocked_for == "A"
    assert steps[1].unit_key == "A" and steps[1].dest_cell == (2, 1) and steps[1].dest_dir == "left" and steps[1].is_final
    assert steps[2].unit_key == "B" and steps[2].dest_cell == (1, 1) and steps[2].dest_dir == "up" and steps[2].is_final


def test_pure_three_unit_cycle_completes_in_four_steps() -> None:
    """三人环路（A->B->C->A）应通过一次让格共 4 步完成，每步均落空格。"""
    pos = {"A": (1, 1), "B": (2, 1), "C": (3, 1)}
    targets = {
        "A": ((2, 1), "right"),
        "B": ((3, 1), "down"),
        "C": ((1, 1), "left"),
    }
    legal = {(1, 1), (2, 1), (3, 1), (4, 1)}

    steps = _run_pure_swap(pos, targets, legal)

    assert len(steps) == 4
    assert steps[0].is_buffer and steps[0].dest_cell == (4, 1)
    final_pos = dict(pos)
    final_dirs = {u: "right" for u in pos}
    for s in steps:
        final_pos[s.unit_key] = s.dest_cell
        final_dirs[s.unit_key] = s.dest_dir
    assert {u: (final_pos[u], final_dirs[u]) for u in targets} == targets


def test_pure_melee_blocker_falls_back_to_ranged_buffer_and_respects_visual_blocks() -> None:
    """若挡位干员无法站到唯一空位（如近战遇高台空位），应回退挪动可站高台的待移动干员破环，且避开遮挡格。"""
    pos = {"M": (1, 1), "R": (2, 1)}
    targets = {"M": ((2, 1), "right"), "R": ((1, 1), "left")}
    legal = {(1, 1), (2, 1), (3, 1), (4, 1)}
    # (3,1) 被视觉遮挡不可作为中转格；(4,1) 是高台，仅 R 可站
    def _can_stand(unit_key: str, cell: tuple[int, int]) -> bool:
        if cell == (4, 1):
            return unit_key == "R"
        return True

    steps = _run_pure_swap(pos, targets, legal, can_stand_fn=_can_stand, visual_blocks={(3, 1)})
    assert len(steps) == 3
    assert steps[0].unit_key == "R" and steps[0].dest_cell == (4, 1) and steps[0].is_buffer
    assert all(s.dest_cell != (3, 1) for s in steps)


def test_pure_protects_summons_pinned_and_budget_guard() -> None:
    """召唤物/固定单位绝不被挪动；剩余预算不足 3 步时不发起破环中转；主池空时可回退至 legal - occupied。"""
    pos = {"A": (1, 1), "B": (2, 1)}
    targets = {"A": ((2, 1), "right"), "B": ((1, 1), "left")}
    legal = {(1, 1), (2, 1), (3, 1)}

    # 1) 预算 = 2 时禁止启动 3 步交换破环
    step_low_budget = select_next_board_reposition_move(
        pos, targets, {"A", "B"}, set(), set(), legal, lambda _u, _c: True, remaining_budget=2
    )
    assert step_low_budget is None

    # 2) 唯一空位被召唤物占着时无处让格
    step_summon_block = select_next_board_reposition_move(
        pos, targets, {"A", "B"}, set(), {(3, 1)}, legal, lambda _u, _c: True, remaining_budget=6
    )
    assert step_summon_block is None

    # 3) 非待移动的固定单位（pinned）挡位时不挪动
    step_pinned = select_next_board_reposition_move(
        {"A": (1, 1), "P": (2, 1)},
        {"A": ((2, 1), "right")},
        {"A"},
        set(),
        set(),
        legal,
        lambda _u, _c: True,
        pinned_units={"P"},
        remaining_budget=6,
    )
    assert step_pinned is None

    # 4) 主池（排除 destinations）为空但存在其他待移动干员目标格空着时，可兜底回退至 legal - occupied
    # C 在 (0,1) 想去 (3,1)（此刻空着但 C 不可站该格），A/B 互换 (1,1)<->(2,1)，主池为空但回退池含 (3,1)
    step_fallback = select_next_board_reposition_move(
        {"A": (1, 1), "B": (2, 1), "C": (0, 1)},
        {"A": ((2, 1), "right"), "B": ((1, 1), "left"), "C": ((3, 1), "up")},
        {"A", "B", "C"},
        set(),
        set(),
        {(0, 1), (1, 1), (2, 1), (3, 1)},
        lambda u, c: not (u == "C" and c == (3, 1)),
        remaining_budget=6,
    )
    assert step_fallback is not None and step_fallback.dest_cell == (3, 1) and step_fallback.is_buffer


def _make_fake_brain(legal_cells: set[tuple[int, int]], *, exact_plan: bool = False) -> Any:
    tiles = {cell: SimpleNamespace(deployable=True) for cell in legal_cells}
    return SimpleNamespace(
        brain_mode="astra" if exact_plan else "onnx",
        model_only=exact_plan,
        uses_astra_placement=(lambda: exact_plan),
        uses_nana_placement=(lambda: False),
        uses_model_facing=(lambda: exact_plan),
        env=SimpleNamespace(map_data=SimpleNamespace(tiles=tiles), catalog=SimpleNamespace(operators={})),
    )


def _make_planned_unit(name: str, col: int, row: int, facing: str, *, elite: bool = False) -> Any:
    return SimpleNamespace(unit=SimpleNamespace(name=name, elite=elite), col=col, row=row, facing=facing)


def test_main_boss_reposition_two_unit_swap_migrates_meta_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """main.py 首领前压：2 干员互换经空位共 3 步完成，每步目标为空且 elite/equips 完整迁移。"""
    ctrl = StrongholdAgentController()
    brain = _make_fake_brain({(1, 1), (2, 1), (3, 1)}, exact_plan=True)
    monkeypatch.setattr(ctrl, "_operator_tile_allowed", lambda _b, _n, c: c in {(1, 1), (2, 1), (3, 1)})

    ctrl.board_unit_records = {(1, 1): "银灰", (2, 1): "塞雷娅"}
    ctrl.occupied_board_cells = {(1, 1), (2, 1)}
    ctrl._set_board_unit_meta((1, 1), "银灰", elite=True, facing="right", equips=["谢拉格不融冰"], source="deploy")
    ctrl._set_board_unit_meta((2, 1), "塞雷娅", elite=False, facing="right", equips=["急救箱"], source="deploy")

    recorded: list[tuple[int, int, int, int, str]] = []

    class _Actor:
        def move_board_unit(self, fc: int, fr: int, tc: int, tr: int, *, shop_expanded: bool, unit_name: str = "") -> None:
            del shop_expanded
            assert (fc, fr) in ctrl.board_unit_records
            assert (tc, tr) not in ctrl.board_unit_records
            assert (tc, tr) not in ctrl.occupied_board_cells
            recorded.append((fc, fr, tc, tr, unit_name))

    planned = (
        _make_planned_unit("银灰", 2, 1, "left", elite=True),
        _make_planned_unit("塞雷娅", 1, 1, "up", elite=False),
    )
    moves, _ = ctrl._boss_reposition(_Actor(), brain, planned, shop_expanded=True, dry_run=True, max_moves=12)

    assert moves == 3
    assert len(recorded) == 3
    assert ctrl.board_unit_records == {(2, 1): "银灰", (1, 1): "塞雷娅"}
    assert ctrl.board_unit_meta[(2, 1)]["elite"] is True
    assert ctrl.board_unit_meta[(2, 1)]["equips"] == ["谢拉格不融冰"]
    assert ctrl.board_unit_meta[(2, 1)]["facing"] == "left"
    assert ctrl.board_unit_meta[(1, 1)]["elite"] is False
    assert ctrl.board_unit_meta[(1, 1)]["equips"] == ["急救箱"]
    assert ctrl.board_unit_meta[(1, 1)]["facing"] == "up"


def test_main_boss_reposition_three_unit_cycle_and_duplicate_elite_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    """main.py 首领前压：支持 3 干员环路（4 步）与同名普通/精锐互换（elite 不串格）。"""
    ctrl = StrongholdAgentController()
    legal = {(1, 1), (2, 1), (3, 1), (4, 1)}
    brain = _make_fake_brain(legal, exact_plan=True)
    monkeypatch.setattr(ctrl, "_operator_tile_allowed", lambda _b, _n, c: c in legal)

    # 1) 3 干员环路
    ctrl.board_unit_records = {(1, 1): "甲", (2, 1): "乙", (3, 1): "丙"}
    ctrl.occupied_board_cells = {(1, 1), (2, 1), (3, 1)}
    ctrl._set_board_unit_meta((1, 1), "甲", elite=True, facing="right")
    ctrl._set_board_unit_meta((2, 1), "乙", elite=False, facing="right")
    ctrl._set_board_unit_meta((3, 1), "丙", elite=True, facing="right")

    class _Actor:
        def __init__(self, target_ctrl: StrongholdAgentController) -> None:
            self.target_ctrl = target_ctrl
            self.calls: list[tuple[int, int, int, int, str]] = []

        def move_board_unit(self, fc: int, fr: int, tc: int, tr: int, *, shop_expanded: bool, unit_name: str = "") -> None:
            del shop_expanded
            assert (tc, tr) not in self.target_ctrl.occupied_board_cells
            self.calls.append((fc, fr, tc, tr, unit_name))

    actor = _Actor(ctrl)
    planned_cycle = (
        _make_planned_unit("甲", 2, 1, "right", elite=True),
        _make_planned_unit("乙", 3, 1, "down", elite=False),
        _make_planned_unit("丙", 1, 1, "left", elite=True),
    )
    moves, _ = ctrl._boss_reposition(actor, brain, planned_cycle, shop_expanded=True, dry_run=True, max_moves=12)
    assert moves == 4 and len(actor.calls) == 4
    assert ctrl.board_unit_records == {(2, 1): "甲", (3, 1): "乙", (1, 1): "丙"}

    # 2) 同名普通/精锐互换
    ctrl2 = StrongholdAgentController()
    monkeypatch.setattr(ctrl2, "_operator_tile_allowed", lambda _b, _n, c: c in legal)
    ctrl2.board_unit_records = {(1, 1): "陨星", (2, 1): "陨星"}
    ctrl2.occupied_board_cells = {(1, 1), (2, 1)}
    ctrl2._set_board_unit_meta((1, 1), "陨星", elite=False, facing="right", equips=["旧护甲"])
    ctrl2._set_board_unit_meta((2, 1), "陨星", elite=True, facing="right", equips=["重弩"])
    actor2 = _Actor(ctrl2)
    planned_dup = (
        _make_planned_unit("陨星", 1, 1, "left", elite=True),
        _make_planned_unit("陨星", 2, 1, "up", elite=False),
    )
    moves2, _ = ctrl2._boss_reposition(actor2, brain, planned_dup, shop_expanded=True, dry_run=True, max_moves=12)
    assert moves2 == 3 and len(actor2.calls) == 3
    assert ctrl2.board_unit_meta[(1, 1)]["elite"] is True
    assert ctrl2.board_unit_meta[(1, 1)]["equips"] == ["重弩"]
    assert ctrl2.board_unit_meta[(1, 1)]["facing"] == "left"
    assert ctrl2.board_unit_meta[(2, 1)]["elite"] is False
    assert ctrl2.board_unit_meta[(2, 1)]["equips"] == ["旧护甲"]
    assert ctrl2.board_unit_meta[(2, 1)]["facing"] == "up"


class _MemoryPacketSource(PacketSource):
    source_kind = "passive_sniffer"

    def __init__(self, initial: list[PacketEvent]) -> None:
        self._queue: list[PacketEvent] = list(initial)
        self._seq = max((e.seq for e in initial), default=0)
        self._state = "active_plaintext"

    def push_ack(self, action: str, **extra: Any) -> None:
        self._seq += 1
        payload: dict[str, Any] = {"action": action, "is_rest_phase": True}
        payload.update(extra)
        self._queue.append(PacketEvent(seq=self._seq, ts=float(self._seq), kind="action_ack", payload=payload))

    def push_event(self, kind: str, payload: dict[str, Any]) -> None:
        self._seq += 1
        self._queue.append(PacketEvent(seq=self._seq, ts=float(self._seq), kind=kind, payload=payload))

    def open(self) -> None:
        self._state = "listening"

    def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
        del timeout
        if not self._queue:
            return []
        out = list(self._queue)
        self._queue.clear()
        return out

    def close(self) -> None:
        pass

    def status(self) -> PacketIngestStatus:
        return PacketIngestStatus(
            state=self._state,
            source_kind=self.source_kind,
            packets_seen=self._seq,
            plaintext_events=self._seq,
        )

    def is_eof(self) -> bool:
        return False


def _make_packet_owner(tmp_path: Path) -> StrongholdAgentController:
    owner = StrongholdAgentController()
    owner._control_path = tmp_path / "control.json"
    owner._memory_snapshot_path = tmp_path / "memory.json"
    owner._write_manual_control({"paused": False, "pending_commands": []})
    return owner


def test_packet_fast_onnx_r14_boss_reposition_swaps_via_buffer_zero_ocr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓包快速模式：ONNX 模型在 R14 首领回合自动通过空位破环完成 2 干员互换，且零 OCR/零点查/零复核。"""
    ev_r14 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 14,
            "money": 0,
            "level": 5,
            "hp": 20,
            "map_id": "m01",
            "is_rest_phase": True,
            "roster_known": True,
            "units": [
                {"col": 1, "row": 1, "name": "银灰", "facing": "right", "elite": True},
                {"col": 2, "row": 1, "name": "塞雷娅", "facing": "right", "elite": False},
            ],
        },
    )
    src = _MemoryPacketSource([ev_r14])
    owner = _make_packet_owner(tmp_path)
    monkeypatch.setattr(owner, "_operator_tile_allowed", lambda _b, _n, c: c in {(1, 1), (2, 1), (3, 1)})

    class _FakeOnnxBrain:
        is_alphaark = False
        env = SimpleNamespace(
            map_data=SimpleNamespace(tiles={c: SimpleNamespace(deployable=True) for c in {(1, 1), (2, 1), (3, 1)}}),
            catalog=SimpleNamespace(operators={}),
        )

        def decide(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"action": 22, "label": "结束休整"}

        def plan_board_deployment(self, posture: str = "blue_turtle", **_kw: Any) -> tuple[Any, ...]:
            assert posture == "boss_push"
            return (
                _make_planned_unit("银灰", 2, 1, "left", elite=True),
                _make_planned_unit("塞雷娅", 1, 1, "up", elite=False),
            )

    recorded_moves: list[tuple[int, int, int, int, str, str]] = []
    pfc_holder: dict[str, PacketFastController] = {}

    class _BoardActor:
        def reposition_board_unit(
            self,
            fc: int,
            fr: int,
            tc: int,
            tr: int,
            facing: str,
            *,
            shop_expanded: bool,
            unit_name: str = "",
        ) -> None:
            del shop_expanded
            cur_board = dict(pfc_holder["pfc"].state.board_units)
            assert (fc, fr) in cur_board
            assert (tc, tr) not in cur_board
            meta = cur_board.pop((fc, fr))
            meta["facing"] = facing
            cur_board[(tc, tr)] = meta
            recorded_moves.append((fc, fr, tc, tr, facing, unit_name))
            src.push_ack("layout")
            # 同步最新棋盘态，模拟 s2c 回执后的权威增量
            src.push_event(
                "round_sync",
                {
                    "round": 14,
                    "money": 0,
                    "level": 5,
                    "hp": 20,
                    "map_id": "m01",
                    "is_rest_phase": True,
                    "roster_known": True,
                    "units": [
                        {"col": c, "row": r, "name": m["name"], "facing": m["facing"], "elite": m["elite"]}
                        for (c, r), m in sorted(cur_board.items())
                    ],
                },
            )

    pfc = PacketFastController(
        src,
        owner=owner,
        brain=_FakeOnnxBrain(),
        actor=_BoardActor(),
        ack_timeout_sec=0.3,
        poll_interval_sec=0.005,
    )
    pfc_holder["pfc"] = pfc
    # 消费初始 round_sync 并执行 R14 回合
    res = pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": False})

    assert res["ok"] is True
    assert len(recorded_moves) == 3, f"期望 3 步互换，实际={recorded_moves}"
    assert any(m[2] == 3 and m[3] == 1 for m in recorded_moves)
    assert pfc.state.board_units[(2, 1)]["name"] == "银灰"
    assert pfc.state.board_units[(2, 1)]["facing"] == "left"
    assert pfc.state.board_units[(1, 1)]["name"] == "塞雷娅"
    assert pfc.state.board_units[(1, 1)]["facing"] == "up"
    assert pfc.trace.ocr_calls == 0
    assert pfc.trace.confirm_view_clicks == 0
    assert pfc.trace.post_action_verify_calls == 0


def test_packet_fast_onnx_deploy_yields_occupying_unit_to_vacant_cell_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓包快速模式：部署备战区干员时若目标格被可挪动干员占据，应先将该干员挪到空位再部署。"""
    ev_r3 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 3,
            "money": 0,
            "level": 2,
            "hp": 25,
            "map_id": "m01",
            "is_rest_phase": True,
            "roster_known": True,
            "remaining_deploy": 1,
            "units": [
                {"col": 2, "row": 1, "name": "芬", "facing": "right", "elite": False},
            ],
            "bench": [
                {"slot": 9, "name": "银灰", "elite": False},
            ],
        },
    )
    src = _MemoryPacketSource([ev_r3])
    owner = _make_packet_owner(tmp_path)
    monkeypatch.setattr(owner, "_operator_tile_allowed", lambda _b, _n, c: c in {(2, 1), (3, 1)})

    class _FakeOnnxBrain:
        is_alphaark = False
        env = SimpleNamespace(
            map_data=SimpleNamespace(tiles={c: SimpleNamespace(deployable=True) for c in {(2, 1), (3, 1)}}),
            catalog=SimpleNamespace(operators={}),
        )

        def decide(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"action": 22, "label": "结束休整"}

        def plan_board_deployment(self, **_kw: Any) -> tuple[Any, ...]:
            # 银灰要占 (2,1)，芬应让到 (3,1)
            return (_make_planned_unit("银灰", 2, 1, "left", elite=False),)

    ops: list[tuple[Any, ...]] = []
    pfc_holder: dict[str, PacketFastController] = {}

    class _DeployYieldActor:
        def reposition_board_unit(
            self,
            fc: int,
            fr: int,
            tc: int,
            tr: int,
            facing: str,
            *,
            shop_expanded: bool,
            unit_name: str = "",
        ) -> None:
            del shop_expanded
            ops.append(("move", unit_name, (fc, fr), (tc, tr), facing))
            cur_board = dict(pfc_holder["pfc"].state.board_units)
            assert (tc, tr) not in cur_board
            meta = cur_board.pop((fc, fr))
            meta["facing"] = facing
            cur_board[(tc, tr)] = meta
            src.push_event(
                "round_sync",
                {
                    "round": 3,
                    "money": 0,
                    "level": 2,
                    "hp": 25,
                    "map_id": "m01",
                    "is_rest_phase": True,
                    "roster_known": True,
                    "remaining_deploy": 1,
                    "units": [
                        {"col": c, "row": r, "name": m["name"], "facing": m["facing"], "elite": m["elite"]}
                        for (c, r), m in sorted(cur_board.items())
                    ],
                    "bench": [{"slot": 9, "name": "银灰", "elite": False}],
                },
            )

        def deploy_from_bench(
            self,
            slot: int,
            col: int,
            row: int,
            facing: str,
            *,
            shop_expanded: bool,
            unit_name: str = "",
        ) -> None:
            del shop_expanded
            assert (col, row) not in pfc_holder["pfc"].state.board_units
            ops.append(("deploy", slot, unit_name, (col, row), facing))
            cur_board = dict(pfc_holder["pfc"].state.board_units)
            cur_board[(col, row)] = {"name": unit_name, "facing": facing, "elite": False}
            src.push_event(
                "round_sync",
                {
                    "round": 3,
                    "money": 0,
                    "level": 2,
                    "hp": 25,
                    "map_id": "m01",
                    "is_rest_phase": True,
                    "roster_known": True,
                    "remaining_deploy": 0,
                    "units": [
                        {"col": c, "row": r, "name": m["name"], "facing": m["facing"], "elite": m["elite"]}
                        for (c, r), m in sorted(cur_board.items())
                    ],
                    "bench": [],
                },
            )

    pfc = PacketFastController(
        src,
        owner=owner,
        brain=_FakeOnnxBrain(),
        actor=_DeployYieldActor(),
        ack_timeout_sec=0.3,
        poll_interval_sec=0.005,
    )
    pfc_holder["pfc"] = pfc
    res = pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": False})

    assert res["ok"] is True
    assert ops == [
        ("move", "芬", (2, 1), (3, 1), "right"),
        ("deploy", 9, "银灰", (2, 1), "left"),
    ]
    assert pfc.state.board_units[(2, 1)]["name"] == "银灰"
    assert pfc.state.board_units[(3, 1)]["name"] == "芬"
    assert pfc.trace.ocr_calls == 0
    assert pfc.trace.confirm_view_clicks == 0
    assert pfc.trace.post_action_verify_calls == 0


@pytest.mark.parametrize("n", [3, 4])
def test_pure_cycle_budget_boundary_n3_and_n4(n: int) -> None:
    """n=3,4 闭环在 remaining_budget=n 时不应破环留人于临时格，remaining_budget=n+1 时恰好收尾完成。"""
    pos = {i: (i, 0) for i in range(n)}
    targets = {i: (((i + 1) % n, 0), "up") for i in range(n)}
    legal = {(i, 0) for i in range(n + 1)}

    step_short = select_next_board_reposition_move(
        pos,
        targets,
        set(range(n)),
        set(),
        set(),
        legal,
        lambda _u, _c: True,
        remaining_budget=n,
    )
    assert step_short is None

    steps_short = _run_pure_swap(pos, targets, legal, max_steps=n)
    assert steps_short == []

    steps_ok = _run_pure_swap(pos, targets, legal, max_steps=n + 1)
    assert len(steps_ok) == n + 1
    assert steps_ok[0].is_buffer and not steps_ok[0].is_final and steps_ok[0].dest_cell == (n, 0)
    final_pos = dict(pos)
    final_dirs = {i: "right" for i in range(n)}
    for s in steps_ok:
        final_pos[s.unit_key] = s.dest_cell
        final_dirs[s.unit_key] = s.dest_dir
    assert {u: (final_pos[u], final_dirs[u]) for u in targets} == targets
    assert (n, 0) not in final_pos.values()


def test_pure_single_unit_disallowed_in_place_turn_budget_boundary() -> None:
    """n=1 且禁止原地转向时，剩 1 步不动，剩 2 步可通过移出再移回完成转向。"""
    pos = {0: (0, 0)}
    targets = {0: ((0, 0), "up")}
    legal = {(0, 0), (1, 0)}
    cur_dirs = {0: "right"}

    step_one = select_next_board_reposition_move(
        pos,
        targets,
        {0},
        set(),
        set(),
        legal,
        lambda _u, _c: True,
        cur_dirs=cur_dirs,
        allow_in_place_turn=False,
        remaining_budget=1,
    )
    assert step_one is None

    steps_two = _run_pure_swap(
        pos,
        targets,
        legal,
        cur_dirs=cur_dirs,
        allow_in_place_turn=False,
        max_steps=2,
    )
    assert len(steps_two) == 2
    assert steps_two[0].unit_key == 0 and steps_two[0].dest_cell == (1, 0)
    assert steps_two[0].is_buffer and not steps_two[0].is_final and steps_two[0].dest_dir == "right"
    assert steps_two[1].unit_key == 0 and steps_two[1].dest_cell == (0, 0)
    assert steps_two[1].is_final and not steps_two[1].is_buffer and steps_two[1].dest_dir == "up"


def test_pure_finite_budget_skips_unfinishable_cycle_and_completes_other_actions() -> None:
    """有限预算下跳过不够收尾的大环，仍允许同局可完成的小环、1-环转向或非待移动让格执行。"""
    # 1) 4-环（需 5 步）+ 2-环（需 3 步），预算 3：跳过 4-环，完整完成 2-环
    pos_a = {0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (4, 0), 5: (5, 0)}
    targets_a = {
        0: ((1, 0), "up"),
        1: ((2, 0), "up"),
        2: ((3, 0), "up"),
        3: ((0, 0), "up"),
        4: ((5, 0), "up"),
        5: ((4, 0), "up"),
    }
    legal_a = {(i, 0) for i in range(7)}
    steps_a = _run_pure_swap(pos_a, targets_a, legal_a, max_steps=3)
    assert len(steps_a) == 3
    assert {s.unit_key for s in steps_a} == {4, 5}
    final_pos_a = dict(pos_a)
    for s in steps_a:
        final_pos_a[s.unit_key] = s.dest_cell
    assert final_pos_a[4] == (5, 0) and final_pos_a[5] == (4, 0)
    assert {i: final_pos_a[i] for i in range(4)} == {i: (i, 0) for i in range(4)}

    # 2) 3-环（需 4 步）+ 禁止原地转向 1-环（需 2 步），预算 2：跳过 3-环，完成 1-环转向
    pos_b = {0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (3, 0)}
    targets_b = {
        0: ((1, 0), "up"),
        1: ((2, 0), "up"),
        2: ((0, 0), "up"),
        3: ((3, 0), "up"),
    }
    legal_b = {(i, 0) for i in range(5)}
    steps_b = _run_pure_swap(pos_b, targets_b, legal_b, allow_in_place_turn=False, max_steps=2)
    assert len(steps_b) == 2
    assert [s.unit_key for s in steps_b] == [3, 3]
    assert steps_b[0].dest_cell == (4, 0) and steps_b[1].dest_cell == (3, 0) and steps_b[1].dest_dir == "up"

    # 3) 3-环（需 4 步）+ 非待移动挡位让格（需 2 步），预算 3：跳过 3-环，完成非待移动让格并入位
    pos_c = {0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (3, 0), 9: (4, 0)}
    targets_c = {
        0: ((1, 0), "up"),
        1: ((2, 0), "up"),
        2: ((0, 0), "up"),
        3: ((4, 0), "up"),
    }
    legal_c = {(i, 0) for i in range(6)}
    steps_c = _run_pure_swap(pos_c, targets_c, legal_c, max_steps=3)
    assert len(steps_c) == 2
    assert steps_c[0].unit_key == 9 and steps_c[0].is_buffer and steps_c[0].is_final and steps_c[0].unblocked_for == 3
    assert steps_c[1].unit_key == 3 and steps_c[1].dest_cell == (4, 0) and steps_c[1].is_final

    # 4) 3-环 + 2-环共用单空位：预算 6 只完成高优先级 3-环不半途开 2-环；预算 7 全部完成
    pos_d = {0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (4, 0)}
    targets_d = {
        0: ((1, 0), "up"),
        1: ((2, 0), "up"),
        2: ((0, 0), "up"),
        3: ((4, 0), "up"),
        4: ((3, 0), "up"),
    }
    legal_d = {(i, 0) for i in range(6)}
    steps_d6 = _run_pure_swap(pos_d, targets_d, legal_d, max_steps=6)
    assert len(steps_d6) == 4
    assert {s.unit_key for s in steps_d6} == {0, 1, 2}

    steps_d7 = _run_pure_swap(pos_d, targets_d, legal_d, max_steps=7)
    assert len(steps_d7) == 7
    final_pos_d = dict(pos_d)
    for s in steps_d7:
        final_pos_d[s.unit_key] = s.dest_cell
    assert all(final_pos_d[u] == targets_d[u][0] for u in targets_d)
    assert (5, 0) not in final_pos_d.values()


def test_pure_multi_cycle_protects_buffered_closing_budget_and_never_redrags_buffer() -> None:
    """多环或中转收尾阶段不反复拖动临时格单位，也不允许其他动作抢占已中转单位的收尾预算。"""
    # 1) B 已在临时格 (4,0) 等 A->(1,0) 后回 (0,0)（共需 2 步），另有直达 Z->(6,0) 与 2-环 C<->D；
    # 剩 2 步时必须优先收尾 A->B，不能被 Z 抢走收尾预算
    pos_1 = {"A": (0, 0), "B": (4, 0), "C": (2, 0), "D": (3, 0), "Z": (5, 0)}
    targets_1 = {
        "A": ((1, 0), "up"),
        "B": ((0, 0), "up"),
        "C": ((3, 0), "up"),
        "D": ((2, 0), "up"),
        "Z": ((6, 0), "up"),
    }
    legal_1 = {(i, 0) for i in range(7)}
    step_1a = select_next_board_reposition_move(
        pos_1,
        targets_1,
        {"A", "B", "C", "D", "Z"},
        {"B"},
        set(),
        legal_1,
        lambda _u, _c: True,
        remaining_budget=2,
    )
    assert step_1a is not None and step_1a.unit_key == "A" and step_1a.dest_cell == (1, 0) and step_1a.is_final

    pos_1b = dict(pos_1)
    pos_1b["A"] = (1, 0)
    step_1b = select_next_board_reposition_move(
        pos_1b,
        targets_1,
        {"B", "C", "D", "Z"},
        {"B"},
        set(),
        legal_1,
        lambda _u, _c: True,
        remaining_budget=1,
    )
    assert step_1b is not None and step_1b.unit_key == "B" and step_1b.dest_cell == (0, 0) and step_1b.is_final

    # 2) B 在临时格 (4,0)，收尾链 B->A->E（E 为非待移动干员，收尾共需 3 步），另有 2-环 C<->D（需 3 步）；
    # 剩 3 步时 C<->D 不能抢占收尾预算，应先让 E 腾位收尾 A、B
    pos_2 = {"A": (0, 0), "B": (4, 0), "E": (1, 0), "C": (2, 0), "D": (3, 0)}
    targets_2 = {
        "A": ((1, 0), "up"),
        "B": ((0, 0), "up"),
        "C": ((3, 0), "up"),
        "D": ((2, 0), "up"),
    }
    legal_2 = {(i, 0) for i in range(6)}
    cur_pos = dict(pos_2)
    pending = {"A", "B", "C", "D"}
    buffered = {"B"}
    seq: list[tuple[Any, tuple[int, int], bool, bool]] = []
    for remain in (3, 2, 1):
        step = select_next_board_reposition_move(
            cur_pos,
            targets_2,
            pending,
            buffered,
            set(),
            legal_2,
            lambda _u, _c: True,
            remaining_budget=remain,
        )
        assert step is not None
        seq.append((step.unit_key, step.dest_cell, step.is_buffer, step.is_final))
        cur_pos[step.unit_key] = step.dest_cell
        if step.is_final:
            pending.discard(step.unit_key)
            buffered.discard(step.unit_key)
        elif step.is_buffer:
            buffered.add(step.unit_key)
    assert seq == [
        ("E", (5, 0), True, True),
        ("A", (1, 0), False, True),
        ("B", (0, 0), False, True),
    ]
    assert buffered == set()
    assert cur_pos["C"] == (2, 0) and cur_pos["D"] == (3, 0)

    # 3) B 已在临时格 (1,0) 且与 A 形成 2-环：预算不足 3 不动；预算 3 只能挪非中转的 A，绝不反复拖动 B
    pos_3 = {"A": (0, 0), "B": (1, 0)}
    targets_3 = {"A": ((1, 0), "up"), "B": ((0, 0), "up")}
    legal_3 = {(0, 0), (1, 0), (2, 0)}
    assert (
        select_next_board_reposition_move(
            pos_3, targets_3, {"A", "B"}, {"B"}, set(), legal_3, lambda _u, _c: True, remaining_budget=2
        )
        is None
    )
    step_3 = select_next_board_reposition_move(
        pos_3, targets_3, {"A", "B"}, {"B"}, set(), legal_3, lambda _u, _c: True, remaining_budget=3
    )
    assert step_3 is not None and step_3.unit_key == "A" and step_3.dest_cell == (2, 0) and step_3.is_buffer

    # 4) B 的收尾链需要让非待移动干员 E（共 3 步），另有直达干员 Z；剩 3 步时 Z 不得抢占 B 的收尾预算
    pos_4 = {"A": (0, 0), "B": (4, 0), "E": (1, 0), "Z": (2, 0)}
    targets_4 = {"A": ((1, 0), "up"), "B": ((0, 0), "up"), "Z": ((3, 0), "up")}
    legal_4 = {(i, 0) for i in range(6)}
    step_4 = select_next_board_reposition_move(
        pos_4,
        targets_4,
        {"A", "B", "Z"},
        {"B"},
        set(),
        legal_4,
        lambda _u, _c: True,
        remaining_budget=3,
    )
    assert step_4 is not None and step_4.unit_key == "E" and step_4.is_buffer and step_4.is_final

    # 5) 键序更小且同样挡住他人的直达干员 0（9->0->空）也不得抢占已中转干员 8（8->6->5->空，需 3 步）的收尾预算
    pos_5 = {0: (0, 1), 9: (1, 1), 5: (0, 0), 6: (1, 0), 8: (3, 0)}
    targets_5 = {
        0: ((2, 1), "up"),
        9: ((0, 1), "up"),
        5: ((2, 0), "up"),
        6: ((0, 0), "up"),
        8: ((1, 0), "up"),
    }
    legal_5 = {(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1)}
    cur_pos_5 = dict(pos_5)
    pending_5 = {0, 9, 5, 6, 8}
    buffered_5 = {8}
    order_5: list[int] = []
    for remain in (3, 2, 1):
        s5 = select_next_board_reposition_move(
            cur_pos_5,
            targets_5,
            pending_5,
            buffered_5,
            set(),
            legal_5,
            lambda _u, _c: True,
            remaining_budget=remain,
        )
        assert s5 is not None
        order_5.append(s5.unit_key)
        cur_pos_5[s5.unit_key] = s5.dest_cell
        if s5.is_final:
            pending_5.discard(s5.unit_key)
            buffered_5.discard(s5.unit_key)
    assert order_5 == [5, 6, 8]
    assert buffered_5 == set()


def test_pure_chain_to_non_pending_blocker_yields_tail_and_blocks_dead_chain() -> None:
    """非闭环链 A->B->nb 应直接让尾端非待移动干员 nb 腾位（3 步零中转）；尾端锁死时不把 B 白挪去临时格。"""
    pos = {"A": (0, 0), "B": (1, 0), "nb": (2, 0)}
    targets = {"A": ((1, 0), "up"), "B": ((2, 0), "up")}
    legal = {(0, 0), (1, 0), (2, 0), (3, 0)}

    steps = _run_pure_swap(pos, targets, legal, max_steps=3)
    assert len(steps) == 3
    assert steps[0].unit_key == "nb" and steps[0].dest_cell == (3, 0) and steps[0].is_final and steps[0].is_buffer
    assert steps[1].unit_key == "B" and steps[1].dest_cell == (2, 0) and steps[1].is_final
    assert steps[2].unit_key == "A" and steps[2].dest_cell == (1, 0) and steps[2].is_final

    # nb 被锁定时，A->B->nb 无法闭环完成，不应把 B 拖到临时格后悬空
    assert (
        select_next_board_reposition_move(
            pos,
            targets,
            {"A", "B"},
            set(),
            set(),
            legal,
            lambda _u, _c: True,
            pinned_units={"nb"},
            remaining_budget=6,
        )
        is None
    )


def test_pure_invalid_target_outside_legal_tiles_rejected_and_empty_legal_fallback_preserved() -> None:
    """legal_tiles 非空时拒绝集合外无效目标（如 (8,8)）且不触发无谓让格；无地形表（空集合）仍保留直达兜底。"""
    legal = {(0, 0), (1, 0), (2, 0)}

    # 1) legal_tiles 非空 + can_stand_fn 宽松时，直接移动阶段拒绝 (8,8)
    step_oob = select_next_board_reposition_move(
        {"A": (0, 0)},
        {"A": ((8, 8), "up")},
        {"A"},
        set(),
        set(),
        legal,
        lambda _u, _c: True,
        remaining_budget=4,
    )
    assert step_oob is None

    # 2) 同局存在无效目标 (8,8) 与有效目标 (1,0) 时，只执行有效目标
    step_mixed = select_next_board_reposition_move(
        {"A": (0, 0), "B": (2, 0)},
        {"A": ((8, 8), "up"), "B": ((1, 0), "up")},
        {"A", "B"},
        set(),
        set(),
        legal,
        lambda _u, _c: True,
        remaining_budget=4,
    )
    assert step_mixed is not None and step_mixed.unit_key == "B" and step_mixed.dest_cell == (1, 0)

    # 3) 无效目标被其他干员占据时，不触发无谓让格（含集合外目标与 can_stand_fn=False 目标）
    step_oob_yield = select_next_board_reposition_move(
        {"A": (0, 0), "C": (8, 8)},
        {"A": ((8, 8), "up")},
        {"A"},
        set(),
        set(),
        legal,
        lambda _u, _c: True,
        remaining_budget=4,
    )
    assert step_oob_yield is None

    step_unstandable_yield = select_next_board_reposition_move(
        {"A": (0, 0), "C": (1, 0)},
        {"A": ((1, 0), "up")},
        {"A"},
        set(),
        set(),
        legal,
        lambda u, c: not (u == "A" and c == (1, 0)),
        remaining_budget=4,
    )
    assert step_unstandable_yield is None

    # 4) 原地目标在集合外时，无论是否允许原地转向均不触发动作
    for allow_in_place in (True, False):
        assert (
            select_next_board_reposition_move(
                {"A": (8, 8)},
                {"A": ((8, 8), "up")},
                {"A"},
                set(),
                set(),
                legal,
                lambda _u, _c: True,
                allow_in_place_turn=allow_in_place,
                remaining_budget=4,
            )
            is None
        )

    # 5) 兼容调用方无地形表（legal_tiles 为空集合）：直达移动仍遵循 can_stand_fn 正常兜底
    step_empty_legal = select_next_board_reposition_move(
        {"A": (0, 0)},
        {"A": ((1, 0), "up")},
        {"A"},
        set(),
        set(),
        set(),
        lambda _u, _c: True,
        remaining_budget=4,
    )
    assert step_empty_legal is not None and step_empty_legal.unit_key == "A" and step_empty_legal.dest_cell == (1, 0)

    step_empty_legal_blocked = select_next_board_reposition_move(
        {"A": (0, 0)},
        {"A": ((1, 0), "up")},
        {"A"},
        set(),
        set(),
        set(),
        lambda _u, _c: False,
        remaining_budget=4,
    )
    assert step_empty_legal_blocked is None
