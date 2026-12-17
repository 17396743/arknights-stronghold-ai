"""
===============================================================================
工作台 V7/V8 模型自主朝向（FacingPolicy sidecar）接入离线单元测试
===============================================================================
全部使用本地 mock/fake ONNX 会话与 fake FacingPolicy，无需真实权重或实机。
覆盖：
  1. 单一 V7/V8 主模型 + 同名 .facing.npz 自动加载与 FacingPolicy.load(sidecar, base_path=...) 接口契约；
  2. 缺 sidecar 零行为改动；绝不误把 .npz 当作 ONNX 主模型；
  3. 防污染隔离：加载失败、换模型、切 V6、pivot、纯规则（rule/astra/nana）、丢 session；
  4. 普通波 / 前瞻后 / boss_push（含公开预测首领格与已识别游走首领）均严格仅调用一次 orient；
  5. locked_board / live_meta / last_placement 保护：优先保留已有真实已知朝向且不污染未启用朝向策略的旧模型；
  6. 自定义预设（lock_positions=True/False、与实机同格冲突）、未知占位、非法锁格、同名多卡（相同干员）；
  7. orient 抛异常与各类非法返回值的安全回退、告警不吞没、预测信息与影子环境状态完整恢复、fork_for_preview 共享。
"""

from __future__ import annotations

import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
RL_DIR = WORKSPACE / "stronghold_rl_ai"
for _p in (str(ROOT), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import onnx_brain as brain_module
from agent.onnx_brain import OnnxStrongholdBrain
from combat_sim import (
    FACINGS,
    PlacedUnit,
    TacticalPlacer,
    WavePreview,
    can_place_unit_on_tile,
    compute_attack_cells,
)
from env import (
    ACT_PLACE_START,
    BOARD_TILE_COUNT,
    NUM_ACTIONS,
    OBS_DIM,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    V8_NUM_ACTIONS,
    V8_OBS_DIM,
    UnitInst,
)


class _FakeInput:
    def __init__(self, shape: list[Any]) -> None:
        self.shape = shape


class _FakeOnnxSession:
    """可控维度与行为的假 ONNX 推理会话。"""

    def __init__(
        self,
        obs_dim: int = V8_OBS_DIM,
        num_actions: int = V8_NUM_ACTIONS,
        *,
        fail_on_run: bool = False,
        fail_after_calls: int | None = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.fail_on_run = fail_on_run
        self.fail_after_calls = fail_after_calls
        self.run_calls = 0

    def get_inputs(self) -> list[_FakeInput]:
        return [
            _FakeInput(["batch", self.obs_dim]),
            _FakeInput(["batch", self.num_actions]),
        ]

    def run(self, _outputs: Any, inputs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        self.run_calls += 1
        if self.fail_on_run or (self.fail_after_calls is not None and self.run_calls > self.fail_after_calls):
            raise RuntimeError("fake ort session failed")
        mask = np.asarray(inputs["action_mask"], dtype=np.bool_)
        n_act = mask.shape[1]
        logits = np.full((1, n_act), -10.0, dtype=np.float32)
        legal = np.flatnonzero(mask[0])
        if len(legal) > 0:
            # 对落格动作挑选第一个合法格，保证行为完全确定性
            tile_legal = [a for a in legal if ACT_PLACE_START <= a < ACT_PLACE_START + BOARD_TILE_COUNT]
            pick = tile_legal[0] if tile_legal else int(legal[0])
            logits[0, pick] = 5.0
        return logits, np.array([0.5], dtype=np.float32)


def _rotate_facing(facing: str) -> str:
    idx = FACINGS.index(facing)
    return FACINGS[(idx + 1) % len(FACINGS)]


def _rebuild_with_facing(p: PlacedUnit, facing: str) -> PlacedUnit:
    atk = compute_attack_cells(p.col, p.row, p.unit.range_offsets, facing)
    sk = (
        compute_attack_cells(p.col, p.row, p.unit.skill_range_offsets, facing)
        if p.unit.skill_range_offsets
        else atk
    )
    return PlacedUnit(
        unit=p.unit,
        col=p.col,
        row=p.row,
        facing=facing,
        is_high=p.is_high,
        attack_cells=atk,
        is_sealed_ground=p.is_sealed_ground,
        special_terrain=p.special_terrain,
        skill_attack_cells=sk,
    )


class _RecordingFacingPolicy:
    """记录每次 orient 调用参数并按规则旋转未锁定单位的假自主朝向策略。"""

    def __init__(
        self,
        *,
        tag: str = "default",
        target_facing: str | None = None,
        handler: Any = None,
        minimal_replace_only: bool = False,
    ) -> None:
        self.tag = tag
        self.target_facing = target_facing
        self.handler = handler
        self.minimal_replace_only = minimal_replace_only
        self.calls: list[dict[str, Any]] = []

    def orient(
        self,
        map_data: Any,
        placed: tuple[PlacedUnit, ...],
        *,
        round_num: int,
        has_flying: bool,
        locked_cells: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
    ) -> tuple[PlacedUnit, ...]:
        self.calls.append(
            {
                "map_data": map_data,
                "leader_cells": frozenset(getattr(map_data, "leader_cells", frozenset())),
                "placed": tuple(placed),
                "round_num": round_num,
                "has_flying": has_flying,
                "locked_cells": frozenset(locked_cells),
            }
        )
        if self.handler is not None:
            return self.handler(map_data, placed, round_num=round_num, has_flying=has_flying, locked_cells=locked_cells)
        out: list[PlacedUnit] = []
        for p in placed:
            if (p.col, p.row) in locked_cells:
                out.append(p)
                continue
            new_f = self.target_facing if self.target_facing is not None else _rotate_facing(p.facing)
            if self.minimal_replace_only:
                out.append(replace(p, facing=new_f))
            else:
                out.append(_rebuild_with_facing(p, new_f))
        return tuple(out)


def _install_fake_ort(monkeypatch: pytest.MonkeyPatch, factory: Any) -> list[str]:
    """注入假 onnxruntime 模块并记录传入 InferenceSession 的路径。"""
    seen_paths: list[str] = []

    def _make_session(path_or_bytes: Any, providers: Any = None) -> Any:
        seen_paths.append(str(path_or_bytes) if isinstance(path_or_bytes, (str, Path)) else "<bytes>")
        return factory(path_or_bytes)

    fake_ort = types.SimpleNamespace(InferenceSession=_make_session)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    return seen_paths


def _setup_board(
    brain: OnnxStrongholdBrain,
    names: tuple[str, ...] = ("凯瑟琳", "慕斯", "澄闪"),
    *,
    map_id: str = "m05",
    round_num: int = 6,
    elites: tuple[bool, ...] | None = None,
) -> None:
    env = brain.env
    env.map_data = env.catalog.maps[map_id]
    env.round_num = round_num
    brain._refresh_wave_preview(round_num)
    flags = elites if elites is not None else tuple(False for _ in names)
    env.board = [UnitInst(env.catalog.operators[n], elite=e) for n, e in zip(names, flags)]
    env.bench = []
    brain._override_locked_fields.update(("board", "bench"))


def _make_v8_brain_with_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    policy: _RecordingFacingPolicy | None = None,
    obs_dim: int = V8_OBS_DIM,
    num_actions: int = V8_NUM_ACTIONS,
    model_name: str = "generalist_v8.4_solo.onnx",
    create_sidecar: bool = True,
    fail_on_run: bool = False,
) -> tuple[OnnxStrongholdBrain, _RecordingFacingPolicy, list[tuple[Path, Path]]]:
    model_path = tmp_path / model_name
    model_path.write_bytes(b"fake-onnx")
    if create_sidecar:
        model_path.with_suffix(".facing.npz").write_bytes(b"fake-npz")

    pol = policy or _RecordingFacingPolicy()
    load_calls: list[tuple[Path, Path]] = []

    class _FakeFacingPolicyCls:
        @classmethod
        def load(cls, sidecar_path: Path, *, base_path: Path) -> Any:
            load_calls.append((sidecar_path, base_path))
            return pol

    _install_fake_ort(
        monkeypatch,
        lambda _p: _FakeOnnxSession(obs_dim=obs_dim, num_actions=num_actions, fail_on_run=fail_on_run),
    )
    monkeypatch.setattr(brain_module, "FacingPolicy", _FakeFacingPolicyCls)
    brain = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=model_path)
    return brain, pol, load_calls


# =============================================================================
# 1. 加载、后缀解析、缺失无改动、拒载 .npz 与防污染生命周期测试
# =============================================================================


@pytest.mark.parametrize(
    "obs_dim,num_actions,model_name",
    [
        (V7_OBS_DIM, V7_NUM_ACTIONS, "generalist_v7_2801.onnx"),
        (V8_OBS_DIM, V8_NUM_ACTIONS, "generalist_v8.4_champ.onnx"),
    ],
)
def test_auto_loads_sidecar_for_single_v7_and_v8_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, obs_dim: int, num_actions: int, model_name: str
) -> None:
    brain, pol, load_calls = _make_v8_brain_with_policy(
        monkeypatch, tmp_path, obs_dim=obs_dim, num_actions=num_actions, model_name=model_name, create_sidecar=True
    )
    expected_base = tmp_path / model_name
    expected_sidecar = expected_base.with_suffix(".facing.npz")
    assert brain.session is not None
    assert brain.is_v7_tile_model
    assert brain.uses_model_facing()
    assert load_calls == [(expected_sidecar, expected_base)]
    assert "自主朝向" in brain.active_engine_name
    assert brain._facing_policy is pol


def test_dynamic_import_from_sys_modules_when_module_global_is_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_path = tmp_path / "solo_v8.onnx"
    model_path.write_bytes(b"fake-onnx")
    sidecar_path = model_path.with_suffix(".facing.npz")
    sidecar_path.write_bytes(b"fake-npz")
    pol = _RecordingFacingPolicy(tag="dynamic")
    seen: list[tuple[Path, Path]] = []

    class _DynFacingPolicy:
        @classmethod
        def load(cls, sp: Path, *, base_path: Path) -> Any:
            seen.append((sp, base_path))
            return pol

    _install_fake_ort(monkeypatch, lambda _p: _FakeOnnxSession(V8_OBS_DIM, V8_NUM_ACTIONS))
    monkeypatch.setattr(brain_module, "FacingPolicy", None)
    monkeypatch.setitem(sys.modules, "facing_policy", types.SimpleNamespace(FacingPolicy=_DynFacingPolicy))

    brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=model_path)
    assert brain.uses_model_facing()
    assert brain._facing_policy is pol
    assert seen == [(sidecar_path, model_path)]


def test_missing_sidecar_is_zero_behavior_change(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    brain, pol, load_calls = _make_v8_brain_with_policy(monkeypatch, tmp_path, create_sidecar=False)
    assert brain.session is not None
    assert brain.is_v7_tile_model
    assert not brain.uses_model_facing()
    assert load_calls == []
    assert "自主朝向" not in brain.active_engine_name

    _setup_board(brain)
    plan = brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(plan) == 3
    assert pol.calls == []
    assert not brain.last_facing_note
    assert not brain.last_lookahead_note


def test_rejects_npz_as_main_model_and_clears_previous_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    npz_path = tmp_path / "solo_v8.facing.npz"
    npz_path.write_bytes(b"fake-npz")
    ort_calls = _install_fake_ort(monkeypatch, lambda _p: _FakeOnnxSession())

    # 1) 直接以 .npz 构造大脑：绝不调用 ort.InferenceSession
    brain_direct = OnnxStrongholdBrain(brain_mode="onnx", model_path=npz_path)
    assert brain_direct.session is None
    assert not brain_direct.is_v7_tile_model
    assert not brain_direct.uses_model_facing()
    assert ort_calls == []
    assert ".npz" in capsys.readouterr().out

    # 2) 已加载主模型 + sidecar 后误传 .npz 给 _try_load_onnx：拒绝并清空旧 session 与朝向策略
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, create_sidecar=True)
    assert brain.uses_model_facing()
    brain._try_load_onnx(npz_path)
    assert brain.session is None
    assert brain.model_loaded_path is None
    assert not brain.is_v7_tile_model
    assert not brain.uses_model_facing()
    assert brain._facing_policy is None
    _setup_board(brain)
    brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert pol.calls == []


def test_sidecar_load_error_keeps_main_onnx_and_clears_stale_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    brain, pol_a, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, model_name="a_v8.onnx", create_sidecar=True)
    assert brain.uses_model_facing()

    model_b = tmp_path / "b_v8.onnx"
    model_b.write_bytes(b"fake-onnx-b")
    model_b.with_suffix(".facing.npz").write_bytes(b"bad-hash-npz")

    class _FailingFacingPolicy:
        @classmethod
        def load(cls, sidecar_path: Path, *, base_path: Path) -> Any:
            raise ValueError(f"sha256 mismatch for {base_path.name}")

    monkeypatch.setattr(brain_module, "FacingPolicy", _FailingFacingPolicy)
    brain._try_load_onnx(model_b)

    out = capsys.readouterr().out
    assert "加载自主朝向模型失败" in out
    assert "sha256 mismatch" in out
    assert brain.session is not None
    assert brain.model_loaded_path == model_b
    assert brain.is_v7_tile_model
    assert not brain.uses_model_facing()
    assert brain._facing_policy is None
    assert "sha256 mismatch" in brain.facing_policy_error

    _setup_board(brain)
    brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert pol_a.calls == []


def test_model_switch_matrix_v8_to_no_sidecar_v6_missing_corrupt_and_another_v8(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    m_a = tmp_path / "a_v8.onnx"
    m_b_no_sc = tmp_path / "b_v8.onnx"
    m_v6 = tmp_path / "legacy_v6.onnx"
    m_c = tmp_path / "c_v8.onnx"
    m_corrupt = tmp_path / "corrupt.onnx"
    for p in (m_a, m_b_no_sc, m_v6, m_c):
        p.write_bytes(b"fake")
    m_corrupt.write_bytes(b"corrupt-onnx-bytes")
    m_a.with_suffix(".facing.npz").write_bytes(b"sc-a")
    m_v6.with_suffix(".facing.npz").write_bytes(b"sc-v6-should-be-ignored")
    m_c.with_suffix(".facing.npz").write_bytes(b"sc-c")

    pol_a = _RecordingFacingPolicy(tag="A", target_facing="left")
    pol_c = _RecordingFacingPolicy(tag="C", target_facing="up")
    load_log: list[str] = []

    class _DispatchFacingPolicy:
        @classmethod
        def load(cls, sidecar_path: Path, *, base_path: Path) -> Any:
            load_log.append(base_path.name)
            if base_path.name == "a_v8.onnx":
                return pol_a
            if base_path.name == "c_v8.onnx":
                return pol_c
            raise AssertionError(f"unexpected load for {base_path.name}")

    def _ort_factory(path_or_bytes: Any) -> Any:
        if isinstance(path_or_bytes, (bytes, bytearray)) and b"corrupt" in path_or_bytes:
            raise RuntimeError("corrupt onnx bytes")
        s = str(path_or_bytes)
        if "corrupt.onnx" in s:
            raise RuntimeError("corrupt onnx")
        if "legacy_v6.onnx" in s:
            return _FakeOnnxSession(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS)
        return _FakeOnnxSession(obs_dim=V8_OBS_DIM, num_actions=V8_NUM_ACTIONS)

    _install_fake_ort(monkeypatch, _ort_factory)
    monkeypatch.setattr(brain_module, "FacingPolicy", _DispatchFacingPolicy)

    # A (V8 + sidecar)
    brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=m_a)
    assert brain.uses_model_facing() and brain._facing_policy is pol_a

    # -> B (V8 无 sidecar)：必须清空 A 的朝向策略
    brain._try_load_onnx(m_b_no_sc)
    assert brain.session is not None and brain.is_v7_tile_model
    assert not brain.uses_model_facing() and brain._facing_policy is None

    # -> C (另一个 V8 + 新 sidecar)：切换为 C 的朝向策略
    brain._try_load_onnx(m_c)
    assert brain.uses_model_facing() and brain._facing_policy is pol_c

    # -> V6（即使同名存在 .facing.npz）：绝不加载 sidecar，且清空 C
    brain._try_load_onnx(m_v6)
    assert brain.session is not None and not brain.is_v7_tile_model
    assert not brain.uses_model_facing() and brain._facing_policy is None
    assert "legacy_v6.onnx" not in load_log

    # -> C 再次恢复 -> 切到损坏 ONNX：全部清零
    brain._try_load_onnx(m_c)
    assert brain.uses_model_facing()
    brain._try_load_onnx(m_corrupt)
    assert brain.session is None and not brain.is_v7_tile_model and not brain.uses_model_facing()

    # -> C 再次恢复 -> 切到缺失路径：全部清零
    brain._try_load_onnx(m_c)
    assert brain.uses_model_facing()
    brain._try_load_onnx(tmp_path / "does_not_exist.onnx")
    assert brain.session is None and not brain.is_v7_tile_model and not brain.uses_model_facing()


@pytest.mark.parametrize("mode", ["rule", "astra", "nana", "teacher"])
def test_pure_rule_modes_never_load_or_invoke_facing_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    model_path = tmp_path / "solo_v8.onnx"
    model_path.write_bytes(b"fake-onnx")
    model_path.with_suffix(".facing.npz").write_bytes(b"fake-npz")

    class _ForbidFacingPolicy:
        @classmethod
        def load(cls, sidecar_path: Path, *, base_path: Path) -> Any:
            raise AssertionError("纯规则模式绝不应加载 FacingPolicy")

    _install_fake_ort(monkeypatch, lambda _p: _FakeOnnxSession())
    monkeypatch.setattr(brain_module, "FacingPolicy", _ForbidFacingPolicy)

    brain = OnnxStrongholdBrain(brain_mode=mode, model_path=model_path)
    assert brain.session is None
    assert not brain.uses_model_facing()
    _setup_board(brain)
    plan = brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(plan) == 3


def test_pivot_mode_never_loads_or_uses_facing_sidecar(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    ursus_onnx = models_dir / "ursus_v7_grid.onnx"
    ursus_onnx.write_bytes(b"fake-ursus-v7")
    ursus_onnx.with_suffix(".facing.npz").write_bytes(b"sidecar-must-not-activate-in-pivot")

    class _ForbidFacingPolicy:
        @classmethod
        def load(cls, sidecar_path: Path, *, base_path: Path) -> Any:
            raise AssertionError("pivot 模式绝不应自动启用 FacingPolicy")

    _install_fake_ort(monkeypatch, lambda _p: _FakeOnnxSession(V7_OBS_DIM, V7_NUM_ACTIONS))
    monkeypatch.setattr(brain_module, "FacingPolicy", _ForbidFacingPolicy)
    monkeypatch.setattr(brain_module, "FACTION_TO_SOLO_ONNX", {"乌萨斯": "models/ursus_v7_grid.onnx"})

    brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=models_dir / "pivot_solo")
    assert brain.pivot_mode == "solo"
    assert not brain.uses_model_facing()

    loaded = brain._load_pivot_faction_session("乌萨斯")
    assert loaded is True
    assert brain.session is not None and brain.is_v7_tile_model
    assert not brain.uses_model_facing()
    assert brain._facing_policy is None

    _setup_board(brain)
    plan = brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(plan) == 3
    assert not brain.last_facing_note


def test_session_loss_disables_model_facing_immediately(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1) V7 逐格推理中 session.run 抛出异常 -> 自动清 session 与 _facing_policy，绝不调用 orient
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, fail_on_run=True)
    assert brain.uses_model_facing()
    _setup_board(brain)
    plan = brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(plan) == 3
    assert brain.session is None
    assert not brain.is_v7_tile_model
    assert not brain.uses_model_facing()
    assert brain._facing_policy is None
    assert pol.calls == []

    # 2) 手动丢失 session（如外部置空）-> uses_model_facing() 立即为 False，绝不调用 orient
    brain2, pol2, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path)
    _setup_board(brain2)
    brain2.session = None
    assert not brain2.uses_model_facing()
    plan2 = brain2.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(plan2) == 3
    assert pol2.calls == []

    # 3) predict_action 与 predict_opening_strategy 遇到 ORT 异常丢 session 时，同步清除 _facing_policy
    brain3, pol3, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, fail_on_run=True)
    assert brain3.uses_model_facing()
    brain3.predict_action()
    assert brain3.session is None and brain3._facing_policy is None and not brain3.uses_model_facing()
    _setup_board(brain3)
    brain3.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert pol3.calls == []

    brain4, pol4, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, fail_on_run=True)
    assert brain4.uses_model_facing()
    brain4.predict_opening_strategy(["band_amiya", "band_bonus"])
    assert brain4.session is None and brain4._facing_policy is None and not brain4.uses_model_facing()
    _setup_board(brain4)
    brain4.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert pol4.calls == []


def test_missing_facing_policy_module_degrades_gracefully_with_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_path = tmp_path / "solo_v8.onnx"
    model_path.write_bytes(b"fake-onnx")
    model_path.with_suffix(".facing.npz").write_bytes(b"fake-npz")

    _install_fake_ort(monkeypatch, lambda _p: _FakeOnnxSession(V8_OBS_DIM, V8_NUM_ACTIONS))
    monkeypatch.setattr(brain_module, "FacingPolicy", None)
    monkeypatch.setitem(sys.modules, "facing_policy", None)

    brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=model_path)
    assert brain.session is not None and brain.is_v7_tile_model
    assert not brain.uses_model_facing()
    assert brain.facing_policy_error
    assert "加载自主朝向模型失败" in capsys.readouterr().out


# =============================================================================
# 2. 普通波、前瞻后顺序、boss_push、公开预测信息与状态恢复测试
# =============================================================================


def test_model_facing_does_not_read_a_stale_wave(monkeypatch, tmp_path):
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path)
    _setup_board(brain, map_id="m05", round_num=7)
    _, expected = brain.env.catalog.waves.forecast_wave(7, None)
    brain._preview_round = 6
    brain.env.current_preview = replace(expected, has_flying=not expected.has_flying)
    brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert pol.calls[0]["has_flying"] == expected.has_flying


def test_normal_wave_calls_orient_once_and_updates_attack_cells(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pol = _RecordingFacingPolicy(minimal_replace_only=True)
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, map_id="m05", round_num=7)
    brain.env.current_preview = replace(brain.env.current_preview, has_flying=True)
    orig_board, orig_bench, orig_map = brain.env.board, brain.env.bench, brain.env.map_data

    plan = brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(pol.calls) == 1
    call = pol.calls[0]
    assert call["round_num"] == 7
    assert call["has_flying"] is True
    assert call["locked_cells"] == frozenset()
    assert call["map_data"] is orig_map
    assert len(plan) == 3
    for old_p, new_p in zip(call["placed"], plan):
        assert (new_p.col, new_p.row) == (old_p.col, old_p.row)
        assert new_p.unit == old_p.unit
        assert new_p.facing == _rotate_facing(old_p.facing)
        expected_atk = compute_attack_cells(new_p.col, new_p.row, new_p.unit.range_offsets, new_p.facing)
        assert new_p.attack_cells == expected_atk
    assert "模型自主朝向" in brain.last_facing_note
    assert brain.env.board is orig_board and brain.env.bench is orig_bench and brain.env.map_data is orig_map


def test_orient_runs_exactly_once_after_lookahead_refinement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []

    def _orient_handler(map_data: Any, placed: tuple[PlacedUnit, ...], **kw: Any) -> tuple[PlacedUnit, ...]:
        events.append("orient")
        return tuple(_rebuild_with_facing(p, "left") if (p.col, p.row) not in kw["locked_cells"] else p for p in placed)

    pol = _RecordingFacingPolicy(handler=_orient_handler)
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, names=("慕斯", "凯瑟琳", "水灯心", "白铁"), map_id="m05", round_num=14)

    lookahead_seen: list[tuple[PlacedUnit, ...]] = []

    def _fake_search(map_data: Any, units: Any, spawns: Any, **kwargs: Any) -> Any:
        events.append("lookahead")
        seed = kwargs["seed_placement"].placed
        # 构造一个合法的改进方案：交换前两位可互换近战或反转首位朝向
        improved = (_rebuild_with_facing(seed[0], "down"), *seed[1:])
        lookahead_seen.append(improved)
        meta = {"improved": True, "cleared": True, "evals_used": 2, "hp_damage": 0, "dmg_ratio": 1.0}
        return TacticalPlacer.summarize_placements(map_data, improved), meta

    monkeypatch.setattr(brain_module, "search_lookahead_placement", _fake_search)
    plan = brain.plan_board_deployment("boss_push", enable_lookahead=True, lookahead_trials=4)

    assert events == ["lookahead", "orient"]
    assert len(pol.calls) == 1
    assert pol.calls[0]["placed"] == lookahead_seen[0]
    assert all(p.facing == "left" for p in plan)
    assert "前瞻摆位优化" in brain.last_lookahead_note
    assert "模型自主朝向" in brain.last_lookahead_note


@pytest.mark.parametrize("round_num", [14, 15])
def test_boss_push_uses_public_forecast_map_and_restores_original_map(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, round_num: int
) -> None:
    pol = _RecordingFacingPolicy(target_facing="left")
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, names=("慕斯", "凯瑟琳", "水灯心", "白铁"), map_id="m01", round_num=round_num)
    base_map = brain.env.map_data
    expected_map = base_map.for_wave(brain.env.catalog.waves.forecast_wave(round_num, None)[0])
    assert expected_map.leader_cells and not base_map.leader_cells

    plan = brain.plan_board_deployment("boss_push", enable_lookahead=False)
    assert len(pol.calls) == 1
    assert pol.calls[0]["round_num"] == round_num
    assert pol.calls[0]["leader_cells"] == expected_map.leader_cells
    assert pol.calls[0]["locked_cells"] == frozenset()
    assert all(p.facing == "left" for p in plan)
    assert brain.env.map_data is base_map and not base_map.leader_cells


def test_boss_push_honours_recognized_roaming_boss_preview(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pol = _RecordingFacingPolicy(target_facing="down")
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, names=("慕斯", "凯瑟琳", "水灯心"), map_id="m01", round_num=14)
    base_map = brain.env.map_data

    # 选一个 R14 无驻场首领格（游走首领）的公开敌人键
    candidates = brain.env.catalog.waves.groups_by_round[14]
    roaming_key = next(
        act["enemy"]
        for _, actions, _ in candidates
        for act in actions
        if not base_map.for_wave(brain.env.catalog.waves.forecast_wave(14, act["enemy"])[0]).leader_cells
    )
    brain._refresh_wave_preview(14, roaming_key)
    assert brain._enemy_preview_known

    plan = brain.plan_board_deployment("boss_push", enable_lookahead=False)
    assert len(pol.calls) == 1
    assert pol.calls[0]["leader_cells"] == frozenset()
    assert all(p.facing == "down" for p in plan)
    assert brain.env.map_data is base_map


def test_fork_for_preview_shares_facing_policy_safely(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pol = _RecordingFacingPolicy(target_facing="up")
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain)
    sim = brain.fork_for_preview()
    assert sim is not brain
    assert sim._facing_policy is pol
    assert sim.uses_model_facing()
    plan = sim.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(pol.calls) == 1
    assert all(p.facing == "up" for p in plan)


# =============================================================================
# 3. 锁格、已有已知朝向、预设、未知占位与相同干员（同名多卡）测试
# =============================================================================


def test_locked_board_preserves_live_meta_and_last_placement_facings_without_upstream_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pol = _RecordingFacingPolicy(target_facing="down")
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, names=("凯瑟琳", "慕斯", "澄闪"), map_id="m05", round_num=6)

    env = brain.env
    ground_cells = [c for c, t in env.map_data.tiles.items() if (not t.is_high) and (not t.is_sealed_ground)]
    cell_a, cell_b = ground_cells[0], ground_cells[1]

    # 故意先测出 TacticalPlacer.place_unit_at_cell 在这两个格上的默认计算朝向，再选一个不同的已知真实朝向！
    spec_k = UnitInst(env.catalog.operators["凯瑟琳"]).to_combat_spec()
    spec_m = UnitInst(env.catalog.operators["慕斯"]).to_combat_spec()
    default_k = TacticalPlacer.place_unit_at_cell(env.map_data, spec_k, *cell_a, []).facing
    default_m = TacticalPlacer.place_unit_at_cell(env.map_data, spec_m, *cell_b, []).facing
    known_k = _rotate_facing(default_k)
    known_m = _rotate_facing(default_m)
    assert known_k != default_k and known_m != default_m

    # cell_b 的已知朝向来自 env.last_placement；cell_a 的已知朝向来自 live_meta（且覆盖 last_placement 旧值）
    old_k = _rebuild_with_facing(
        TacticalPlacer.place_unit_at_cell(env.map_data, spec_k, *cell_a, []),
        default_k,
    )
    old_m = _rebuild_with_facing(
        TacticalPlacer.place_unit_at_cell(env.map_data, spec_m, *cell_b, []),
        known_m,
    )
    env.last_placement = TacticalPlacer.summarize_placements(env.map_data, [old_k, old_m])

    plan = brain.plan_board_deployment(
        "blue_turtle",
        locked_board={cell_a: "凯瑟琳", cell_b: "慕斯"},
        live_meta={cell_a: {"name": "凯瑟琳", "facing": known_k}},
        enable_lookahead=False,
    )

    assert len(pol.calls) == 1
    assert pol.calls[0]["locked_cells"] == frozenset({cell_a, cell_b})
    # 验证传给 orient 之前（上游）就没有把已知朝向覆盖回 default_k / default_m！
    pre_by_cell = {(p.col, p.row): p for p in pol.calls[0]["placed"]}
    assert pre_by_cell[cell_a].facing == known_k
    assert pre_by_cell[cell_b].facing == known_m

    by_cell = {(p.col, p.row): p for p in plan}
    assert by_cell[cell_a].unit.name == "凯瑟琳" and by_cell[cell_a].facing == known_k
    assert by_cell[cell_b].unit.name == "慕斯" and by_cell[cell_b].facing == known_m
    # 未锁定的澄闪由 orient 改为 "down"
    unlocked = [p for p in plan if (p.col, p.row) not in (cell_a, cell_b)]
    assert len(unlocked) == 1 and unlocked[0].unit.name == "澄闪" and unlocked[0].facing == "down"


def test_legacy_v7_without_sidecar_keeps_old_locked_board_behavior(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    brain, _, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, create_sidecar=False)
    _setup_board(brain, names=("凯瑟琳", "慕斯"), map_id="m05", round_num=6)
    env = brain.env
    cell = next(c for c, t in env.map_data.tiles.items() if (not t.is_high) and (not t.is_sealed_ground))
    spec_k = UnitInst(env.catalog.operators["凯瑟琳"]).to_combat_spec()
    default_k = TacticalPlacer.place_unit_at_cell(env.map_data, spec_k, *cell, []).facing
    different_f = _rotate_facing(default_k)

    # 未启用自主朝向策略的旧 V7 模型保持旧逻辑（仍按 place_unit_at_cell 计算，不读 live_meta）
    plan = brain.plan_board_deployment(
        "blue_turtle",
        locked_board={cell: "凯瑟琳"},
        live_meta={cell: {"name": "凯瑟琳", "facing": different_f}},
        enable_lookahead=False,
    )
    by_cell = {(p.col, p.row): p for p in plan}
    assert by_cell[cell].unit.name == "凯瑟琳"
    assert by_cell[cell].facing == default_k


def test_preset_locked_cells_and_live_priority_over_preset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pol = _RecordingFacingPolicy(target_facing="down")
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, names=("凯瑟琳", "慕斯", "澄闪"), map_id="m05", round_num=6)
    env = brain.env
    ground_cells = [c for c, t in env.map_data.tiles.items() if (not t.is_high) and (not t.is_sealed_ground)]
    preset_cell, other_cell = ground_cells[0], ground_cells[1]

    # 1) 预设 lock_positions=True：锁住预设格与朝向，其余干员交由 orient 定朝向
    brain.set_custom_preset(
        {
            "name": "测试预设",
            "lock_positions": True,
            "units": [{"name": "凯瑟琳", "col": preset_cell[0], "row": preset_cell[1], "facing": "up", "priority": "must"}],
        }
    )
    plan1 = brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(pol.calls) == 1
    assert pol.calls[0]["locked_cells"] == frozenset({preset_cell})
    by_cell1 = {(p.col, p.row): p for p in plan1}
    assert by_cell1[preset_cell].unit.name == "凯瑟琳" and by_cell1[preset_cell].facing == "up"
    assert all(p.facing == "down" for p in plan1 if (p.col, p.row) != preset_cell)

    # 2) 同一格实机已有凯瑟琳且 live_meta 已知朝向为 "left" -> 实机已知朝向优先于预设 "up"
    pol.calls.clear()
    plan2 = brain.plan_board_deployment(
        "blue_turtle",
        locked_board={preset_cell: "凯瑟琳"},
        live_meta={preset_cell: {"name": "凯瑟琳", "facing": "left"}},
        enable_lookahead=False,
    )
    assert len(pol.calls) == 1
    assert pol.calls[0]["locked_cells"] == frozenset({preset_cell})
    by_cell2 = {(p.col, p.row): p for p in plan2}
    assert by_cell2[preset_cell].facing == "left"

    # 3) 预设格已被实机未知占位或另一名干员占据 -> 绝不顶替实机占位
    pol.calls.clear()
    plan3 = brain.plan_board_deployment(
        "blue_turtle",
        locked_board={preset_cell: ""},
        enable_lookahead=False,
    )
    assert len(pol.calls) == 1
    assert preset_cell not in {(p.col, p.row) for p in plan3}
    assert len(plan3) == 3

    # 4) 预设 lock_positions=False -> 不锁预设格，orient 可自由覆盖全部朝向
    pol.calls.clear()
    brain.set_custom_preset(
        {
            "name": "不锁位预设",
            "lock_positions": False,
            "units": [{"name": "凯瑟琳", "col": other_cell[0], "row": other_cell[1], "facing": "up", "priority": "must"}],
        }
    )
    plan4 = brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(pol.calls) == 1
    assert pol.calls[0]["locked_cells"] == frozenset()
    assert all(p.facing == "down" for p in plan4)

    # 5) 预设锁住全部上场干员（rem_specs 为空）-> 仍调用一次 orient 且所有格都在 locked_cells 中，朝向全保留
    pol.calls.clear()
    high_cell = next(c for c, t in env.map_data.tiles.items() if t.is_high)
    brain.set_custom_preset(
        {
            "name": "全员锁位预设",
            "lock_positions": True,
            "units": [
                {"name": "凯瑟琳", "col": preset_cell[0], "row": preset_cell[1], "facing": "up", "priority": "must"},
                {"name": "慕斯", "col": other_cell[0], "row": other_cell[1], "facing": "left", "priority": "must"},
                {"name": "澄闪", "col": high_cell[0], "row": high_cell[1], "facing": "right", "priority": "must"},
            ],
        }
    )
    plan5 = brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert len(pol.calls) == 1
    assert pol.calls[0]["locked_cells"] == frozenset({preset_cell, other_cell, high_cell})
    by_cell5 = {(p.col, p.row): p for p in plan5}
    assert by_cell5[preset_cell].facing == "up"
    assert by_cell5[other_cell].facing == "left"
    assert by_cell5[high_cell].facing == "right"


def test_unknown_placeholders_and_illegal_locked_tile_never_leak_to_orient(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pol = _RecordingFacingPolicy(target_facing="left")
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, names=("凯瑟琳", "慕斯", "澄闪"), map_id="m05", round_num=14)
    env = brain.env
    ground_cell = next(c for c, t in env.map_data.tiles.items() if (not t.is_high) and (not t.is_sealed_ground))
    high_cell = next(c for c, t in env.map_data.tiles.items() if t.is_high)

    # 既测普通 V7，也测 boss_push：未知占位 "" / "未识别" / 非法近战站高台 均不得重叠且不得传给 orient
    for posture in ("blue_turtle", "boss_push"):
        pol.calls.clear()
        plan = brain.plan_board_deployment(
            posture,
            locked_board={ground_cell: "", high_cell: "慕斯"},
            enable_lookahead=False,
        )
        assert len(pol.calls) == 1
        placed_cells = {(p.col, p.row) for p in plan}
        assert len(plan) == 3
        assert ground_cell not in placed_cells
        assert high_cell not in placed_cells
        assert any(p.unit.name == "慕斯" for p in plan)
        assert all(p.unit.name != "__LOCKED_UNKNOWN__" for p in pol.calls[0]["placed"])
        assert all(can_place_unit_on_tile(p.unit, env.map_data.tiles[(p.col, p.row)]) for p in plan)
        assert pol.calls[0]["locked_cells"] == frozenset()


def test_boss_push_with_locked_live_unit_and_preset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pol = _RecordingFacingPolicy(target_facing="down")
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, names=("凯瑟琳", "慕斯", "澄闪"), map_id="m01", round_num=14)
    env = brain.env
    ground_cells = [c for c, t in env.map_data.tiles.items() if (not t.is_high) and (not t.is_sealed_ground)]
    live_cell, preset_cell, unknown_cell = ground_cells[0], ground_cells[1], ground_cells[2]

    brain.set_custom_preset(
        {
            "name": "首领预设",
            "lock_positions": True,
            "units": [{"name": "慕斯", "col": preset_cell[0], "row": preset_cell[1], "facing": "up", "priority": "must"}],
        }
    )
    plan = brain.plan_board_deployment(
        "boss_push",
        locked_board={live_cell: "凯瑟琳", unknown_cell: "未识别"},
        live_meta={live_cell: {"name": "凯瑟琳", "facing": "left"}},
        enable_lookahead=False,
    )
    assert len(pol.calls) == 1
    assert pol.calls[0]["locked_cells"] == frozenset({live_cell, preset_cell})
    assert pol.calls[0]["leader_cells"]
    by_cell = {(p.col, p.row): p for p in plan}
    assert unknown_cell not in by_cell
    assert by_cell[live_cell].unit.name == "凯瑟琳" and by_cell[live_cell].facing == "left"
    assert by_cell[preset_cell].unit.name == "慕斯" and by_cell[preset_cell].facing == "up"
    ranged = [p for p in plan if p.unit.name == "澄闪"]
    assert len(ranged) == 1 and ranged[0].facing == "down"


def test_duplicate_operators_preserve_copy_identity_and_distinct_facings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pol = _RecordingFacingPolicy(target_facing="down")
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, names=("凯瑟琳", "凯瑟琳"), map_id="m05", round_num=8, elites=(True, False))
    env = brain.env
    ground_cells = [c for c, t in env.map_data.tiles.items() if (not t.is_high) and (not t.is_sealed_ground)]
    cell_a, cell_b = ground_cells[0], ground_cells[1]

    # 1) 同名两卡（一精锐一普通），仅锁精锐卡在 cell_a 朝左；普通卡放新格并由 orient 改为朝下
    plan1 = brain.plan_board_deployment(
        "blue_turtle",
        locked_board={cell_a: "凯瑟琳"},
        live_meta={cell_a: {"name": "凯瑟琳", "elite": True, "facing": "left"}},
        enable_lookahead=False,
    )
    assert len(pol.calls) == 1
    assert pol.calls[0]["locked_cells"] == frozenset({cell_a})
    by_cell1 = {(p.col, p.row): p for p in plan1}
    assert by_cell1[cell_a].unit.elite is True and by_cell1[cell_a].facing == "left"
    other = [p for p in plan1 if (p.col, p.row) != cell_a]
    assert len(other) == 1 and other[0].unit.elite is False and other[0].facing == "down"

    # 2) 两张同名卡均在 locked_board 且各有不同已知朝向
    pol.calls.clear()
    plan2 = brain.plan_board_deployment(
        "blue_turtle",
        locked_board={cell_a: "凯瑟琳", cell_b: "凯瑟琳"},
        live_meta={
            cell_a: {"name": "凯瑟琳", "elite": False, "facing": "up"},
            cell_b: {"name": "凯瑟琳", "elite": True, "facing": "left"},
        },
        enable_lookahead=False,
    )
    assert len(pol.calls) == 1
    assert pol.calls[0]["locked_cells"] == frozenset({cell_a, cell_b})
    by_cell2 = {(p.col, p.row): p for p in plan2}
    assert by_cell2[cell_a].unit.elite is False and by_cell2[cell_a].facing == "up"
    assert by_cell2[cell_b].unit.elite is True and by_cell2[cell_b].facing == "left"


# =============================================================================
# 4. orient 异常与非法返回值回退、不吞没错误与状态恢复测试
# =============================================================================


@pytest.mark.parametrize(
    "bad_kind",
    [
        "raises",
        "wrong_type",
        "wrong_len",
        "non_placed_item",
        "moved_cell",
        "swapped_order",
        "changed_unit",
        "invalid_facing",
        "modified_locked_facing",
    ],
)
def test_orient_exception_or_contract_violation_falls_back_cleanly_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_kind: str,
) -> None:
    def _bad_handler(map_data: Any, placed: tuple[PlacedUnit, ...], **kw: Any) -> Any:
        if bad_kind == "raises":
            raise RuntimeError("orient boom")
        if bad_kind == "wrong_type":
            return None
        if bad_kind == "wrong_len":
            return placed[:-1]
        if bad_kind == "non_placed_item":
            return ("not-a-unit", *placed[1:])
        if bad_kind == "moved_cell":
            return (replace(placed[0], col=placed[0].col + 1), *placed[1:])
        if bad_kind == "swapped_order":
            return (placed[1], placed[0], *placed[2:])
        if bad_kind == "changed_unit":
            return (replace(placed[0], unit=placed[1].unit), *placed[1:])
        if bad_kind == "invalid_facing":
            return (replace(placed[0], facing="diagonal"), *placed[1:])
        if bad_kind == "modified_locked_facing":
            locked = kw["locked_cells"]
            return tuple(
                _rebuild_with_facing(p, _rotate_facing(p.facing)) if (p.col, p.row) in locked else p
                for p in placed
            )
        raise AssertionError(bad_kind)

    pol = _RecordingFacingPolicy(handler=_bad_handler)
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    _setup_board(brain, names=("凯瑟琳", "慕斯", "澄闪"), map_id="m01", round_num=14)
    base_map = brain.env.map_data
    orig_board, orig_bench = brain.env.board, brain.env.bench
    lock_cell = next(c for c, t in base_map.tiles.items() if (not t.is_high) and (not t.is_sealed_ground))

    plan = brain.plan_board_deployment(
        "blue_turtle",
        locked_board={lock_cell: "凯瑟琳"},
        live_meta={lock_cell: {"name": "凯瑟琳", "facing": "left"}},
        enable_lookahead=False,
    )

    assert len(pol.calls) == 1
    # 必须完整回退到 orient 调用前的合法布阵
    assert plan == pol.calls[0]["placed"]
    # 不吞没错误：告警日志与诊断备注均有明确回退说明
    out = capsys.readouterr().out
    assert "模型自主朝向回退" in out
    assert "模型自主朝向回退" in brain.last_facing_note
    assert "模型自主朝向回退" in brain.last_lookahead_note
    # 影子环境状态完整恢复
    assert brain.env.map_data is base_map
    assert brain.env.board is orig_board
    assert brain.env.bench is orig_bench
    # 单次调用回退不破坏后续正常调用能力
    assert brain.uses_model_facing()


def test_empty_board_skips_orient_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pol = _RecordingFacingPolicy(target_facing="left")
    brain, pol, _ = _make_v8_brain_with_policy(monkeypatch, tmp_path, policy=pol)
    brain.env.board = []
    brain.env.bench = []
    brain._override_locked_fields.update(("board", "bench"))

    plan = brain.plan_board_deployment("blue_turtle", enable_lookahead=False)
    assert plan == ()
    assert pol.calls == []


def test_real_facing_policy_roundtrip_and_sha256_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """若 stronghold_rl_ai/facing_policy.py 已存在，验证真实 .facing.npz 存取、SHA-256 校验与真实 orient 推理。"""
    fp_mod = pytest.importorskip("facing_policy")
    weights = {name: np.zeros(shape, dtype=np.float32) for name, shape in fp_mod._shapes().items()}
    # 特征索引 37 对应 d == "left"，赋予正权重使真实模型确定性偏好朝左
    weights["w1"][37, 0] = 5.0
    weights["w2"][0, 0] = 1.0
    weights["w3"][0, 0] = 1.0
    real_policy = fp_mod.FacingPolicy(weights)

    model_path = tmp_path / "real_roundtrip_v8.onnx"
    model_path.write_bytes(b"fake-onnx-payload-v1")
    sidecar_path = model_path.with_suffix(".facing.npz")
    real_policy.save(sidecar_path, base_path=model_path)

    _install_fake_ort(monkeypatch, lambda _p: _FakeOnnxSession(V8_OBS_DIM, V8_NUM_ACTIONS))
    monkeypatch.setattr(brain_module, "FacingPolicy", fp_mod.FacingPolicy)

    brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=model_path)
    assert brain.uses_model_facing()
    assert isinstance(brain._facing_policy, fp_mod.FacingPolicy)

    _setup_board(brain, names=("凯瑟琳", "慕斯", "澄闪"), map_id="m05", round_num=6)
    lock_cell = next(c for c, t in brain.env.map_data.tiles.items() if (not t.is_high) and (not t.is_sealed_ground))
    plan = brain.plan_board_deployment(
        "blue_turtle",
        locked_board={lock_cell: "凯瑟琳"},
        live_meta={lock_cell: {"name": "凯瑟琳", "facing": "up"}},
        enable_lookahead=False,
    )
    by_cell = {(p.col, p.row): p for p in plan}
    assert by_cell[lock_cell].facing == "up"
    assert all(p.facing == "left" for p in plan if (p.col, p.row) != lock_cell)

    # 篡改主模型内容后重新加载：真实 SHA-256 校验必须拒载 sidecar，主模型保持可用
    model_path.write_bytes(b"fake-onnx-payload-v2-different-hash")
    brain._try_load_onnx(model_path)
    assert brain.session is not None and brain.is_v7_tile_model
    assert not brain.uses_model_facing()
    assert brain._facing_policy is None
    assert "different ONNX model" in brain.facing_policy_error
    assert "加载自主朝向模型失败" in capsys.readouterr().out
