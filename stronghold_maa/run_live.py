"""
===============================================================================
StrongholdMAA V7 (2.8.01) 一键直连实机启动器（run_live.py）
===============================================================================
无需手动折腾 MFAAvalonia，直接使用 MaaFramework 原生 Python API 直连游戏：
  - 自动探测本机正在运行的《明日方舟》PC 官服桌面端（Win32 FramePool + Seize）
    以及 MuMu 12、雷电 9（增强截图 + 分段触控）和通用 ADB 模拟器；
  - 支持本地 V7 / V8 逐格选位 ONNX 模型，兼容 V6 阵型模型
  - 独立 ONNX 默认按模型决策，使用 --decision-mode assisted 可启用规则辅助
  - 两种模式均保留交易确认、触控校验和人工接管。转型接力固定使用规则辅助。

命令行快速用法：
  python -X utf8 stronghold_maa/run_live.py --mode check     # 画面与识别一键自检（绝不触控）
  python -X utf8 stronghold_maa/run_live.py --mode dry       # 单回合演练预览（只打印AI决策，绝不触控）
  python -X utf8 stronghold_maa/run_live.py --mode single    # 单回合实机辅助（摆完不自动点就绪）
  python -X utf8 stronghold_maa/run_live.py --mode auto      # 全自动卫戍协议 V7 (2.8.01) 托管
  python -X utf8 stronghold_maa/run_live.py                  # 进入中文交互菜单
"""

from __future__ import annotations

import argparse
import atexit
import os
from functools import wraps
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent import generic_adb, ldplayer9
from agent.runtime import LockBusy, debug_dir, file_lock
from agent.main import (
    StrongholdAgentController, cleanup_debug_cache, register_guarded_click,
    register_screen_self_check, run_custom_action_safely,
)
from agent.coop_support import (
    PLAY_MODE_COOP,
    PLAY_MODE_SOLO,
    VALID_PLAY_MODES,
    build_coop_pipeline_override,
    normalize_play_mode,
    parse_strategy_fallbacks,
)
from agent.decision import DECISION_LABELS, MODEL
from agent.onnx_brain import (
    route_decision_mode,
    ASTRA_LABEL,
    DEFAULT_AVOID_COVENANTS,
    NANA_LABEL,
    RULE_BRAIN_MODES,
)

_TOOLKIT_INITED = False
_CLEANUP_EXIT_REGISTERED = False


def _single_instance(fn):
    """持有内核文件锁直至任务退出。绝不按旧 PID 终止其他进程。"""
    @wraps(fn)
    def guarded(*args, **kwargs):
        lock = file_lock(debug_dir(_ROOT) / "run_live.lock", timeout=0)
        try:
            with lock:
                return fn(*args, **kwargs)
        except LockBusy:
            print("❌ 已有实机任务运行或无法取得独占锁，请先停止原任务。", flush=True)
            return 5
    return guarded


def _select_target(preference, windows, devices):
    if preference in ("auto", "adb") and devices:
        if len(devices) > 1:
            # 多开不能依赖枚举顺序，由通用通道复查在线实例并按地址选择。
            return "", None
        return "adb", devices[0]
    if preference in ("auto", "win32") and windows:
        return "win32", windows[0]
    return "", None


def _discover_targets(*, init_toolkit: bool = True) -> tuple[list[Any], list[Any]]:
    global _TOOLKIT_INITED
    # find_adb_devices 会启动 MuMuManager 等外部 Qt 程序，它们不支持测试用的 offscreen 平台。
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return [], []
    from maa.toolkit import Toolkit

    if init_toolkit and not _TOOLKIT_INITED:
        Toolkit.init_option(str(debug_dir(_ROOT).parent))
        _TOOLKIT_INITED = True
        # Toolkit.init_option 刚把旧 maafw.log 轮转为 maafw.bak.*.log，立刻清理超限历史轮转日志防止堆积上百 MB
        cleanup_debug_cache(debug_dir(_ROOT))
    windows = []
    try:
        all_wins = Toolkit.find_desktop_windows()
        _non_game_classes = ("Chrome_WidgetWin", "MozillaWindowClass", "CabinetWClass", "Notepad", "ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS")
        for w in all_wins:
            title = getattr(w, "window_name", "") or ""
            cls = getattr(w, "class_name", "") or ""
            # 仅匹配真正的 PC 官服《明日方舟》Unity 窗口，绝不把 MuMu/雷电外层壳或浏览器标签页误当游戏抓屏！
            if any(emu in title for emu in ("MuMu", "雷电", "LDPlayer", "BlueStacks", "夜神")):
                continue
            if any(ng in cls for ng in _non_game_classes):
                continue
            is_unity = "UnityWndClass" in cls
            is_ark_title = ("明日方舟" in title) or ("Arknights" in title)
            if is_unity and is_ark_title:
                windows.insert(0, w)
    except Exception:
        pass

    adb_devices = []
    try:
        adb_devices = list(Toolkit.find_adb_devices() or [])
    except Exception:
        pass
    return windows, adb_devices


def _build_controller(target_kind: str, target_obj: Any):
    from maa.controller import (
        AdbController,
        MaaWin32InputMethodEnum,
        MaaWin32ScreencapMethodEnum,
        Win32Controller,
    )

    if target_kind == "adb":
        return AdbController(
            adb_path=target_obj.adb_path,
            address=target_obj.address,
            screencap_methods=target_obj.screencap_methods,
            input_methods=target_obj.input_methods,
            config=target_obj.config,
        )

    return Win32Controller(
        target_obj.hwnd,
        screencap_method=MaaWin32ScreencapMethodEnum.FramePool,
        mouse_method=MaaWin32InputMethodEnum.Seize,
        keyboard_method=MaaWin32InputMethodEnum.Seize,
    )


def _connect_target(preference: str, windows, devices, adb_address: str = "", ld_touch: str = "auto"):
    """返回 (实际通道, 控制器, 退出码)。重试只改变接入方式，不改变设备。"""
    kind, target = _select_target(preference, windows, devices)
    if preference == "ldplayer9" or (kind == "adb" and not adb_address and ldplayer9.is_ldplayer(target)):
        try:
            matches, error = ldplayer9.scan(devices, adb_address)
        except ValueError as exc:
            print(f"❌ {exc}", flush=True)
            return "", None, 2
        if not matches:
            print(f"❌ {error}", flush=True)
            return "", None, 2
        if len(matches) != 1:
            print("❌ 检测到多个雷电 9 实例，请在设备连接中点选实例，或通过 --adb-address 指定以下序列号之一。")
            for device in matches:
                print(f"  {device.address} · {device.name}", flush=True)
            return "", None, 2
        ctrl = ldplayer9.connect(matches[0], ld_touch)
        return "ldplayer9", ctrl, 0 if ctrl is not None else 3
    if adb_address and preference == "win32":
        print("❌ PC 窗口模式不接受 ADB 地址。", flush=True)
        return "", None, 2
    if adb_address or preference == "adb-generic" or (target is None and preference in ("adb", "auto")):
        try:
            matches, error = generic_adb.scan(devices, adb_address)
        except ValueError as exc:
            print(f"❌ {exc}", flush=True)
            return "", None, 2
        if not matches:
            print(f"❌ {error}", flush=True)
            return "", None, 2
        if len(matches) > 1:
            print("❌ 检测到多个模拟器，请在「通用 ADB」中选择实例，或使用 --adb-address 指定。", flush=True)
            return "", None, 2
        ctrl = generic_adb.connect(matches[0])
        return "adb-generic", ctrl, 0 if ctrl is not None else 3
    if target is None:
        print(f"❌ 未检测到指定通道的游戏设备（{preference}），请检查设备或切换通道。")
        return "", None, 2

    print(f"\n[连接中] 正在通过 {kind.upper()} 原生通道连接游戏...", flush=True)
    try:
        ctrl = _build_controller(kind, target)
        if ctrl.post_connection().wait().succeeded:
            if kind != "adb" or generic_adb.has_frame(ctrl):
                return kind, ctrl, 0
            print("[ADB] 原生截图未返回有效画面。", flush=True)
    except Exception as exc:
        print(f"[连接失败] {kind.upper()}（{type(exc).__name__}）", flush=True)
    if kind == "adb" and getattr(target, "address", ""):
        print("[连接重试] 正在对原设备尝试通用 ADB…", flush=True)
        return _connect_target("adb-generic", [], devices, target.address)
    print("❌ 控制器连接失败，请确认 PC 游戏窗口未最小化或模拟器已开启本地 ADB。")
    return kind, None, 3


def _register_local_resource(core: StrongholdAgentController):
    from maa.custom_action import CustomAction
    from maa.custom_recognition import CustomRecognition
    from maa.resource import Resource

    res = Resource()
    register_guarded_click(res, core)

    @res.custom_recognition("Stronghold_CheckManualControl")
    class CheckManualControlReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.check_manual_control(argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @res.custom_action("Stronghold_HandleManualControl")
    class HandleManualControlAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_HandleManualControl",
                lambda: core.execute_manual_control(context, ctrl, argv.custom_action_param),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_recognition("Stronghold_DetectRewardScreen")
    class DetectRewardScreenReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.detect_reward_decision(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @res.custom_action("Stronghold_PickReward")
    class PickRewardAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_PickReward",
                lambda: core.execute_pick_reward(context, ctrl, argv.custom_action_param),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_recognition("Stronghold_DetectBanScreen")
    class DetectBanScreenReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, b_core, b_add = core.detect_and_store_bans(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(
                box=(0, 0, 100, 100),
                detail={"banned_core": sorted(b_core), "banned_add": sorted(b_add)},
            )

    @res.custom_recognition("Stronghold_DetectStrategyScreen")
    class DetectStrategyScreenReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.detect_strategy_screen(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @res.custom_action("Stronghold_PickStrategy")
    class PickStrategyAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            fb = tuple(argv.box) if getattr(argv, "node_name", "") == "Stronghold_AutoStrategyConfirm" else None
            ok = run_custom_action_safely(
                "Stronghold_PickStrategy",
                lambda: core.execute_pick_strategy(context, ctrl, argv.custom_action_param, fallback_box=fb),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_action("Stronghold_MatchFlow")
    class MatchFlowAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_MatchFlow",
                lambda: core.execute_match_flow(context, ctrl, argv.custom_action_param, box=tuple(argv.box)),
            )
            return CustomAction.RunResult(success=ok)

    @res.custom_recognition("Stronghold_CheckRestPhase")
    class CheckRestPhaseReco(CustomRecognition):
        def analyze(self, context, argv):
            hit, detail = core.check_rest_phase(context, argv.image)
            if not hit:
                return None
            return CustomRecognition.AnalyzeResult(box=(0, 0, 100, 100), detail=detail)

    @res.custom_action("Stronghold_ExecuteRestTurn")
    class ExecuteRestTurnAction(CustomAction):
        def run(self, context, argv):
            ctrl = context.tasker.controller
            ok = run_custom_action_safely(
                "Stronghold_ExecuteRestTurn",
                lambda: core.execute_rest_turn(context, ctrl, argv.custom_action_param),
            )
            return CustomAction.RunResult(success=ok)

    register_screen_self_check(res, core)

    bundle_dir = _ROOT / "resource" / "base"
    if not res.post_bundle(str(bundle_dir)).wait().succeeded:
        raise RuntimeError(f"加载资源目录失败：{bundle_dir}")
    return res


_OPENING_NODES = ("Stronghold_FlowEnterSoloSim", "Stronghold_FlowStartSimulation",
                  "Stronghold_FlowConfirmInfo", "Stronghold_FlowConfirmSquad")


def _at_opening_screen(tasker: Any) -> bool:
    """仅在启动帧已是活动主页或开局准备页时，给单局任务开放开局步骤。"""
    from maa.pipeline import JOCR, JRecognitionType, JTemplateMatch

    recognizers = {
        "OCR": (JRecognitionType.OCR, JOCR),
        "TemplateMatch": (JRecognitionType.TemplateMatch, JTemplateMatch),
    }

    try:
        image = tasker.controller.post_screencap().wait().get()
        if image is None or not image.size:
            return False
        for name in _OPENING_NODES:
            recognition = tasker.resource.get_node_data(name)["recognition"]
            if recognition["type"] not in recognizers:
                continue
            kind, params = recognizers[recognition["type"]]
            job = tasker.post_recognition(kind, params(**recognition["param"]), image)
            detail = job.wait().get()
            if detail and detail.nodes and detail.nodes[0].recognition.hit:
                return True
    except Exception as exc:
        print(f"[单局] 检查开局页失败，保留局内接管模式：{exc}", flush=True)
    return False


def _merge_pipeline_overrides(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """按节点深度合并 MaaFramework pipeline 覆写，避免仅覆写 post_delay 时冲掉 custom_action_param。"""
    merged: dict[str, Any] = {
        k: (dict(v) if isinstance(v, dict) else v)
        for k, v in (base or {}).items()
    }
    for node_name, node_patch in (patch or {}).items():
        if node_name in merged and isinstance(merged[node_name], dict) and isinstance(node_patch, dict):
            cur = dict(merged[node_name])
            for field, val in node_patch.items():
                if field == "custom_action_param" and isinstance(cur.get(field), dict) and isinstance(val, dict):
                    cur[field] = {**cur[field], **val}
                else:
                    cur[field] = val
            merged[node_name] = cur
        else:
            merged[node_name] = dict(node_patch) if isinstance(node_patch, dict) else node_patch
    return merged


def _build_check_override(
    ui_scale: float,
    strategy_id: str | None,
    *,
    play_mode: str = PLAY_MODE_SOLO,
) -> dict[str, Any]:
    """构造画面自检 Stronghold_ScreenSelfCheck 覆写并完整透传 play_mode。"""
    return {
        "Stronghold_ScreenSelfCheck": {
            "custom_action_param": {
                "ui_scale": ui_scale,
                "strategy_id": strategy_id,
                "play_mode": normalize_play_mode(play_mode),
            }
        }
    }


def _build_auto_override(
    auto_next: bool,
    common_param: dict[str, Any],
    *,
    at_opening: bool = False,
    play_mode: str = PLAY_MODE_SOLO,
) -> dict[str, Any]:
    """构造 Stronghold_AutoPlay 完整 pipeline 覆写，确保联机节点延迟与自定义动作参数完整并存。"""
    base = {
        "Stronghold_HandleManualControl": {
            "custom_action_param": {**common_param, "dry_run": False}
        },
        "Stronghold_PickReward": {
            "custom_action_param": {**common_param, "dry_run": False}
        },
        "Stronghold_PickStrategy": {
            "custom_action_param": {**common_param, "dry_run": False}
        },
        "Stronghold_ExecuteRestTurn": {
            "custom_action_param": {**common_param, "dry_run": False, "auto_ready": True, "auto_recover": True}
        },
    }
    flow = _auto_flow_override(auto_next, common_param, at_opening=at_opening, play_mode=play_mode)
    return _merge_pipeline_overrides(base, flow)


def _auto_flow_override(
    auto_next: bool,
    common: dict[str, Any],
    *,
    at_opening: bool = False,
    play_mode: str = PLAY_MODE_SOLO,
) -> dict[str, Any]:
    # 确认准备弹窗在 OCR 与实际点击之间也可能被用户接管。
    nodes = {
        name: {"action": "Custom", "custom_action": "Stronghold_GuardedClick",
               "custom_action_param": {"step": "ready"}}
        for name in ("Stronghold_ClickConfirmBtn", "Stronghold_ClickConfirmIconFallback")
    }
    if auto_next:
        nodes["Stronghold_AutoStrategyConfirm"] = {"custom_action_param": {**common, "dry_run": False}}
    else:
        # 保留断线重连和本局选策。结算节点记账后终止管线，不点击返回主页。
        if not at_opening:
            for name in (*_OPENING_NODES, "Stronghold_FlowConfirmInfoOcr"):
                nodes[name] = {"enabled": False}
        nodes["Stronghold_AutoStrategyConfirm"] = {"custom_action_param": {**common, "dry_run": False}}
        for name in ("Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr", "Stronghold_SettlementReport"):
            nodes[name] = {
                "enabled": True, "next": [], "post_delay": 0,
                "custom_action_param": {"step": "settlement", "auto_next": False},
            }
    if normalize_play_mode(play_mode) == PLAY_MODE_COOP:
        coop_ovr = build_coop_pipeline_override(common)
        for node_name, patch in coop_ovr.items():
            if node_name in nodes and isinstance(nodes[node_name], dict):
                nodes[node_name] = {**nodes[node_name], **patch}
            else:
                nodes[node_name] = dict(patch)
    return nodes


@_single_instance
def run_task(
    mode: str,
    *,
    prefer_device: str = "auto",
    adb_address: str = "",
    ld_touch: str = "auto",
    prefer_hotkeys: bool = True,
    ui_scale: float = 1.0,
    strategy_id: str | None = None,
    lock_strategy: bool = False,
    strategy_fallbacks: list[str] | tuple[str, ...] | str | None = None,
    allow_model_handoff: bool = True,
    play_mode: str = PLAY_MODE_SOLO,
    map_id: str | None = None,
    avoid_covenants: list[str] | None = None,
    brain_mode: str = "onnx",
    decision_mode: str | None = None,
    model_path: str = "models/best.onnx",
    focus_faction: str | None = None,
    info_source: str = "auto",
    packet_ref_root: str | None = None,
    auto_next: bool = True,
    on_tasker_created: Any = None,
) -> int:
    from maa.tasker import Tasker

    global _CLEANUP_EXIT_REGISTERED
    res_clean = cleanup_debug_cache()
    if res_clean["freed_mb"] >= 1.0:
        print(f"[自动清理] 已回收过期调试日志/截图 {res_clean['freed_mb']:.2f} MB", flush=True)
    if not _CLEANUP_EXIT_REGISTERED:
        atexit.register(cleanup_debug_cache)
        _CLEANUP_EXIT_REGISTERED = True
    eff_play_mode = normalize_play_mode(play_mode)
    eff_fallbacks = list(parse_strategy_fallbacks(strategy_fallbacks))
    if (Path(__file__).parent / "alphaark.only").is_file() and (
            model_path != "alphaark" or brain_mode != "onnx" or focus_faction):
        raise ValueError("此便携版本仅支持 AlphaArk 模式")
    avoid_list = sorted(DEFAULT_AVOID_COVENANTS) if avoid_covenants is None else list(avoid_covenants)
    core = StrongholdAgentController()
    core.set_play_mode(eff_play_mode)
    if brain_mode in ("astra", "nana"):
        prefix = f"{brain_mode}:"
        focus_faction = core._infer_model_focus_faction(
            model_path if model_path.lower().startswith(prefix) else "", focus_faction,
        )
        model_path = f"{brain_mode}:{focus_faction or 'auto'}"
    selected_mode = route_decision_mode(brain_mode, model_path, decision_mode)
    if selected_mode == MODEL:
        avoid_list = []
    if mode != "check":
        core.configure_runtime_lock(
            model_path=model_path,
            play_mode=eff_play_mode,
            allow_model_handoff=bool(allow_model_handoff),
            brain_mode=brain_mode,
            strategy_id=strategy_id or "",
            lock_strategy=bool(lock_strategy and strategy_id),
        )
    preview_model_path = model_path
    if brain_mode == "onnx" and model_path == "auto":
        preview_model_path, _ = core.resolve_specialist_model_path(
            "models/best.onnx",
            avoid_covenants=avoid_list,
        )
    brain = core._get_brain(
        brain_mode,
        preview_model_path,
        focus_faction=focus_faction,
        decision_mode=selected_mode,
        difficulty_mode="mode_multi_abyss" if eff_play_mode == PLAY_MODE_COOP else None,
    )
    if mode != "check" and selected_mode == MODEL and brain.session is None:
        print(f"AI 原始决策无法加载 {preview_model_path}，未连接设备。请检查模型或切换规则辅助。", flush=True)
        return 4
    brain.set_avoid_covenants(avoid_list)
    print("=" * 72, flush=True)
    cfg_desc = (focus_faction or "通才自动选阵") if brain_mode in (*RULE_BRAIN_MODES, "teacher") else model_path
    mode_tag = "联机模式（低延时 · 6选项动态识别 · 禁进单人）" if eff_play_mode == PLAY_MODE_COOP else "单人模式"
    print(f"🐱 StrongholdMAA 实机助手 | 玩法: {mode_tag} | 决策大脑: {brain.active_engine_name} (配置={cfg_desc})", flush=True)
    eff_lock_strategy = bool(lock_strategy and strategy_id and str(strategy_id).strip().lower() not in ("auto", "default"))
    strat_desc = (f"{strategy_id} (已锁定)" if eff_lock_strategy else strategy_id) if strategy_id else "默认"
    print(
        f"   任务: {mode} | 策略: {strat_desc} | 备选: {eff_fallbacks or '默认'} | 地图: {map_id or '自动识别'} | "
        f"自动避开: {sorted(brain.avoid_covenants) or '无'} | 快捷键: {prefer_hotkeys} | UI缩放: {int(ui_scale * 100)}% | 自动连开下一局: {auto_next}",
        flush=True,
    )
    print("=" * 72, flush=True)

    windows, adb_devices = _discover_targets()
    print(f"[设备探测] 发现桌面窗口 {len(windows)} 个 | ADB/模拟器设备 {len(adb_devices)} 个")
    for idx, w in enumerate(windows):
        print(f"  [Win32 #{idx}] 标题={getattr(w, 'window_name', '')} | 类名={getattr(w, 'class_name', '')}")
    target_kind, ctrl, error = _connect_target(prefer_device, windows, adb_devices, adb_address, ld_touch)
    if error:
        return error

    res = _register_local_resource(core)
    tasker = Tasker()
    if not tasker.bind(res, ctrl) or not tasker.inited:
        print("❌ MaaFramework Tasker 初始化失败，请检查 resource/base/model/ocr 模型文件是否完整。")
        return 4

    common_param = {
        "brain": brain_mode,
        "decision_mode": selected_mode,
        "model_path": model_path,
        "focus_faction": focus_faction,
        "prefer_hotkeys": prefer_hotkeys if target_kind == "win32" else False,
        "ui_scale": ui_scale,
        "play_mode": eff_play_mode,
        "strategy_id": strategy_id,
        "lock_strategy": eff_lock_strategy,
        "strategy_fallbacks": eff_fallbacks,
        "allow_model_handoff": bool(allow_model_handoff),
        "map_id": map_id,
        "avoid_covenants": avoid_list,
        "info_source": info_source,
        **({"packet_ref_root": packet_ref_root} if packet_ref_root else {}),
    }

    if on_tasker_created is not None:
        on_tasker_created(tasker)

    if mode == "check":
        entry = "Stronghold_ScreenSelfCheck"
        override = _build_check_override(ui_scale, strategy_id, play_mode=eff_play_mode)
        print(
            f"[画面自检] 玩法模式={eff_play_mode} ({'联机' if eff_play_mode == PLAY_MODE_COOP else '单人'}) | "
            f"策略={strategy_id or '自动'} | UI缩放={int(ui_scale * 100)}%",
            flush=True,
        )
    elif mode == "dry":
        entry = "Stronghold_SingleRestTurn"
        override = {
            "Stronghold_ExecuteSingleTurn": {
                "custom_action_param": {**common_param, "dry_run": True, "auto_ready": False}
            }
        }
    elif mode == "single":
        entry = "Stronghold_SingleRestTurn"
        override = {
            "Stronghold_ExecuteSingleTurn": {
                "custom_action_param": {**common_param, "dry_run": False, "auto_ready": False}
            }
        }
    else:
        entry = "Stronghold_AutoPlay"
        at_opening = not auto_next and _at_opening_screen(tasker)
        if not auto_next:
            print("[单局] " + ("从开局界面启动" if at_opening else "接管当前对局") + "，结算后保留报告", flush=True)
        override = _build_auto_override(
            auto_next,
            common_param,
            at_opening=at_opening,
            play_mode=eff_play_mode,
        )

    print(f"🚀 已启动任务 [{entry}]（按 Ctrl+C 可随时安全停止）...\n")
    try:
        job = tasker.post_task(entry, override)
        job.wait()
        if not job.succeeded:
            print("❌ 实机任务未正常完成，请查看框架日志。", flush=True)
            return 6
        print("\n✅ 任务执行结束！")
        return 0
    except KeyboardInterrupt:
        print("\n🛑 收到手动停止信号，正在安全终止任务...")
        tasker.post_stop().wait()
        return 0
    finally:
        core.close_packet_bridge()


def main() -> int:
    only_alphaark = (Path(__file__).parent / "alphaark.only").is_file()
    title = "AlphaArk 实机助手（单人/联机通用）" if only_alphaark else "StrongholdMAA V7 (2.8.01) 一键直连实机启动器"
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument(
        "--mode",
        choices=["menu", "check", "dry", "single", "auto"],
        default="menu",
        help="运行模式：check=画面自检 / dry=演练预览 / single=单回合辅助 / auto=全自动托管",
    )
    parser.add_argument("--device", choices=["auto", "win32", "adb", "ldplayer9", "adb-generic"], default="auto", help="设备类型")
    parser.add_argument("--adb-address", default="", help="雷电 9 的 emulator-序列号，或通用 ADB 的本机端口、地址、序列号")
    parser.add_argument("--ld-touch", choices=ldplayer9.TOUCH_MODES, default="auto",
                        help="雷电 9 分段触控，自动模式优先 Minitouch，初始化失败再尝试 MaaTouch")
    parser.add_argument("--no-hotkeys", action="store_true", help="禁用 D/X 快捷键，强制纯触控拖拽")
    parser.add_argument("--ui-scale", type=float, default=1.0, help="游戏 UI 缩放（1.0 或 0.9）")
    parser.add_argument(
        "--strategy",
        default=None,
        help="开局策略ID（留空自动优先复奏，未出现时顺延其他可用策略；如 band_bonus / band_amiya / band_ioleta / band_kjerag2）",
    )
    parser.add_argument(
        "--lock-strategy",
        action="store_true",
        help="锁定 --strategy 指定的人工开局策略（人工优先级高于 AI，未找到或被抢时暂停，绝不改选）",
    )
    parser.add_argument("--map", default=None, help="本局地图ID（如 m01 / m04 / m10 / m12）")
    parser.add_argument(
        "--avoid-covenants",
        default="",
        help="自动避开的核心阵营（逗号分隔，如「阿戈尔,伊比利亚」；默认不避开，传 none 显式清空）",
    )
    parser.add_argument(
        "--decision-mode", choices=tuple(DECISION_LABELS),
        help=argparse.SUPPRESS if only_alphaark else
             "ONNX 决策模式。model 保留原始模型动作（默认），assisted 使用规则辅助。转型接力仅支持 assisted",
    )
    parser.add_argument(
        "--brain",
        choices=["onnx"] if only_alphaark else ["onnx", *RULE_BRAIN_MODES, "teacher"],
        default="onnx",
        help=argparse.SUPPRESS if only_alphaark else
             f"决策引擎（onnx / rule 纯规则 / astra {ASTRA_LABEL} / nana {NANA_LABEL}，teacher 为 rule 兼容别名）",
    )
    parser.add_argument(
        "--model",
        choices=["alphaark"] if only_alphaark else None,
        default="models/best.onnx",
        help="ONNX 模型路径（支持十阵营 V7 如 models/ursus_v7_grid.onnx、models/best.onnx 或 auto 按Ban自动路由）",
    )
    parser.add_argument(
        "--focus-faction",
        default=None,
        help=argparse.SUPPRESS if only_alphaark else
             "纯规则模式专精阵营（留空为通才自动看 Ban 选阵，可选 乌萨斯/萨尔贡/卡西米尔/谢拉格/莱塔尼亚/炎/伊比利亚/维多利亚/叙拉古/阿戈尔）",
    )
    parser.add_argument(
        "--play-mode",
        choices=list(VALID_PLAY_MODES),
        default=PLAY_MODE_SOLO,
        help="对局模式：solo=单人默认（三选一与正常时序）/ coop=联机模式（6选项动态识别、低延时、禁进单人、按启用顺位直跑全策略）",
    )
    parser.add_argument(
        "--strategy-fallbacks",
        default="",
        help="联机只从此列表按顺序选策，留空使用模型默认列表。首选也须在列表中，如 band_bonus,band_amiya,band_ioleta",
    )
    parser.add_argument(
        "--no-model-handoff",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--no-auto-next", action="store_true", help="关闭打完自动返回主页并连开下一局")
    parser.add_argument("--info-source", choices=["auto", "vision", "packet"], default="auto", help="信息来源：auto=抓包新鲜时优先抓包（异常回退视觉）/ vision=纯视觉 / packet=优先抓包")
    parser.add_argument("--packet-ref-root", default=None, help="参考仓 arknights-live-ref 根目录（需含 data/ 协议映射表，也可用环境变量 STRONGHOLD_REF_ROOT）")
    args = parser.parse_args()
    if args.ld_touch != "auto" and args.device != "ldplayer9":
        parser.error("--ld-touch 请搭配 --device ldplayer9 使用")
    if args.adb_address:
        if args.device not in ("auto", "adb-generic", "ldplayer9"):
            parser.error("--adb-address 请搭配 --device adb-generic 或 ldplayer9 使用")
        if args.device == "auto":
            args.device = "adb-generic"
        try:
            args.adb_address = generic_adb.local_address(args.adb_address)
        except ValueError as exc:
            parser.error(str(exc))
        if args.device == "ldplayer9" and not args.adb_address.startswith("emulator-"):
            parser.error("雷电 9 请使用扫描列表中的 emulator-序列号，端口连接请改用 --device adb-generic")

    raw_avoid = (args.avoid_covenants or "").strip()
    if raw_avoid.lower() in ("", "none", "off", "false"):
        avoid_list: list[str] = []
    else:
        avoid_list = [x.strip() for x in raw_avoid.replace("，", ",").split(",") if x.strip()]

    mode = args.mode
    if mode == "menu":
        policy = "AlphaArk" if only_alphaark else "V7"
        print("\n============================================================")
        print(f"  🐱 《明日方舟·卫戍协议》{policy} 强化学习实机助手")
        print("============================================================")
        print("  [1] 画面与坐标一键自检（只看画面不点鼠标，首次必试）")
        print(f"  [2] 单回合演练预览（只打印 {policy} 决策，绝不点鼠标）")
        print("  [3] 单回合实机辅助（帮买牌摆阵，摆完等你手动点就绪）")
        print(f"  [4] 自动托管（{policy} 采购、摆阵和就绪，遇未识别界面请接管）")
        print("============================================================")
        choice = input("请输入数字选择模式 (1-4，默认 1): ").strip() or "1"
        mode = {"1": "check", "2": "dry", "3": "single", "4": "auto"}.get(choice, "check")

    return run_task(
        mode,
        prefer_device=args.device,
        adb_address=args.adb_address,
        ld_touch=args.ld_touch,
        prefer_hotkeys=not args.no_hotkeys,
        ui_scale=args.ui_scale,
        strategy_id=args.strategy,
        lock_strategy=bool(args.lock_strategy),
        strategy_fallbacks=args.strategy_fallbacks,
        allow_model_handoff=not args.no_model_handoff,
        play_mode=args.play_mode,
        map_id=args.map,
        avoid_covenants=avoid_list,
        brain_mode=args.brain,
        decision_mode=args.decision_mode,
        model_path=args.model,
        focus_faction=args.focus_faction,
        auto_next=not args.no_auto_next,
        info_source=args.info_source,
        packet_ref_root=args.packet_ref_root,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback

        traceback.print_exc()
        raise SystemExit(1)
