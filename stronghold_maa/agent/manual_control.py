"""Shared workbench/agent semantics for the control file. Writers hold control_lock."""
from __future__ import annotations

import json
from pathlib import Path

from .alphaark_ready import ready_review_settings
from .alphaark_sim_rerank import (
    normalize_battle_sim_level, normalize_battle_sim_preference, normalize_defer_placement,
)
from .coop_emotes import emote_settings
from .runtime import DEFAULT_FORCE_CONTINUE


RESUME_COMMANDS = frozenset({"click_ready", "force_continue_now"})
_FLAGS = {
    "paused": False,
    "pause_before_ready": False,
    "force_continue": DEFAULT_FORCE_CONTINUE,
    "auto_equip": True,
    "auto_commander_skill": True,
    "auto_pick_reward": True,
    "auto_pick_strategy": True,
    "click_inspect_uncertain": True,
}


def pause_automation(state: dict) -> None:
    """接管撤销较早的放行指令，保留人工纠正的顺序。"""
    state.update(paused=True, pause_confirmed=False)
    state["pending_commands"] = [
        item for item in state.get("pending_commands", ())
        if isinstance(item, dict) and item.get("cmd") not in RESUME_COMMANDS
    ]


def manual_settings(raw: dict, *, board_default: str) -> dict:
    """Build fresh lists and settings on every call, including when no file exists."""
    state = {key: bool(raw.get(key, default)) for key, default in _FLAGS.items()}
    verify = str(raw.get("board_verify_mode") or "").strip().lower()
    priority = raw.get("equip_priority_ops")
    commands = raw.get("pending_commands")
    if isinstance(raw.get("match_loop"), dict):
        state["match_loop"] = raw["match_loop"]
    return {
        **state,
        "pause_confirmed": state["paused"] and raw.get("pause_confirmed") is True,
        "vision_ai_enabled": True,
        "block_risky_fallbacks": raw.get("block_risky_fallbacks") is not False,
        "auto_sell_muelsyse": raw.get("auto_sell_muelsyse", True) is True,
        "battle_sim_rerank": raw.get("battle_sim_rerank", True) is True,
        "battle_sim_level": normalize_battle_sim_level(raw.get("battle_sim_level")),
        "battle_sim_preference": normalize_battle_sim_preference(raw.get("battle_sim_preference")),
        "defer_placement_after_econ": normalize_defer_placement(raw.get("defer_placement_after_econ")),
        "coop_emotes": emote_settings(raw.get("coop_emotes")),
        **ready_review_settings(raw),
        "board_verify_mode": verify if verify in ("full", "high_risk") else board_default,
        "equip_priority_ops": [str(x).strip() for x in priority if str(x).strip()] if isinstance(priority, list) else [],
        "pending_commands": [c for c in commands if isinstance(c, dict)] if isinstance(commands, list) else [],
    }


def read_control(path: Path, previous: dict, *, board_default: str) -> dict:
    try:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            # Standalone CLI normally starts without a control file.
            if previous.get("paused"):
                raise
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("控制设置必须是对象")
        return manual_settings(raw, board_default=board_default)
    except (OSError, ValueError):
        # A failed read cannot replay a command or confirm an unobserved pause.
        return {**manual_settings({}, board_default=board_default), **previous,
                "pending_commands": [], "control_unavailable": True, "pause_confirmed": False}
