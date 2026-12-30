"""Shared opening choices. No weight, device or live state is loaded here."""
from __future__ import annotations

from collections.abc import Iterable, Callable
from functools import lru_cache

from .model_registry import (
    ALPHAARK_BLOODWOLF_ID, ALPHAARK_CARRY_V2_ID, ALPHAARK_V040_ID, CARRY_V4_PREFERRED,
    COMMUNITY_NATIVE_PREFERRED, FIXED_OPENINGS, METAV3_SPLIT_D2_ID,
    UNIVERSAL_ALPHAARK_IDS,
)
from .model_router import (
    CORE_BOND_ID_TO_NAME, BriefingDecision, bond_display_name, choose_briefing_group, normalize_bond_key,
)


@lru_cache(maxsize=1)
def _catalog():
    from .strategy_catalog import load_strategy_catalog
    return {s.id: s for s in load_strategy_catalog()}


def all_openings(seed: Iterable[str]) -> tuple[str, ...]:
    """Keep the tested order first, then the other passives and finally skills."""
    catalog = _catalog()
    offered = sorted(catalog, key=lambda sid: (
        catalog[sid].strategy_type != "passive", sid != "band_closeout", catalog[sid].sort_id,
    ))
    return tuple(dict.fromkeys((*seed, *offered)))


def preferred(model: str) -> tuple[str, ...]:
    if model == ALPHAARK_BLOODWOLF_ID:
        return ("band_bonus", "band_amiya", "band_ioleta", "band_sarkazb", "band_weakness", "band_harold")
    if model == ALPHAARK_CARRY_V2_ID:
        return ("band_bonus", "band_amiya")
    return COMMUNITY_NATIVE_PREFERRED.get(model) or CARRY_V4_PREFERRED.get(model, ("band_bonus",))


SPECIALIZATION = {k: CORE_BOND_ID_TO_NAME[v.bond_id] for k, v in FIXED_OPENINGS.items()}


def excludes_specialist(model: str, banned: Iterable[str], avoid: Iterable[str] = ()) -> bool:
    pair = FIXED_OPENINGS.get(model)
    return bool(pair and any(normalize_bond_key(k) == pair.bond_id for k in (*banned, *avoid)))


def blocked_openings(banned: Iterable[str], *, coop: bool) -> set[str]:
    from .strategy_catalog import BOND_ID_TO_COVENANT
    banned = {BOND_ID_TO_COVENANT.get(b, b) for b in banned}
    return {s.id for s in _catalog().values()
            if (s.coop_only and not coop) or s.linked_cov in banned}


def installed(model: str) -> bool:
    """Probe the local manifest only. The actual runner revalidates on startup."""
    from pathlib import Path
    from .weight_bank import check_base
    try:
        check_base(model, Path(__file__).resolve().parents[1] / "models" / model, force=False)
        return True
    except (OSError, RuntimeError, ValueError, KeyError):
        return False


def parse_priority(raw) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        raw = [s.strip() for s in raw.split(",")]
    if not isinstance(raw, (tuple, list)) or len(raw) > 3 or any(
        not isinstance(k, str) or k not in UNIVERSAL_ALPHAARK_IDS for k in raw
    ):
        raise ValueError("请从可用原生模型中选择最多三个备选")
    return tuple(dict.fromkeys(raw))


def replacement(model: str, available: Iterable[str], unavailable: set[str], banned: set[str],
                *, allowed: bool, priority=(), avoid=(), check: Callable[[str], bool] | None = None,
                confirmed=False) -> tuple[str, str] | None:
    """Only switch on confirmed exclusions. Missing portraits can be on another page.

    Caller supplies already recognized usable strategies in user priority order.
    Never switch to a model which merely has *some other* preferred strategy.
    """
    if not allowed or model not in UNIVERSAL_ALPHAARK_IDS:
        return None
    from .strategy_catalog import BOND_ID_TO_COVENANT
    disabled = {BOND_ID_TO_COVENANT.get(item, item) for item in banned}
    excluded = disabled | {BOND_ID_TO_COVENANT.get(item, item) for item in avoid}
    if SPECIALIZATION.get(model) not in excluded and not set(preferred(model)) <= unavailable:
        return None
    check = check or installed
    explicit = parse_priority(priority)
    candidates = explicit or tuple(dict.fromkeys((ALPHAARK_V040_ID, METAV3_SPLIT_D2_ID, *UNIVERSAL_ALPHAARK_IDS)))
    visible = [sid for sid in available if sid not in unavailable]
    complete = set(BOND_ID_TO_COVENANT.values()).issuperset(disabled) and (confirmed or len(disabled) == 5)
    choices = []
    for order, candidate in enumerate(candidates):
        if candidate == model:
            continue
        bond = SPECIALIZATION.get(candidate)
        if bond and (bond in excluded or not complete):
            continue
        for rank, sid in enumerate(visible):
            if sid in preferred(candidate):
                choices.append(((order, rank) if explicit else (rank, order), candidate, sid))
                break
    for _, candidate, sid in sorted(choices):
        if check(candidate):
            return candidate, sid
    return None


def fallback_briefing(model: str, groups, *, highlighted_idx: int, coop: bool,
                      enabled, priority, avoid) -> BriefingDecision | None:
    """Keep a compatible fallback faction. Only the later verified pick commits a handoff."""
    pair = FIXED_OPENINGS.get(model)
    if not pair:
        return None
    preferred_models = parse_priority(priority)
    positions = {key: i for i, key in enumerate(preferred_models)}
    avoid_ids = {normalize_bond_key(k) for k in avoid}
    ready = lru_cache(maxsize=None)(installed)
    choices = []
    for idx in (highlighted_idx, 1 - highlighted_idx):
        dec = choose_briefing_group(groups, highlighted_idx=idx)
        disabled = set(dec.disabled_bonds)
        if pair.bond_id not in disabled | avoid_ids:
            continue
        unavailable = blocked_openings(disabled, coop=coop) | {pair.strategy_id}
        candidate = replacement(model, enabled, unavailable, disabled, allowed=True,
                                priority=preferred_models, avoid=avoid, check=ready, confirmed=True)
        if not candidate:
            continue
        other, sid = candidate
        other_pair = FIXED_OPENINGS.get(other)
        target = other_pair.bond_id if other_pair else ""
        rank = (positions.get(other, 0), enabled.index(sid), len(avoid_ids.intersection(dec.kept_bonds)))
        reason = f"固定主盟约「{bond_display_name(pair.bond_id)}」不可用，选第 {idx + 1} 组，核实策略后换模"
        choices.append((rank, BriefingDecision(idx, target, dec.kept_bonds, dec.disabled_bonds, "", "", reason)))
    return min(choices, key=lambda entry: entry[0])[1] if choices else None
