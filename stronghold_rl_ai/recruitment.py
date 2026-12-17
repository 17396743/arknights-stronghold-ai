"""Target selection shared by the simulator and live equipment placement.

The item decides the draw mechanism. The player may choose a recipient, never
the resulting random operator. Ethan's sale follows a separate most-common rule.
"""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Sequence
from env import RECRUITMENT_ITEMS as TARGET_ITEMS, TWO_MERGE_ELITE_OPS, UNSELECTABLE_COVENANTS

if TYPE_CHECKING:
    from env import StrongholdRLEnv, UnitInst


def first_covenant(unit: UnitInst) -> str | None:
    # Keep the catalog order, independently of whether the team has activated the bond.
    bonds = unit.spec.all_covenants
    return bonds[0] if bonds else None


def rank_recruitment_targets(env: StrongholdRLEnv, item: str, units: Sequence[UnitInst], *,
                             focus: str | None = None,
                             elite: bool = False,
                             priority: Sequence[str] | None = None) -> list[UnitInst]:
    """Return a stable ordering of legal recipients without mutating the roster or RNG.

    Explicit equipment priority comes first, then an available dedicated faction.
    In free mode prefer bonds close to a threshold and draws that can form an elite.
    The shop and live board may contain names missing from the shadow roster, so
    eligibility is evaluated only on the actual recipient list passed by the caller.
    """
    if item not in TARGET_ITEMS or not units:
        return []
    focus = focus or env.focus_faction
    preference = {}
    for name in priority or ():
        if name.strip():
            preference.setdefault(name.strip(), -len(preference))
    counts = env._covenant_counts()
    stages = dict(env._active_covenants(counts))
    owned = {u.spec.name for u in env._all_units()}
    copies = Counter(u.spec.name for u in env._all_units() if not u.elite)
    scores = {}
    ranked = []
    for u in units:
        bond = first_covenant(u)
        if not bond or bond in UNSELECTABLE_COVENANTS:
            continue
        if bond not in scores:
            pool = env._recruitment_pool_for_bond(bond)
            if not pool or (item == "简易通讯机" and not env._can_fit_communicator(pool, elite=elite)):
                scores[bond] = None
            else:
                n = counts.get(bond, 0)
                core = bond in env.catalog.core_covenants
                after = dict(env._active_covenants({**counts, bond: n+1}))
                close = after.get(bond, 0) > stages.get(bond, 0)
                # Estimate usefulness using only the available cards, never peek at a draw.
                total = sum(env._pool_remaining(op.name) for op in pool)
                fresh = sum(env._pool_remaining(op.name) for op in pool if op.name not in owned)
                merge = sum(env._pool_remaining(op.name) for op in pool
                            if copies[op.name] >= (1 if op.name in TWO_MERGE_ELITE_OPS else 2))
                scores[bond] = (bond == focus, core and close and fresh > 0, core and n >= 3,
                                close and fresh > 0, merge / total, n, fresh / total,
                                env.layers.get(bond, 0))
        if scores[bond] is not None:
            ranked.append(((preference.get(u.spec.name, -len(preference)-1), scores[bond]), u))
    ranked.sort(key=lambda entry: entry[0], reverse=True)
    return [u for _, u in ranked]


def choose_recruitment_target(env: StrongholdRLEnv, item: str,
                              units: Sequence[UnitInst]) -> UnitInst | None:
    targets = rank_recruitment_targets(env, item, units)
    return targets[0] if targets else None
