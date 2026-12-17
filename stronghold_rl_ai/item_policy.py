"""Buying decision for an otherwise discarded offer. Only observes current, legal shop state."""
from __future__ import annotations
from env import ACT_BUY_START, ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE, ACT_REFRESH
from recruitment import TARGET_ITEMS, first_covenant, choose_recruitment_target

LEAVE = frozenset({ACT_REFRESH, ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE})

def opportunity(env, action, mask, *, units=None):
    if (action not in LEAVE or env.in_placement_phase or env.in_strategy_pick
            or env.in_promo_shop or env.frozen or env.done or not mask[action]):
        return None
    for c in env.shop:
        slot = ACT_BUY_START + c.slot
        if (c.kind != "equipment" or c.name not in TARGET_ITEMS or c.bought
                or c.eq_spec is None or c.eq_spec.name != c.name or not (0 <= slot < len(mask)) or not mask[slot]):
            continue
        price = env._effective_card_price(c)
        if price > env.money:
            continue
        holder = choose_recruitment_target(env, c.name, env._all_units() if units is None else units)
        if holder is None:
            continue
        bond = first_covenant(holder)
        event = dict(item=c.name, rnd=env.round_num, level=env.level, money=env.money, price=price,
                     count=env._covenant_counts().get(bond,0), action=action)
        return slot, event
    return None
