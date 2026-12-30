"""Three free candidates can rotate while the selected slot has the same name."""
from dataclasses import replace
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.main import _AutoInputStopped, _CardChangedBeforeTouch
from agent.packet_fast import PacketMatchState
from agent.packet_receipts import PendingReceipt
from test_live_guards import game, _r3_purchase
from test_recruit_refill import frame, event


def offer(variant="confirmed"):
    names = ["云迹", "诗怀雅", "真理"]
    new = ["云迹", "余", "风絮"]
    def cards(rows):
        return [dict(slot=i, name=n, price=0, kind="operator", bought=False)
                for i, n in enumerate(rows, 3)]
    base = dict(frame(), source_msg=306, in_promo_pick=True, shop_cards=cards(names))
    post = dict(base, shop_cards=cards(new), bench=base["bench"] + [
        dict(slot=6, name="云迹", kind="operator", entity_id=93, occupied=True, elite=False, equip_items=[])])
    if variant == "same":
        post["shop_cards"] = cards(names)
    elif variant == "unrelated":
        post["bench"][-1]["name"] = "余"
    elif variant == "no_bench":
        post["bench"] = base["bench"]
    elif variant == "uncertain":
        post["shop_cards"][2]["uncertain"] = True
    elif variant == "cost":
        post["shop_cards"][2]["price"] = 3
    elif variant == "missing":
        post["shop_cards"].pop()
    elif variant == "partial":
        post.pop("inventory_observed")
    elif variant == "foreign":
        post["my_seat"] = 2
    elif variant == "gold":
        post["money"] = 5
    elif variant == "later":
        post["round_num"] += 1
    elif variant == "preview":
        post["source_msg"] = 327
    s = PacketMatchState()
    s.apply_event(event(base, 1))
    pending = PendingReceipt(s, "buy", slot=3, name=names[0])
    msg = event(post, 2)
    s.apply_event(msg)
    return pending.matches(msg, s)


def test_same_slot_name_on_next_page_needs_bench_and_changed_options():
    assert offer()


@pytest.mark.parametrize("why", [
    "same", "unrelated", "no_bench", "cost", "uncertain", "missing", "partial",
    "foreign", "gold", "later", "preview",
])
def test_page_change_or_bench_alone_is_not_a_receipt(why):
    assert not offer(why)


def triple(game):
    purchase, normal, selected, _ = _r3_purchase(game, slot=3, promo=True, price=0)
    purchase.state.shop_cards = {3: purchase.card, 4: replace(purchase.card, slot=4, name="真理"),
                                 5: replace(purchase.card, slot=5, name="余")}
    return purchase, normal, selected


@pytest.mark.parametrize("change", ["changed", "missing", "cost", "uncertain", "same"])
def test_confirm_rechecks_the_other_two_cards(game, change):
    p, frame, selected = triple(game)
    owner, _, fake = game
    cards = p.state.shop_cards.copy()
    if change == "missing":
        cards.pop(5)
    elif change == "changed":
        cards[4] = replace(cards[4], name="诗怀雅")
    elif change == "cost":
        cards[5] = replace(cards[5], price=1)
    elif change == "uncertain":
        cards[4] = replace(cards[4], uncertain=True)
    view = replace(p.state, shop_cards=cards)
    owner.read_live_state = Mock(return_value=view)
    owner.vision.read_state = Mock(return_value=view)
    owner.vision._purchase_card_rect = Mock(return_value=Obj(x=0, y=0, w=2000, h=2000))
    p.context = object()
    if change == "same":
        assert p._promo_card_still_same(frame)
        p._verify_ocr_reward(frame, confirming=False)
    else:
        assert not p._promo_card_still_same(frame)
        with pytest.raises(_CardChangedBeforeTouch):
            p._verify_ocr_reward(frame, confirming=False)
        with pytest.raises(_AutoInputStopped):
            p._verify_ocr_reward(selected, confirming=True)
    assert not fake.clicks
