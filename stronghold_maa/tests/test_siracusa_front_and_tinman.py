"""Unit tests for Siracusa V23 R1-R14 Suzuran front-tile adjustment and Tin Man protection."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stronghold_maa.agent.alphaark_policy import (  # noqa: E402
    AlphaArkBrain,
    Choice,
    ID,
    Seat,
)
from stronghold_maa.agent.model_registry import SIRACUSA_V23_ID, VICTORIA_V1_ID  # noqa: E402
from stronghold_maa.agent.siracusa_front import (  # noqa: E402
    SiracusaFrontTables,
    adjust_siracusa_front,
)


def _op_meta(core=(), add=()):
    return SimpleNamespace(core_covenants=tuple(core), additional_covenants=tuple(add))


def _shop_card(name: str, price: int, kind: str = "operator", *, uncertain: bool = False, bought: bool = False):
    return SimpleNamespace(
        name=name,
        price=price,
        kind=kind,
        uncertain=uncertain,
        bought=bought,
        is_stand_in=False,
        canonical_name=name,
    )


class _DummyRunner:
    def __init__(self, handler):
        self._handler = handler

    def request(self, cmd: str, payload: dict):
        if cmd == "layout":
            return self._handler(payload)
        assert cmd == "rank"
        return self._handler(payload)


def _build_synthetic_tables() -> SiracusaFrontTables:
    bonds = {
        "siracusaShip": {"bondId": "siracusaShip", "name": "叙拉古", "thresholds": [{"count": 2}]},
        "investShip": {
            "bondId": "investShip",
            "name": "投资人",
            "thresholds": [{"count": 2}],
            "bb": {"count": 2, "layer": 100},
            "layerMilestones": [{"layer": 100}],
        },
        "swiftShip": {"bondId": "swiftShip", "name": "迅捷", "thresholds": [{"count": 2}]},
        "preciShip": {"bondId": "preciShip", "name": "精准", "thresholds": [{"count": 2}]},
    }
    garrisons = {
        "g_suz_a": {
            "garrisonId": "g_suz_a",
            "eventType": "SERVER_PREP_START",
            "effectKey": "SERVER_TRIGGER_ANOTHER",
            "bb": {},
            "bbStr": {"scope": "front", "event": "SERVER_GAIN"},
            "desc": "<进入休整期时>触发身前一格的其他干员的“获得时”类效果",
        },
        "g_suz_b": {
            "garrisonId": "g_suz_b",
            "eventType": "SERVER_PREP_START",
            "effectKey": "SERVER_TRIGGER_FRONT_COUNT",
            "bb": {"count": 2},
            "bbStr": {"event": "SERVER_GAIN"},
            "desc": "<进入休整期时>触发身前两格的其他干员的“获得时”类效果",
        },
        "g_tin_a": {
            "garrisonId": "g_tin_a",
            "eventType": "SERVER_GAIN",
            "effectKey": "SERVER_ADD_BOND",
            "bb": {"count": 4},
            "bbStr": {"bond": "investShip"},
            "desc": "<获得时>【投资人】层数+4",
        },
        "g_sir_a": {
            "garrisonId": "g_sir_a",
            "eventType": "SERVER_GAIN",
            "effectKey": "SERVER_ADD_BOND",
            "bb": {"count": 6},
            "bbStr": {"bond": "siracusaShip"},
            "desc": "<获得时>【叙拉古】层数+6",
        },
        "g_pallas_a": {
            "garrisonId": "g_pallas_a",
            "eventType": "SERVER_PREP_FIN",
            "effectKey": "SERVER_ADD_BOND_POSITION",
            "bb": {"count": 9},
            "bbStr": {"dir": "front"},
            "desc": "<休整期结束时>自身及身前一格干员已激活的盟约层数+9",
        },
    }
    chess = {
        "c_suz_a": {
            "chessId": "c_suz_a",
            "baseId": "c_suz_a",
            "goldenId": "c_suz_b",
            "name": "铃兰",
            "isGolden": False,
            "isDiy": False,
            "visible": True,
            "bonds": ["siracusaShip"],
            "garrisonIds": ["g_suz_a"],
        },
        "c_suz_b": {
            "chessId": "c_suz_b",
            "baseId": "c_suz_a",
            "name": "铃兰",
            "isGolden": True,
            "isDiy": False,
            "visible": True,
            "bonds": ["siracusaShip"],
            "garrisonIds": ["g_suz_b"],
        },
        "c_tin_a": {
            "chessId": "c_tin_a",
            "baseId": "c_tin_a",
            "name": "锡人",
            "isGolden": False,
            "isDiy": False,
            "visible": True,
            "bonds": ["investShip"],
            "garrisonIds": ["g_tin_a"],
        },
        "c_sr_a": {
            "chessId": "c_sr_a",
            "baseId": "c_sr_a",
            "name": "拉普兰德",
            "isGolden": False,
            "isDiy": False,
            "visible": True,
            "bonds": ["siracusaShip"],
            "garrisonIds": ["g_sir_a"],
        },
        "c_pal_a": {
            "chessId": "c_pal_a",
            "baseId": "c_pal_a",
            "name": "帕拉斯",
            "isGolden": False,
            "isDiy": False,
            "visible": True,
            "bonds": ["siracusaShip", "investShip"],
            "garrisonIds": ["g_pallas_a"],
        },
    }
    return SiracusaFrontTables.from_tables(chess=chess, garrisons=garrisons, bonds=bonds, items={})


def _make_brain(variant: str, runner_handler, *, avoid_covenants=(), keep_tinman: bool = True) -> AlphaArkBrain:
    brain = object.__new__(AlphaArkBrain)
    catalog_ops = {
        "锡人": _op_meta(add=("投资人",)),
        "山": _op_meta(add=("投资人",)),
        "凛御银灰": _op_meta(core=("谢拉格",), add=("灵巧", "投资人")),
        "可露希尔": _op_meta(add=("投资人",)),
        "老鲤": _op_meta(core=("炎",), add=("投资人",)),
        "拜松": _op_meta(core=("龙门",)),
        "拉普兰德": _op_meta(core=("叙拉古",)),
        "伺夜": _op_meta(core=("叙拉古",)),
        "铃兰": _op_meta(core=("叙拉古",)),
        "真理": _op_meta(core=("乌萨斯",)),
        "褐果": _op_meta(),
        "伊桑": _op_meta(),
    }
    brain.variant = variant
    brain.siracusa_keep_tinman = keep_tinman
    brain._siracusa_front_tables = None
    brain._siracusa_front_tables_loaded = False
    brain.avoid_covenants = set(avoid_covenants)
    brain.ops = set(catalog_ops)
    brain.gear = set()
    brain.env = SimpleNamespace(catalog=SimpleNamespace(operators=catalog_ops, maps={}))
    brain.runner = _DummyRunner(runner_handler)
    brain.advice_limits = None
    brain._last_econ_ranked = []
    brain._decision_history = []
    brain.last_decision = None
    brain.last_layout_rerank = None
    brain.last_layout = None
    brain._deferred_field_cells = set()
    brain.enable_battle_sim_rerank = False
    brain.upgrade_blocked_round = None
    brain.fielded = set()
    brain.links = {}
    brain.custom_preset = False
    brain.stand_in_map = {}
    brain._unsupported_ops = set()
    brain.supported_maps = frozenset({"m03"})
    return brain


def _make_seat_and_state(
    *,
    rnd: int = 5,
    money: int = 6,
    promo: bool = False,
    board=(),
    bench=(),
    shop_cards=None,
    hand_full: bool = False,
    cap: int = 5,
    remaining_deploy: int = 2,
    tiles=None,
    map_id: str = "m03",
):
    shop_cards = shop_cards or {}
    q = dict(
        round=rnd,
        map=map_id,
        band="band_gain",
        hp=100,
        level=2,
        money=money,
        upgrade=6,
        free=0,
        frozen=False,
        cap=cap,
        bans=[],
        layers={},
        seed=123,
        promo=promo,
        board=[],
        bench=[],
        unknown_bench=[],
        bag=[],
        unknown_bag=[],
        shop=[],
        steps=0,
    )
    if tiles is not None:
        q["tiles"] = tiles
    seat = Seat(q)
    seat.layout_control = SimpleNamespace(defer_placement_enabled=lambda: False)
    for row in board:
        seat.add("board", dict(row), display_name=row["name"])
    for row in bench:
        seat.add("bench", dict(row), display_name=row["name"])
    for pos, card in sorted(shop_cards.items()):
        idx = len(q["shop"])
        q["shop"].append({"name": card.name, "kind": card.kind, "price": card.price})
        seat.slots[idx] = pos
    st = SimpleNamespace(
        shop_cards=shop_cards,
        hand_full=hand_full,
        refresh_cost=1,
        upgrade_cost=6,
        frozen=False,
        remaining_deploy=remaining_deploy,
        is_ready=False,
        is_battle=False,
    )
    return seat, st


class TestSiracusaFrontAdjustment(unittest.TestCase):
    def test_step1_in_place_turn_faces_adjacent_server_gain_unit(self):
        tables = _build_synthetic_tables()
        allowed = {(c, r) for c in range(7) for r in range(4)}
        seat_state = {
            "round": 6,
            "level": 3,
            "bans": [],
            "layers": {},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "拉普兰德", "elite": False},
            ],
        }
        plan = [
            {"uid": 101, "cell": [2, 1], "dir": "left"},
            {"uid": 102, "cell": [3, 1], "dir": "right"},
        ]
        adj, info = adjust_siracusa_front(tables, seat_state, plan, allowed, lambda _u, _c: True)
        self.assertIsNotNone(info)
        self.assertTrue(info["moved"])
        self.assertEqual(info["steps"], [1])
        self.assertEqual(info["worth"], [0.0, 6.0, 6.0])
        self.assertEqual(info["next"]["siracusa"], 6.0)
        by_uid = {row["uid"]: row for row in adj}
        self.assertEqual(by_uid[101]["cell"], [2, 1])
        self.assertEqual(by_uid[101]["dir"], "right")
        self.assertEqual(by_uid[102]["cell"], [3, 1])
        # Input plan must not be mutated
        self.assertEqual(plan[0]["dir"], "left")

    def test_respects_terrain_legality_when_swapping(self):
        tables = _build_synthetic_tables()
        allowed = {(c, r) for c in range(7) for r in range(4)}
        high_ground = {(2, 1)}
        seat_state = {
            "round": 6,
            "level": 3,
            "bans": [],
            "layers": {},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "拉普兰德", "elite": False},
            ],
        }
        plan = [
            {"uid": 101, "cell": [1, 1], "dir": "right"},
            {"uid": 102, "cell": [4, 2], "dir": "right"},
        ]

        # Melee operator 102 cannot move onto high-ground (2, 1), so Suzuran must move behind 102 (step 3)
        def _cell_legal(uid: int, cell: tuple[int, int]) -> bool:
            if uid == 102 and cell in high_ground:
                return False
            return True

        adj, info = adjust_siracusa_front(tables, seat_state, plan, allowed, _cell_legal)
        self.assertIsNotNone(info)
        self.assertTrue(info["moved"])
        self.assertGreater(info.get("illegal", 0), 0)
        by_uid = {row["uid"]: row for row in adj}
        self.assertNotIn(tuple(by_uid[102]["cell"]), high_ground)
        self.assertEqual(by_uid[101]["cell"], [3, 2])
        self.assertEqual(by_uid[101]["dir"], "right")
        self.assertEqual(info["steps"], [3])

    def test_elite_suzuran_reaches_two_tiles_ahead(self):
        tables = _build_synthetic_tables()
        allowed = {(c, r) for c in range(7) for r in range(4)}
        seat_state = {
            "round": 8,
            "level": 4,
            "bans": [],
            "layers": {},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": True},
                {"uid": 102, "name": "拉普兰德", "elite": False},
                {"uid": 103, "name": "锡人", "elite": False},
            ],
        }
        plan = [
            {"uid": 101, "cell": [1, 1], "dir": "left"},
            {"uid": 102, "cell": [2, 1], "dir": "right"},
            {"uid": 103, "cell": [3, 1], "dir": "right"},
        ]
        adj, info = adjust_siracusa_front(tables, seat_state, plan, allowed, lambda _u, _c: True)
        self.assertIsNotNone(info)
        self.assertTrue(info["moved"])
        self.assertEqual(info["steps"], [1])
        self.assertEqual(info["next"]["siracusa"], 6.0)
        # investShip is not active (only 1 investShip unit), so 4 * 0.5 = 2.0 worth added
        self.assertEqual(info["next"]["other"], 4.0)
        self.assertEqual(info["worth"][1], 8.0)
        self.assertEqual(adj[0]["dir"], "right")

    def test_positional_tradeoff_keeps_pallas_alignment(self):
        tables = _build_synthetic_tables()
        allowed = {(c, r) for c in range(7) for r in range(4)}
        # Pallas (104) faces right toward Suzuran (101) giving huge active positional layers
        # Turning Suzuran down or swapping breaks/retains Pallas; if Suzuran swaps out of Pallas's front, loss > gain
        seat_state = {
            "round": 8,
            "level": 4,
            "bans": [],
            "layers": {},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "锡人", "elite": False},
                {"uid": 104, "name": "帕拉斯", "elite": False},
            ],
        }
        plan = [
            {"uid": 104, "cell": [1, 1], "dir": "right"},  # faces 101 at (2,1)
            {"uid": 101, "cell": [2, 1], "dir": "right"},  # faces empty (3,1)
            {"uid": 102, "cell": [5, 3], "dir": "right"},  # far away, investShip active -> +8 worth
        ]
        # Moving 102 to (3,1) doesn't break Pallas -> allowed; moving 101 away breaks Pallas (worth -9).
        # With step 2 moving 102 to (3,1), Pallas stays intact AND Suzuran hits 102!
        adj, info = adjust_siracusa_front(tables, seat_state, plan, allowed, lambda _u, _c: True)
        self.assertIsNotNone(info)
        self.assertTrue(info["moved"])
        by_uid = {row["uid"]: row for row in adj}
        self.assertEqual(by_uid[101]["cell"], [2, 1])  # Suzuran stayed in front of Pallas
        self.assertEqual(by_uid[102]["cell"], [3, 1])  # Tin Man moved in front of Suzuran
        self.assertEqual(info["own"][0], info["own"][1])

    def test_positional_tradeoff_refuses_worse_move(self):
        tables = _build_synthetic_tables()
        # Restrict allowed cells so only moving Suzuran away from Pallas could trigger 102
        allowed = {(1, 1), (2, 1), (4, 1), (5, 1)}
        seat_state = {
            "round": 8,
            "level": 4,
            "bans": [],
            "layers": {},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "锡人", "elite": False},
                {"uid": 104, "name": "帕拉斯", "elite": False},
            ],
        }
        plan = [
            {"uid": 104, "cell": [1, 1], "dir": "right"},
            {"uid": 101, "cell": [2, 1], "dir": "right"},
            {"uid": 102, "cell": [5, 1], "dir": "right"},
        ]
        # Keep Pallas (104) fixed at (1,1), Suzuran (101) can only align with 102 by leaving (2,1)
        # Leaving (2,1) loses 9 positional layers (Suzuran's 1 active bond * 9), gaining only 4 (2*0.5? investShip active=2 units -> 8!)
        # Wait: active bonds are siracusaShip (101, 104) and investShip (102, 104) -> 2 active bonds!
        # Tin Man gives +4 * 2 (investShip repeat) = +8, Pallas loses 9 -> total = 8 + (own_new - own_old) = 8 - 9 = -1 <= 0
        adj, info = adjust_siracusa_front(
            tables,
            seat_state,
            plan,
            allowed,
            lambda u, c: (u != 104 or c == (1, 1)),
        )
        self.assertIsNotNone(info)
        self.assertFalse(info["moved"])
        self.assertEqual(info["steps"], [0])
        self.assertEqual(adj, plan)

    def test_invest_ship_active_doubles_gain_worth(self):
        tables = _build_synthetic_tables()
        allowed = {(c, r) for c in range(7) for r in range(4)}
        seat_state = {
            "round": 6,
            "level": 3,
            "bans": [],
            "layers": {"investShip": 10},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "锡人", "elite": False},
                {"uid": 104, "name": "帕拉斯", "elite": False},
            ],
        }
        plan = [
            {"uid": 101, "cell": [2, 1], "dir": "left"},
            {"uid": 102, "cell": [3, 1], "dir": "right"},
            {"uid": 104, "cell": [6, 3], "dir": "up"},
        ]
        _, info = adjust_siracusa_front(tables, seat_state, plan, allowed, lambda _u, _c: True)
        self.assertIsNotNone(info)
        self.assertTrue(info["moved"])
        # investShip active -> repeat=2 -> 4 * 2 = 8.0
        self.assertEqual(info["next"]["other"], 8.0)
        self.assertEqual(info["worth"][1], 8.0)

    def test_r15_is_untouched(self):
        tables = _build_synthetic_tables()
        allowed = {(c, r) for c in range(7) for r in range(4)}
        seat_state = {
            "round": 15,
            "level": 6,
            "bans": [],
            "layers": {},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "拉普兰德", "elite": False},
            ],
        }
        plan = [
            {"uid": 101, "cell": [2, 1], "dir": "left"},
            {"uid": 102, "cell": [3, 1], "dir": "right"},
        ]
        adj, info = adjust_siracusa_front(tables, seat_state, plan, allowed, lambda _u, _c: True)
        self.assertIsNotNone(info)
        self.assertFalse(info["moved"])
        self.assertEqual(info["steps"], [])
        self.assertEqual(adj, plan)

    def test_bench_investors_activate_invest_ship_and_scale_suzuran_worth(self):
        tables = _build_synthetic_tables()
        allowed = {(c, r) for c in range(7) for r in range(4)}
        plan = [
            {"uid": 101, "cell": [2, 1], "dir": "left"},
            {"uid": 102, "cell": [3, 1], "dir": "right"},
        ]

        # 1) 1 board 锡人 + 1 bench 帕拉斯 activates investShip (2x at <100 layers)
        seat_2x = {
            "round": 6,
            "level": 3,
            "bans": [],
            "layers": {"investShip": 20},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "锡人", "elite": False},
            ],
            "bench": [
                {"uid": 201, "name": "帕拉斯", "elite": False},
            ],
        }
        _, info_2x = adjust_siracusa_front(tables, seat_2x, plan, allowed, lambda _u, _c: True)
        self.assertIsNotNone(info_2x)
        self.assertTrue(info_2x["moved"])
        self.assertEqual(info_2x["next"]["other"], 8.0)
        self.assertEqual(info_2x["worth"][1], 8.0)

        # 2) At >=100 investShip layers, repeat scales to 3x
        seat_3x = {**seat_2x, "layers": {"investShip": 100}}
        _, info_3x = adjust_siracusa_front(tables, seat_3x, plan, allowed, lambda _u, _c: True)
        self.assertIsNotNone(info_3x)
        self.assertTrue(info_3x["moved"])
        self.assertEqual(info_3x["next"]["other"], 12.0)
        self.assertEqual(info_3x["worth"][1], 12.0)

        # 3) Duplicate copy of the same Investor (baseId) on board + bench must NOT double-count
        seat_dup = {
            **seat_2x,
            "bench": [{"uid": 202, "name": "锡人", "elite": False}],
        }
        _, info_dup = adjust_siracusa_front(tables, seat_dup, plan, allowed, lambda _u, _c: True)
        self.assertIsNotNone(info_dup)
        self.assertTrue(info_dup["moved"])
        self.assertEqual(info_dup["next"]["other"], 4.0)
        self.assertEqual(info_dup["worth"][1], 2.0)

        # 4) Tradeoff: at 100 layers, 3x gain (12.0) outweighs losing Pallas's 1-active-bond buff (9.0)
        tradeoff_allowed = {(1, 1), (2, 1), (4, 1), (5, 1)}
        tradeoff_plan = [
            {"uid": 104, "cell": [1, 1], "dir": "right"},
            {"uid": 101, "cell": [2, 1], "dir": "right"},
            {"uid": 102, "cell": [5, 1], "dir": "right"},
        ]
        # Only 1 siracusaShip on board? 104 (siracusaShip, investShip) + 101 (siracusaShip) = siracusaShip active
        # Add bench investor? We put 104+102 on board so investShip active -> Pallas sees 101's 1 active bond = 9
        # Actually use a synthetic second unit with non-siracusa active bond; here Pallas is fixed at (1,1).
        # With bench 帕拉斯 already on board, check direct board/bench separation with numeric thresholds too.
        num_tables = SiracusaFrontTables.from_tables(
            chess=tables.chess,
            garrisons=tables.garrisons,
            bonds={
                **tables.bonds,
                "investShip": {
                    "bondId": "investShip",
                    "name": "投资人",
                    "activeType": "ALL",
                    "thresholds": [3],
                    "bb": {"count": 2, "layer": 0},
                    "layerMilestones": [{"layer": 100}],
                },
            },
            items={},
        )
        # Need 3 distinct investors with numeric threshold [3]; 2 on board + 0 on bench -> inactive (1x)
        seat_need3_miss = {
            "round": 6,
            "level": 3,
            "bans": [],
            "layers": {"investShip": 100},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "锡人", "elite": False},
            ],
            "bench": [
                {"uid": 201, "name": "帕拉斯", "elite": False},
            ],
        }
        _, info_miss = adjust_siracusa_front(num_tables, seat_need3_miss, plan, allowed, lambda _u, _c: True)
        self.assertEqual(info_miss["worth"][1], 2.0)

        # Verify the tradeoff case explicitly where moving Suzuran away from Pallas loses 9 < 12 (3x)
        # Keep 104 fixed at (1,1); use a custom 3x scenario with only 1 bench investor activating 3x:
        seat_tradeoff = {
            "round": 8,
            "level": 4,
            "bans": [],
            "layers": {"investShip": 100},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "锡人", "elite": False},
                {"uid": 104, "name": "帕拉斯", "elite": False},
            ],
            "bench": [],
        }
        adj_t, info_t = adjust_siracusa_front(
            tables, seat_tradeoff, tradeoff_plan, tradeoff_allowed, lambda u, c: (u != 104 or c == (1, 1))
        )
        self.assertIsNotNone(info_t)
        self.assertTrue(info_t["moved"])
        self.assertEqual(info_t["worth"][1], 12.0)
        self.assertEqual(adj_t[1]["cell"], [4, 1])

    def test_non_deck_bond_on_bench_does_not_activate(self):
        tables = _build_synthetic_tables()
        allowed = {(c, r) for c in range(7) for r in range(4)}
        seat_state = {
            "round": 6,
            "level": 3,
            "bans": [],
            "layers": {},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "拉普兰德", "elite": False},
            ],
            "bench": [],
        }
        # Only 101 (siracusaShip) and 102 (siracusaShip) on board -> active (6.0).
        # Move 102 to a non-siracusa gain unit? Replace 102 with 锡人 (investShip) and put 拉普兰德 on bench:
        # 101 has siracusaShip on board, bench has 帕拉斯 (siracusaShip, investShip).
        # siracusaShip must remain INACTIVE (only 1 on board), while investShip activates (102+bench 帕拉斯).
        seat_bench_sr = {
            "round": 6,
            "level": 3,
            "bans": [],
            "layers": {},
            "board": [
                {"uid": 101, "name": "铃兰", "elite": False},
                {"uid": 102, "name": "拉普兰德", "elite": False},
            ],
            "bench": [],
        }
        # Remove siracusaShip from 101 via custom chess table to isolate 拉普兰德 on board + 帕拉斯 on bench
        custom_chess = {
            **tables.chess,
            "c_suz_a": {**tables.chess["c_suz_a"], "bonds": []},
        }
        custom_tables = SiracusaFrontTables.from_tables(
            chess=custom_chess,
            garrisons=tables.garrisons,
            bonds=tables.bonds,
            items={},
        )
        seat_bench_sr["bench"] = [{"uid": 201, "name": "帕拉斯", "elite": False}]
        plan = [
            {"uid": 101, "cell": [2, 1], "dir": "left"},
            {"uid": 102, "cell": [3, 1], "dir": "right"},
        ]
        _, info = adjust_siracusa_front(custom_tables, seat_bench_sr, plan, allowed, lambda _u, _c: True)
        self.assertIsNotNone(info)
        self.assertTrue(info["moved"])
        # 拉普兰德 gives 6 siracusaShip, which is INACTIVE (bench 帕拉斯 must NOT activate siracusaShip) -> worth 3.0
        self.assertEqual(info["next"]["siracusa"], 6.0)
        self.assertEqual(info["worth"][1], 3.0)

    def test_brain_layout_applies_front_adjustment_only_when_eligible(self):
        tables = _build_synthetic_tables()
        tiles_list = [[c, r, False] for c in range(7) for r in range(4)]
        mp_tiles = {
            (c, r): SimpleNamespace(is_high=False, is_sealed_ground=False, special_terrain="")
            for c in range(7) for r in range(4)
        }
        raw_plan = [
            {"uid": 101, "cell": [2, 1], "dir": "left"},
            {"uid": 102, "cell": [3, 1], "dir": "right"},
        ]

        def _make_unit_spec(name: str):
            return SimpleNamespace(
                name=name,
                range_offsets=((1, 0),),
                skill_range_offsets=(),
                is_melee=False,
                place_on_ranged=False,
            )

        def _attach_brain(variant: str, reply_extra=None):
            def _layout_handler(_q):
                out = {"plan": [dict(r, cell=list(r["cell"])) for r in raw_plan]}
                if reply_extra:
                    out.update(reply_extra)
                return out

            brain = _make_brain(variant, _layout_handler)
            brain._siracusa_front_tables = tables
            brain._siracusa_front_tables_loaded = True
            brain.env.catalog.maps = {"m03": SimpleNamespace(tiles=mp_tiles)}
            brain._mirror_unit = lambda ident: SimpleNamespace(to_combat_spec=lambda: _make_unit_spec(ident["name"]))
            return brain

        board = [
            {"uid": 101, "name": "铃兰", "elite": False, "items": [], "cell": [2, 1], "dir": "left"},
            {"uid": 102, "name": "拉普兰德", "elite": False, "items": [], "cell": [3, 1], "dir": "right"},
        ]

        # 1) Eligible siracusa_v23 R6 adjusts facing and updates brain._placed
        b_ok = _attach_brain(SIRACUSA_V23_ID)
        seat_ok, _ = _make_seat_and_state(rnd=6, board=board, tiles=tiles_list)
        reply = b_ok.layout(seat_ok)
        self.assertIn("front", reply)
        self.assertTrue(reply["front"]["moved"])
        self.assertEqual(reply["plan"][0]["dir"], "right")
        self.assertEqual(b_ok._placed[0].facing, "right")

        # 2) Non-siracusa_v23 untouched
        b_other = _attach_brain(ID)
        seat_other, _ = _make_seat_and_state(rnd=6, board=board, tiles=tiles_list)
        reply_other = b_other.layout(seat_other)
        self.assertNotIn("front", reply_other)
        self.assertEqual(reply_other["plan"][0]["dir"], "left")

        # 3) Existing reply["front"] untouched
        b_pre = _attach_brain(SIRACUSA_V23_ID, reply_extra={"front": {"moved": False, "source": "engine"}})
        seat_pre, _ = _make_seat_and_state(rnd=6, board=board, tiles=tiles_list)
        reply_pre = b_pre.layout(seat_pre)
        self.assertEqual(reply_pre["front"]["source"], "engine")
        self.assertEqual(reply_pre["plan"][0]["dir"], "left")

        # 4) Single-unit incoming field untouched
        b_inc = _attach_brain(SIRACUSA_V23_ID)
        b_inc.runner = _DummyRunner(lambda _q: {"plan": [{"uid": 102, "cell": [4, 1], "dir": "right"}]})
        seat_inc, _ = _make_seat_and_state(
            rnd=6,
            board=[board[0]],
            bench=[{"uid": 102, "name": "拉普兰德", "elite": False, "items": [], "slot": 0}],
            tiles=tiles_list,
        )
        reply_inc = b_inc.layout(seat_inc, incoming=102)
        self.assertNotIn("front", reply_inc)


class TestSiracusaKeepTinMan(unittest.TestCase):
    def test_siracusa_r5_force_buys_tinman_over_refresh_and_end(self):
        ranked = [
            {"kind": "refresh", "logit": 2.0},
            {"kind": "end", "logit": 1.0},
            {"kind": "buy", "idx": 0, "price": 3, "logit": -1.5},
        ]
        brain = _make_brain(
            SIRACUSA_V23_ID,
            lambda _q: {"phase": "econ", "ranked": ranked, "value": 0.1, "tokens": 10},
        )
        seat, st = _make_seat_and_state(
            rnd=5,
            money=6,
            board=[{"uid": 201, "name": "拉普兰德", "elite": False, "items": [], "cell": [1, 1], "dir": "right"}],
            shop_cards={3: _shop_card("锡人", 3)},
        )
        choice = brain.decide(seat, st, ready_review_pct=50)
        self.assertEqual(choice.kind, "buy")
        self.assertEqual(choice.slot, 3)
        self.assertIn("锡人", choice.label)
        self.assertIn("[叙拉古留锡人]", brain.last_decision["reason"])

    def test_unverified_or_mispriced_tinman_does_not_interrupt_refresh(self):
        ranked = [
            {"kind": "refresh", "logit": 2.0},
            {"kind": "buy", "idx": 0, "price": 3, "logit": 1.5},
            {"kind": "end", "logit": 1.0},
        ]
        for card in (_shop_card("锡人", 4), _shop_card("锡人", 3, uncertain=True),
                     _shop_card("锡人", 3, bought=True)):
            with self.subTest(card=card):
                brain = _make_brain(
                    SIRACUSA_V23_ID,
                    lambda _q: {"phase": "econ", "ranked": ranked, "value": 0.1, "tokens": 10},
                )
                seat, st = _make_seat_and_state(rnd=5, money=6, board=[], shop_cards={3: card})
                self.assertEqual(brain.decide(seat, st).kind, "refresh")

    def test_non_siracusa_does_not_override(self):
        ranked = [
            {"kind": "refresh", "logit": 2.0},
            {"kind": "buy", "idx": 0, "price": 3, "logit": -1.5},
        ]
        for variant in (VICTORIA_V1_ID, ID):
            with self.subTest(variant=variant):
                brain = _make_brain(
                    variant,
                    lambda _q: {"phase": "econ", "ranked": ranked, "value": 0.1, "tokens": 10},
                )
                seat, st = _make_seat_and_state(
                    rnd=5,
                    money=6,
                    board=[{"uid": 201, "name": "拉普兰德", "elite": False, "items": [], "cell": [1, 1], "dir": "right"}],
                    shop_cards={3: _shop_card("锡人", 3)},
                )
                choice = brain.decide(seat, st)
                self.assertEqual(choice.kind, "refresh")

    def test_siracusa_blocks_selling_single_tinman_and_falls_through(self):
        ranked = [
            {"kind": "sell", "uid": 301, "logit": 3.0},
            {"kind": "end", "logit": 1.0},
        ]
        brain = _make_brain(
            SIRACUSA_V23_ID,
            lambda _q: {"phase": "econ", "ranked": ranked, "value": 0.0, "tokens": 10},
        )
        seat, st = _make_seat_and_state(
            rnd=6,
            money=2,
            board=[{"uid": 201, "name": "拉普兰德", "elite": False, "items": [], "cell": [1, 1], "dir": "right"}],
            bench=[{"uid": 301, "name": "锡人", "elite": False, "items": [], "slot": 2}],
        )
        blocked_msg = brain._candidate(ranked[0], seat, st, set(), set(), True)
        self.assertIsInstance(blocked_msg, str)
        self.assertIn("叙拉古留锡人保护", blocked_msg)
        # field/bench move must remain allowed
        choice_field = brain._candidate(
            {"kind": "field", "uid": 301}, seat, st, set(), set(), True, check_only=True
        )
        self.assertIsInstance(choice_field, Choice)
        choice = brain.decide(seat, st)
        self.assertEqual(choice.kind, "end")

    def test_siracusa_does_not_force_buy_second_tinman(self):
        ranked = [
            {"kind": "refresh", "logit": 2.0},
            {"kind": "buy", "idx": 0, "price": 3, "logit": -1.0},
        ]
        brain = _make_brain(
            SIRACUSA_V23_ID,
            lambda _q: {"phase": "econ", "ranked": ranked, "value": 0.0, "tokens": 10},
        )
        seat, st = _make_seat_and_state(
            rnd=5,
            money=6,
            board=[{"uid": 201, "name": "拉普兰德", "elite": False, "items": [], "cell": [1, 1], "dir": "right"}],
            bench=[{"uid": 301, "name": "锡人", "elite": False, "items": [], "slot": 2}],
            shop_cards={3: _shop_card("锡人", 3)},
        )
        choice = brain.decide(seat, st)
        self.assertEqual(choice.kind, "refresh")

    def test_siracusa_allows_selling_extra_tinman_when_owning_two(self):
        ranked = [{"kind": "sell", "uid": 301, "logit": 3.0}]
        brain = _make_brain(
            SIRACUSA_V23_ID,
            lambda _q: {"phase": "econ", "ranked": ranked, "value": 0.0, "tokens": 10},
        )
        seat, st = _make_seat_and_state(
            rnd=6,
            money=2,
            board=[{"uid": 201, "name": "拉普兰德", "elite": False, "items": [], "cell": [1, 1], "dir": "right"}],
            bench=[
                {"uid": 301, "name": "锡人", "elite": False, "items": [], "slot": 2},
                {"uid": 302, "name": "锡人", "elite": False, "items": [], "slot": 3},
            ],
        )
        choice = brain.decide(seat, st)
        self.assertEqual(choice.kind, "sell")

    def test_siracusa_with_three_other_investors_neither_forces_buy_nor_blocks_sell(self):
        others = [
            {"uid": 201, "name": "山", "elite": False, "items": [], "cell": [1, 1], "dir": "right"},
            {"uid": 202, "name": "可露希尔", "elite": False, "items": [], "cell": [2, 1], "dir": "right"},
            {"uid": 203, "name": "老鲤", "elite": False, "items": [], "cell": [3, 1], "dir": "right"},
        ]
        ranked_buy = [
            {"kind": "refresh", "logit": 2.0},
            {"kind": "buy", "idx": 0, "price": 3, "logit": -1.0},
        ]
        brain_buy = _make_brain(
            SIRACUSA_V23_ID,
            lambda _q: {"phase": "econ", "ranked": ranked_buy, "value": 0.0, "tokens": 10},
        )
        seat_b, st_b = _make_seat_and_state(
            rnd=8, money=6, board=others, shop_cards={3: _shop_card("锡人", 3)}
        )
        self.assertEqual(brain_buy.decide(seat_b, st_b).kind, "refresh")

        ranked_sell = [{"kind": "sell", "uid": 301, "logit": 3.0}]
        brain_sell = _make_brain(
            SIRACUSA_V23_ID,
            lambda _q: {"phase": "econ", "ranked": ranked_sell, "value": 0.0, "tokens": 10},
        )
        seat_s, st_s = _make_seat_and_state(
            rnd=8,
            money=6,
            board=others,
            bench=[{"uid": 301, "name": "锡人", "elite": False, "items": [], "slot": 1}],
        )
        self.assertEqual(brain_sell.decide(seat_s, st_s).kind, "sell")

    def test_banned_investors_never_override_a_refresh_or_protect_a_sale(self):
        ranked = [{"kind": "refresh", "logit": 2.0},
                  {"kind": "buy", "idx": 0, "price": 3, "logit": 1.5}]
        brain = _make_brain(
            SIRACUSA_V23_ID,
            lambda _q: {"phase": "econ", "ranked": ranked, "value": 0.1, "tokens": 10},
        )
        for ban in ("投资人", "investShip"):
            with self.subTest(ban=ban):
                seat, st = _make_seat_and_state(rnd=5, money=6, board=[], shop_cards={3: _shop_card("锡人", 3)})
                seat.state["bans"] = [ban]
                self.assertEqual(brain.decide(seat, st).kind, "refresh")
                self.assertIsNone(brain._siracusa_tinman_sell_guard(seat.state, {"name": "锡人"}))

    def test_avoid_investor_or_flag_false_disables_buy_and_protect(self):
        for kwargs in ({"avoid_covenants": ("投资人",)}, {"keep_tinman": False}):
            with self.subTest(kwargs=kwargs):
                ranked_buy = [
                    {"kind": "refresh", "logit": 2.0},
                    {"kind": "buy", "idx": 0, "price": 3, "logit": -1.0},
                ]
                brain_b = _make_brain(
                    SIRACUSA_V23_ID,
                    lambda _q: {"phase": "econ", "ranked": ranked_buy, "value": 0.0, "tokens": 10},
                    **kwargs,
                )
                seat_b, st_b = _make_seat_and_state(
                    rnd=5,
                    money=6,
                    board=[{"uid": 201, "name": "拉普兰德", "elite": False, "items": [], "cell": [1, 1], "dir": "right"}],
                    shop_cards={3: _shop_card("锡人", 3)},
                )
                self.assertEqual(brain_b.decide(seat_b, st_b).kind, "refresh")

                ranked_sell = [{"kind": "sell", "uid": 301, "logit": 3.0}]
                brain_s = _make_brain(
                    SIRACUSA_V23_ID,
                    lambda _q: {"phase": "econ", "ranked": ranked_sell, "value": 0.0, "tokens": 10},
                    **kwargs,
                )
                seat_s, st_s = _make_seat_and_state(
                    rnd=5,
                    money=6,
                    board=[{"uid": 201, "name": "拉普兰德", "elite": False, "items": [], "cell": [1, 1], "dir": "right"}],
                    bench=[{"uid": 301, "name": "锡人", "elite": False, "items": [], "slot": 1}],
                )
                self.assertEqual(brain_s.decide(seat_s, st_s).kind, "sell")

    def test_promo_bench_sale_skips_protected_single_tinman(self):
        def _handler(payload):
            if payload.get("promo"):
                return {"phase": "offer", "ranked": [{"kind": "offer", "idx": 0, "logit": 1.0}]}
            return {
                "phase": "econ",
                "ranked": [
                    {"kind": "sell", "uid": 301, "logit": 3.0},  # 锡人
                    {"kind": "sell", "uid": 302, "logit": 2.0},  # 褐果
                ],
            }

        brain = _make_brain(SIRACUSA_V23_ID, _handler)
        bench = [
            {"uid": 301, "name": "锡人", "elite": False, "items": [], "slot": 0},
            {"uid": 302, "name": "褐果", "elite": False, "items": [], "slot": 1},
        ] + [
            {"uid": 303 + k, "name": "拜松", "elite": True, "items": [], "slot": 2 + k}
            for k in range(8)
        ]
        seat, st = _make_seat_and_state(
            rnd=7,
            money=3,
            promo=True,
            hand_full=True,
            board=[{"uid": 201, "name": "拉普兰德", "elite": False, "items": [], "cell": [1, 1], "dir": "right"}],
            bench=bench,
            shop_cards={3: _shop_card("山", 0)},
        )
        res = brain.promo_bench_sale(seat, st, locked=(), blocked=())
        self.assertIsNotNone(res)
        sold, pick = res
        self.assertEqual(sold["name"], "褐果")
        self.assertEqual(pick.kind, "offer")


if __name__ == "__main__":
    unittest.main(verbosity=2)
