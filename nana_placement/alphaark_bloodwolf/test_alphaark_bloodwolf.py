"""
AlphaArk · 血狼破军无复奏多策略版 单元测试与交付后实机工作台集成验收。
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_WS = _HERE.parent.parent
_MAA = _WS / "stronghold_maa"
for _p in (_HERE, _MAA):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bloodwolf_reward import (  # noqa: E402
    BAND_CN,
    BONDS,
    IDX_INVEST,
    IDX_MIRA,
    IDX_VISI,
    TY_BOND,
    TY_GLOBAL,
    compute_bloodwolf_reward,
    extract_game_telemetry,
    summarize_telemetry,
)


class TestAlphaArkBloodwolf(unittest.TestCase):
    def test_multiband_token_schema_and_reward_direction(self) -> None:
        """验证 13 列策略嵌入表、非复奏策略池、遥测解析以及血狼奖励单调性。"""
        from agent.alphaark_policy import BLOODWOLF_BANDS

        self.assertEqual(len(BLOODWOLF_BANDS), 14)
        self.assertNotIn("band_bonus", BLOODWOLF_BANDS)
        for bid in BLOODWOLF_BANDS:
            self.assertIn(bid, BAND_CN)

        # 若已交付 models/alphaark_bloodwolf/econ-v0.3.0.json，校验真实导出的 13 列 off 表
        spec_p = _MAA / "models" / "alphaark_bloodwolf" / "econ-v0.3.0.json"
        if spec_p.is_file():
            spec = json.loads(spec_p.read_text(encoding="utf-8"))
            self.assertEqual(len(spec["off"]), 5)
            self.assertEqual(len(spec["off"][0]), 13)
            self.assertGreaterEqual(int(spec["off"][0][12]), 0)

        # 构造 2 步伪造 13 列 Token：Step 0 (R10 L5 18g 20HP), Step 1 (R12 L6 32g 4HP 三电表)
        ti = np.zeros((2 * 4, 13), dtype=np.int16)
        tf = np.zeros((2 * 4, 32), dtype=np.float16)
        toff = np.array([0, 4, 8], dtype=np.int64)

        ti[0, 0] = TY_GLOBAL
        ti[0, 12] = 1
        tf[0, 0] = 10.0 / 14.0
        tf[0, 1] = 18.0 / 20.0
        tf[0, 2] = 20.0 / 40.0
        tf[0, 3] = 5.0 / 6.0
        tf[0, 6] = 10.0 / 16.0

        ti[4, 0] = TY_GLOBAL
        ti[4, 12] = 1
        tf[4, 0] = 12.0 / 14.0
        tf[4, 1] = 32.0 / 20.0
        tf[4, 2] = 4.0 / 40.0
        tf[4, 3] = 6.0 / 6.0
        tf[4, 6] = 16.0 / 16.0
        for k, (bidx, lay) in enumerate(((IDX_INVEST, 120.0), (IDX_VISI, 110.0), (IDX_MIRA, 100.0)), start=1):
            ti[4 + k, 0] = TY_BOND
            ti[4 + k, 1] = bidx + 1
            tf[4 + k, 0] = 3.0 / 6.0
            tf[4 + k, 1] = 1.0
            tf[4 + k, 3] = lay / 100.0

        g_god = {
            "seed": 1, "band": "band_cannot", "start": 0, "n": 2,
            "real": {"win": True, "hid": True, "hcl": True, "dead": False, "round": 15, "fa": 1.0, "hc": 1.0, "hidSum": 560.0, "faSec": 35.0, "faRem": 0.7, "hcSec": 40.0, "hcRem": 0.66},
        }
        tel_god = extract_game_telemetry(g_god, ti=ti, tf=tf, toff=toff)
        self.assertEqual(tel_god["band"], "band_cannot")
        self.assertTrue(tel_god["lv6"])
        self.assertEqual(tel_god["lv6_round"], 12)
        self.assertAlmostEqual(tel_god["peak_gold"], 32.0, delta=0.5)
        self.assertAlmostEqual(tel_god["min_hp"], 4.0, delta=0.5)
        self.assertEqual(tel_god["trinity_count"], 3)

        r_god = compute_bloodwolf_reward(tel_god, "gambler_multiband_v1")
        tel_lv4 = dict(
            tel_god, hcl=False, hc=0.0, hcSec=None, hcRem=None, hid=False, hidSum=260.0,
            max_lv=4, lv5=False, lv6=False, lv6_round=0, peak_gold=12.0, min_hp=25.0,
            total_refreshes=8.0, inv_active=False, inv_max_layers=0.0, fs_active=False,
            fs_max_layers=0.0, mir_active=False, mir_max_layers=0.0, trinity_count=0,
        )
        r_lv4 = compute_bloodwolf_reward(tel_lv4, "gambler_multiband_v1")
        tel_die = dict(
            tel_god, win=False, hid=False, hcl=False, dead=True, round=9, fa=0.0, hc=0.0,
            faSec=None, hcSec=None, hidSum=0.0,
        )
        r_die = compute_bloodwolf_reward(tel_die, "gambler_multiband_v1")

        self.assertTrue(all(math.isfinite(x) for x in (r_god, r_lv4, r_die)))
        self.assertGreater(r_god, r_lv4 + 40.0)
        self.assertGreater(r_lv4, r_die + 5.0)
        self.assertEqual(BONDS[IDX_INVEST], "investShip")
        summary = summarize_telemetry([tel_god, tel_lv4], preset="gambler_multiband_v1")
        self.assertIn("band_cannot", summary["by_band"])

    def test_bloodwolf_policy_rejects_band_bonus_and_picks_non_bonus(self) -> None:
        """验证血狼版开局选策绝不选复奏（band_bonus），并按优先级选中非复奏策略。"""
        from agent.alphaark_policy import BLOODWOLF_BANDS, BLOODWOLF_ID, AlphaArkBrain
        from agent.alphaark_runtime import AlphaArkError

        class _StubRunner:
            def request(self, op, state=None):
                if op == "status":
                    return {"econ": "0.3.0"}
                if op == "catalog":
                    return {"operators": ["拜松", "霜叶"], "items": ["盟约之币"]}
                raise AssertionError(op)

        bw = AlphaArkBrain(runner=_StubRunner(), variant=BLOODWOLF_ID)
        self.assertNotIn("band_bonus", BLOODWOLF_BANDS)
        # 只有复奏时必须拒绝！
        with self.assertRaises(AlphaArkError):
            bw.predict_opening_strategy(["band_bonus"])
        # 同时有复奏和非复奏时必须忽略复奏，选中高优先非复奏策略！
        picked, _ = bw.predict_opening_strategy(["band_bonus", "band_cannot", "band_damaztic"])
        self.assertEqual(picked, "band_damaztic")

    def test_delivered_bloodwolf_runtime_and_multiband_rank(self) -> None:
        """验证原版与血狼版双引擎均通过 SHA-256 校验，且新版 13 列 alphaark_cpu.exe 可在多策略下正常推理。"""
        bw_dir = _MAA / "models" / "alphaark_bloodwolf"
        if not (bw_dir / "manifest.json").is_file():
            self.skipTest("models/alphaark_bloodwolf 尚未交付")

        from agent.alphaark_runtime import alphaark_status, bloodwolf_runtime, bloodwolf_status

        orig = alphaark_status()
        self.assertTrue(orig.get("available"), f"原版 AlphaArk 被意外破坏: {orig}")
        bw = bloodwolf_status()
        self.assertTrue(bw.get("available"), f"血狼版 AlphaArk 校验失败: {bw}")

        try:
            st = bloodwolf_runtime.request("status")
            self.assertEqual(st.get("econ"), "0.3.0")
            cat = bloodwolf_runtime.request("catalog")
            self.assertGreater(len(cat.get("operators", [])), 80)
            # 用多个不同非复奏策略向 13 列 alphaark_cpu.exe 发真实 rank 推理请求
            vals = {}
            for band in ("band_cannot", "band_lmlee", "band_damaztic", "band_sarkazb"):
                q = {
                    "round": 3, "map": "m01", "band": band, "hp": 25, "level": 2, "money": 10,
                    "upgrade": 5, "free": 0, "frozen": False, "cap": 8, "bans": [], "layers": {},
                    "seed": 123, "promo": False, "steps": 0, "buys": 0, "sells": 0, "refreshes": 0,
                    "froze": False, "fielded": [], "benched": [], "linked": [], "links": [],
                    "board": [], "bench": [], "bag": [], "width": 4,
                    "shop": [
                        {"idx": 0, "kind": "operator", "name": "拜松"},
                        {"idx": 3, "kind": "equipment", "name": "盟约之币"},
                    ],
                }
                res = bloodwolf_runtime.request("rank", q)
                self.assertEqual(res.get("phase"), "econ")
                self.assertTrue(res.get("ranked"))
                vals[band] = float(res["value"])
            # 确认不同策略的独立嵌入确实产生了差异化估值
            self.assertGreater(len({round(v, 5) for v in vals.values()}), 1, f"不同策略估值完全相同: {vals}")
        finally:
            bloodwolf_runtime.close()

    def test_damaztic_reward_novelty_and_crowd_damping(self) -> None:
        """验证变形者集群专精奖励的 EMA 逆频新颖度、动态垄断阻尼与留包扣分单调性。"""
        from damaztic_reward import MorphDiversityTracker, compute_damaztic_reward

        tracker = MorphDiversityTracker(decay=0.88)
        # 模拟 2 轮更新后 op_monopoly 垄断 20% 份额、op_rare 仅 1%
        tracker.updates = 5
        tracker.ema_op_share = {"op_monopoly": 0.20, "op_rare1": 0.01, "op_rare2": 0.01}
        tracker.ema_bond_share = {"skillfulShip": 0.25, "leithanienShip": 0.05, "sargonShip": 0.04}

        base_tel = {
            "seed": 42, "band": "band_damaztic", "win": True, "hid": True, "hcl": True, "dead": False,
            "round": 15, "fa": 1.0, "hc": 1.0, "hidSum": 850.0, "faSec": 28.0, "faRem": 0.72,
            "hcSec": 36.0, "hcRem": 0.65, "max_lv": 6, "lv5": True, "lv6": True, "lv6_round": 11,
            "peak_gold": 28.0, "min_hp": 12.0, "total_refreshes": 30.0,
            "inv_active": False, "inv_max_layers": 0.0,
            "fs_active": True, "fs_max_layers": 110.0,
            "mir_active": True, "mir_max_layers": 100.0,
            "trinity_count": 2, "active_covenants": 7,
            "morph_worn_board": 2, "morph_bag_left": 0, "morph_unpaired_board": 0,
            "morph_paired_fresh": 2, "morph_distinct_carriers": 2,
            "morph_t56_carriers": 2, "morph_t6_carriers": 1,
        }
        tel_diverse = dict(
            base_tel,
            morph_carrier_records=[
                {"base_id": "op_rare1", "name": "稀有六星A", "disp_name": "稀有六星A", "tier": 6, "is_golden": False, "fresh_bonds": ["leithanienShip"], "partners": []},
                {"base_id": "op_rare2", "name": "稀有五星B", "disp_name": "稀有五星B", "tier": 5, "is_golden": False, "fresh_bonds": ["sargonShip"], "partners": []},
            ],
            morph_fresh_bonds=["leithanienShip", "sargonShip"],
        )
        tel_monopoly = dict(
            base_tel,
            morph_distinct_carriers=1,
            morph_t56_carriers=1,
            morph_t6_carriers=0,
            morph_carrier_records=[
                {"base_id": "op_monopoly", "name": "垄断干员", "disp_name": "垄断干员", "tier": 4, "is_golden": False, "fresh_bonds": ["skillfulShip"], "partners": []},
            ],
            morph_fresh_bonds=["skillfulShip"],
        )
        tel_bag_waste = dict(tel_monopoly, morph_bag_left=2, morph_unpaired_board=1)
        tel_loss = dict(tel_monopoly, win=False, hcl=False, dead=True, round=10, fa=0.0, hc=0.0)

        r_div = compute_damaztic_reward(tel_diverse, "damaztic_apex_v3", tracker)
        r_mon = compute_damaztic_reward(tel_monopoly, "damaztic_apex_v3", tracker)
        r_bag = compute_damaztic_reward(tel_bag_waste, "damaztic_apex_v3", tracker)
        r_los = compute_damaztic_reward(tel_loss, "damaztic_apex_v3", tracker)

        self.assertGreater(r_div, r_mon + 10.0)
        self.assertGreater(r_mon, r_bag + 2.0)
        self.assertGreater(r_bag, r_los + 30.0)

    def test_damaztic_meters_v5_rewards_high_fs_mir_and_early_dual_meter(self) -> None:
        """验证 damaztic_meters_v5 对远见/奇迹高叠层、R7早开与双电表协同的严格胜率门控单调性。"""
        from damaztic_reward import compute_damaztic_reward

        base_tel = {
            "seed": 99, "band": "band_damaztic", "win": True, "hid": True, "hcl": True, "dead": False,
            "round": 15, "fa": 1.0, "hc": 1.0, "hidSum": 920.0, "faSec": 26.0, "faRem": 0.74,
            "hcSec": 34.0, "hcRem": 0.68, "max_lv": 6, "lv5": True, "lv6": True, "lv6_round": 11,
            "peak_gold": 22.0, "min_hp": 14.0, "total_refreshes": 42.0,
            "inv_active": False, "inv_max_layers": 0.0,
            "trinity_count": 2, "active_covenants": 7,
            "morph_worn_board": 3, "morph_bag_left": 0, "morph_unpaired_board": 0,
            "morph_paired_fresh": 3, "morph_distinct_carriers": 3,
            "morph_t56_carriers": 2, "morph_t6_carriers": 1,
            "morph_carrier_records": [
                {"base_id": "op_a", "name": "A", "disp_name": "A", "tier": 6, "is_golden": False, "fresh_bonds": ["leithanienShip"], "partners": []},
                {"base_id": "op_b", "name": "B", "disp_name": "B", "tier": 5, "is_golden": False, "fresh_bonds": ["sargonShip"], "partners": []},
                {"base_id": "op_c", "name": "C", "disp_name": "C", "tier": 3, "is_golden": False, "fresh_bonds": ["preciShip"], "partners": []},
            ],
            "morph_fresh_bonds": ["leithanienShip", "sargonShip", "preciShip"],
        }
        tel_mega = dict(
            base_tel,
            fs_active=True, fs_max_layers=160.0, fs_first_round=5,
            mir_active=True, mir_max_layers=150.0, mir_first_round=4,
        )
        tel_low = dict(
            base_tel,
            fs_active=True, fs_max_layers=20.0, fs_first_round=11,
            mir_active=True, mir_max_layers=35.0, mir_first_round=10,
        )
        tel_dead = dict(tel_mega, win=False, hcl=False, dead=True, round=10, fa=0.0, hc=0.0)

        r_mega = compute_damaztic_reward(tel_mega, "damaztic_meters_v5")
        r_low = compute_damaztic_reward(tel_low, "damaztic_meters_v5")
        r_dead = compute_damaztic_reward(tel_dead, "damaztic_meters_v5")
        self.assertGreater(r_mega, r_low + 45.0)
        self.assertGreater(r_low, r_dead + 40.0)

    def test_damaztic_policy_locks_band_damaztic(self) -> None:
        """验证变形者集群专精版严格锁定 band_damaztic，不接受复奏或其他策略。"""
        from agent.alphaark_policy import DAMAZTIC_BAND, DAMAZTIC_ID, AlphaArkBrain
        from agent.alphaark_runtime import AlphaArkError

        class _StubRunner:
            def request(self, op, state=None):
                if op == "status":
                    return {"econ": "0.3.0"}
                if op == "catalog":
                    return {"operators": ["拜松", "霜叶"], "items": ["盟约之币"]}
                raise AssertionError(op)

        dm = AlphaArkBrain(runner=_StubRunner(), variant=DAMAZTIC_ID)
        self.assertEqual(dm.env.strategy_id, DAMAZTIC_BAND)
        picked, _ = dm.predict_opening_strategy(["band_bonus", "band_harold", "band_damaztic"])
        self.assertEqual(picked, DAMAZTIC_BAND)
        with self.assertRaises(AlphaArkError):
            dm.predict_opening_strategy(["band_bonus", "band_harold", "band_cannot"])

    def test_delivered_damaztic_runtime_and_three_way_isolation(self) -> None:
        """验证三版 AlphaArk 引擎全部通过 SHA-256 校验且相互隔离，变形者集群引擎可正常推理。"""
        dm_dir = _MAA / "models" / "alphaark_damaztic"
        if not (dm_dir / "manifest.json").is_file():
            self.skipTest("models/alphaark_damaztic 尚未交付")

        from agent.alphaark_runtime import (
            alphaark_status,
            bloodwolf_status,
            damaztic_runtime,
            damaztic_status,
        )

        self.assertTrue(alphaark_status().get("available"))
        self.assertTrue(bloodwolf_status().get("available"))
        self.assertTrue(damaztic_status().get("available"))

        try:
            st = damaztic_runtime.request("status")
            self.assertEqual(st.get("econ"), "0.3.0")
            q = {
                "round": 4, "map": "m01", "band": "band_damaztic", "hp": 25, "level": 3, "money": 12,
                "upgrade": 6, "free": 0, "frozen": False, "cap": 8, "bans": [], "layers": {},
                "seed": 456, "promo": False, "steps": 0, "buys": 0, "sells": 0, "refreshes": 0,
                "froze": False, "fielded": [], "benched": [], "linked": [], "links": [],
                "board": [], "bench": [], "bag": [], "width": 5,
                "shop": [
                    {"idx": 0, "kind": "operator", "name": "拜松"},
                    {"idx": 4, "kind": "equipment", "name": "盟约之币"},
                ],
            }
            res = damaztic_runtime.request("rank", q)
            self.assertEqual(res.get("phase"), "econ")
            self.assertTrue(res.get("ranked"))
        finally:
            damaztic_runtime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
