"""
M2 离线单元测试（2.8.01 出池过滤、三主题/冻结增强、装备整备遮挡过滤、HP/盟约/问号回合、
归一化检测框、详情栏蓝血条/精锐/已穿戴装备解析、安全关闭详情栏）。
全部使用合成图像与 Mock OCR，不依赖实机与第三方参考目录。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

MAA_ROOT = Path(__file__).resolve().parents[1]
if str(MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_ROOT))

from agent.actions import NativeMaaActions
from agent.geometry import PixelPoint, PixelRect, StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.vision import (
    CardNameMatcher,
    DetailPanelReading,
    LiveScreenState,
    OcrBox,
    ShopSlotReading,
    StrongholdVision,
    _clean_text,
    _enhance_frozen_red_channel,
)


class _DummyJob:
    def wait(self):
        return self


class _MockTouchController:
    def __init__(self, image: np.ndarray):
        self.image = image
        self.clicks: list[tuple[int, int]] = []

    def post_click(self, x: int, y: int):
        self.clicks.append((int(x), int(y)))
        return _DummyJob()

    def post_screencap(self):
        return self

    def wait(self):
        return self

    def get(self) -> np.ndarray:
        return self.image


class TestVision2801(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = resolve_data_dir()
        cls.geo = StrongholdGeometry(cls.data_dir)

    def test_2801_card_matcher_pool_filter_and_new_ops(self) -> None:
        """M2-1: 验证 2.8.01 新干员识别与商店出池/赠送干员精确拦截。"""
        matcher = CardNameMatcher(self.data_dir)

        # 全集模式（详情栏/记忆）：2.8.01 新干员与出池/赠送干员均可识别
        for name in ("截云", "诗怀雅", "镜匠", "乌有", "矩", "暴躁铁皮", "Pith（优等生）", "Pith"):
            res = matcher.match_with_confidence(name, in_shop_only=False)
            self.assertIsNotNone(res, f"全集模式应识别 {name}")
            self.assertEqual(res[0], name)

        # 商店在池模式：新干员与普通 Pith 可命中，出池与赠送卡必须返回 None（含带价签/括号变形）
        for in_pool in ("截云", "诗怀雅", "镜匠", "Pith", "5 Pith", "3费 Pith"):
            res = matcher.match_with_confidence(in_pool, in_shop_only=True)
            self.assertIsNotNone(res, f"商店池应保留 {in_pool}")
            self.assertEqual(res[0], "Pith" if "Pith" in in_pool else in_pool)

        blocked_variants = (
            "乌有",
            "矩",
            "暴躁铁皮",
            "Pith（优等生）",
            "5 Pith（优等生）",
            "4 乌有",
            "Pith(优等声)",
            "Pith（优等牛）",
            "Pith（优等",
            "Pith优生",
            "5 Pith(优等声)",
        )
        for blocked in blocked_variants:
            self.assertIsNone(matcher.match_with_confidence(blocked, in_shop_only=True), f"商店池应拦截 {blocked}")
            self.assertIsNone(matcher.match(blocked, in_shop_only=True))

        # 18 个单字干员在双侧价签/数字噪声下全量兼容 + 非干员反例不误伤
        one_char_ops = ("W", "令", "余", "夕", "宴", "山", "年", "望", "林", "煌", "矩", "砾", "遥", "锏", "阿", "陈", "黍", "黑")
        for op in one_char_ops:
            res_full = matcher.match_with_confidence(f"4 {op} 5", in_shop_only=False)
            self.assertIsNotNone(res_full, f"全集模式应识别单字干员噪声 4 {op} 5")
            self.assertEqual(res_full[0], op)
        for op_in_pool in ("W", "令", "余", "夕", "宴", "山", "年", "望", "林", "煌", "砾", "遥", "锏", "阿", "陈", "黍", "黑"):
            res_shop = matcher.match_with_confidence(f"4 {op_in_pool} 5", in_shop_only=True)
            self.assertIsNotNone(res_shop, f"商店池应识别单字干员噪声 4 {op_in_pool} 5")
            self.assertEqual(res_shop[0], op_in_pool)

        res_cu = matcher.match_with_confidence("3 铜 6", in_shop_only=True)
        self.assertIsNotNone(res_cu)
        self.assertEqual(res_cu[0], "锏")
        res_xi = matcher.match_with_confidence("4 夕 5", in_shop_only=True)
        self.assertIsNotNone(res_xi)
        self.assertEqual(res_xi[0], "夕")
        res_jian = matcher.match_with_confidence("3 锏 6", in_shop_only=True)
        self.assertIsNotNone(res_jian)
        self.assertEqual(res_jian[0], "锏")
        self.assertIsNone(matcher.match_with_confidence("4 矩 5", in_shop_only=True))
        res_ju_full = matcher.match_with_confidence("4 矩 5", in_shop_only=False)
        self.assertIsNotNone(res_ju_full)
        self.assertEqual(res_ju_full[0], "矩")
        for neg in ("4 X 5", "雪山", "LEVEL 1"):
            self.assertIsNone(matcher.match_with_confidence(neg, in_shop_only=False))
            self.assertIsNone(matcher.match_with_confidence(neg, in_shop_only=True))

        # read_state(read_shop=True) 自动过滤出池卡，保留 2.8.01 在池卡
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        c0 = self.geo.shop_card_rect(0, 1280, 720, 1.0)
        c1 = self.geo.shop_card_rect(1, 1280, 720, 1.0)
        c2 = self.geo.shop_card_rect(2, 1280, 720, 1.0)
        c3 = self.geo.shop_card_rect(3, 1280, 720, 1.0)
        c4 = self.geo.shop_card_rect(4, 1280, 720, 1.0)

        def fake_shop_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 3 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            if rect.y > 460 and rect.x > 900 and rect.h < 90:
                return [OcrBox("10", 1200, 520, 30, 24)]
            if rect.y > 300 and rect.x > 800 and rect.h > 120:
                return [OcrBox("冻结", 1040, 448, 45, 24)]
            return [
                OcrBox("LEVEL", 150, 560, 50, 20),
                OcrBox("III", 160, 585, 30, 20),
                OcrBox("截云", c0.x + 20, c0.y + 40, 55, 22),
                OcrBox("乌有", c1.x + 20, c1.y + 40, 55, 22),
                OcrBox("诗怀雅", c2.x + 20, c2.y + 40, 65, 22),
                OcrBox("矩", c3.x + 20, c3.y + 40, 40, 22),
                OcrBox("镜匠", c4.x + 20, c4.y + 40, 55, 22),
            ]

        vis = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_shop_ocr)
        st = vis.read_state(None, img, read_shop=True)
        names = {c.name for c in st.shop_cards.values()}
        self.assertEqual(names, {"截云", "诗怀雅", "镜匠"})
        self.assertNotIn("乌有", names)
        self.assertNotIn("矩", names)

    def test_shop_themes_freeze_tint_and_ocr_corrections(self) -> None:
        """M2-2: 验证三主题顶栏检测、冻结态红通道增强、窄框重读与 OCR 纠偏（不误伤 流明/赤刃明霄陈）。"""
        vis = StrongholdVision(self.geo, self.data_dir)

        # 1) 顶栏三主题判定 + 全黑兜底
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertEqual(vis.detect_shop_theme(blank), "terminal")

        closure_img = blank.copy()
        closure_img[10:60, 450:830] = (200, 120, 60)  # B > R+35, B > G+20, B > 90
        self.assertEqual(vis.detect_shop_theme(closure_img), "closure")

        ursus_img = blank.copy()
        ursus_img[10:60, 450:830] = (40, 120, 210)  # R > G*1.35, G > B*1.3, R > 90
        self.assertEqual(vis.detect_shop_theme(ursus_img), "ursus")

        term_img = blank.copy()
        term_img[10:60, 450:830] = (120, 175, 50)  # G > R+25, B > R+15, G > 75
        self.assertEqual(vis.detect_shop_theme(term_img), "terminal")

        # 2) 三主题卡框合法性
        for th in ("terminal", "ursus", "closure"):
            for s in range(6):
                r720 = self.geo.shop_card_rect(s, 1280, 720, 1.0, theme=th)
                r1080 = self.geo.shop_card_rect(s, 1920, 1080, 1.0, theme=th)
                self.assertTrue(0 <= r720.x < 1280 and 0 <= r720.y < 720 and r720.w > 0 and r720.h > 0)
                self.assertTrue(0 <= r1080.x < 1920 and 0 <= r1080.y < 1080 and r1080.w > 0 and r1080.h > 0)

        # 3) 冻结态红通道对比度增强（terminal/ursus 拉大对比，closure 保持原图）
        frozen_crop = np.full((30, 120, 3), (160, 110, 50), dtype=np.uint8)
        frozen_crop[8:22, 20:90] = (240, 220, 180)
        enh_term = _enhance_frozen_red_channel(frozen_crop, "terminal")
        self.assertEqual(int(enh_term[0, 0, 0]), 0)
        self.assertEqual(int(enh_term[12, 40, 0]), 255)
        enh_clos = _enhance_frozen_red_channel(frozen_crop, "closure")
        self.assertTrue(np.array_equal(enh_clos, frozen_crop))

        # 4) 单槽窄框重读：整条 OCR 漏掉 slot 1，绘制蓝罩亮字触发重读并返回错别字「斯卡菜」-> 纠偏「斯卡蒂」
        shop_img = term_img.copy()
        c1 = self.geo.shop_card_rect(1, 1280, 720, 1.0, theme="terminal")
        shop_img[c1.y : c1.y + c1.h, c1.x : c1.x + c1.w] = (160, 110, 50)
        # 名称带亮字像素 (>48)
        s_ui = self.geo.base_scale(1280, 720)
        ny = int(round(720 - (1080 - 1018) * s_ui))
        shop_img[ny + 2 : ny + 14, c1.x + 25 : c1.x + 95] = (240, 220, 180)
        reread_calls: list[int] = []

        def fake_frozen_ocr(img_in: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 2 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            if rect.y > 460 and rect.x > 900 and rect.h < 90:
                return [OcrBox("6", 1200, 520, 28, 24)]
            if rect.y > 300 and rect.x > 800 and rect.h > 120:
                return [OcrBox("解冻", 1040, 448, 45, 24)]
            if rect.h <= 36 and rect.w <= int(round(190 * s_ui)):
                reread_calls.append(rect.w)
                # 验证传给窄框 OCR 的图像已被红通道拉伸为 0/255 高对比
                sub = img_in[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w]
                if int(sub.max()) == 255 and int(sub.min()) == 0:
                    return [OcrBox("斯卡菜", rect.x + 10, rect.y + 4, 60, 16)]
                return []
            return [OcrBox("LEVEL", 250, 560, 50, 20), OcrBox("I", 260, 585, 25, 20)]

        vis_frz = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_frozen_ocr)
        st_frz = vis_frz.read_state(None, shop_img, read_shop=True)
        self.assertTrue(st_frz.frozen)
        self.assertEqual(st_frz.theme, "terminal")
        self.assertTrue(len(reread_calls) >= 1)
        self.assertIn(1, st_frz.shop_cards)
        self.assertEqual(st_frz.shop_cards[1].name, "斯卡蒂")

        # 4b) 1 本真实右对齐商店 (slots 2,3,4,5)：slot 5 冻结窄框重读命中 & slot 4 有竖边无字进 uncertain
        right_img = term_img.copy()
        c4_r = self.geo.shop_card_rect(4, 1280, 720, 1.0, theme="terminal")
        c5_r = self.geo.shop_card_rect(5, 1280, 720, 1.0, theme="terminal")
        # slot 4 绘制清晰双侧竖边但无 OCR 文本
        right_img[c4_r.y : c4_r.y + c4_r.h, c4_r.x : c4_r.x + 8] = (180, 180, 180)
        right_img[c4_r.y : c4_r.y + c4_r.h, c4_r.x + c4_r.w - 8 : c4_r.x + c4_r.w] = (180, 180, 180)
        # slot 5 绘制冻结蓝底 + 亮名区 + 双竖边
        right_img[c5_r.y : c5_r.y + c5_r.h, c5_r.x : c5_r.x + c5_r.w] = (160, 110, 50)
        right_img[ny + 2 : ny + 14, c5_r.x + 25 : c5_r.x + 95] = (240, 220, 180)
        c2_r = self.geo.shop_card_rect(2, 1280, 720, 1.0, theme="terminal")
        c3_r = self.geo.shop_card_rect(3, 1280, 720, 1.0, theme="terminal")
        slot5_reread_calls: list[int] = []

        def fake_right_aligned_ocr(img_in: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.h <= 36 and rect.w <= int(round(190 * s_ui)):
                if rect.x >= c5_r.x:
                    slot5_reread_calls.append(rect.w)
                    sub = img_in[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w]
                    if int(sub.max()) == 255 and int(sub.min()) == 0:
                        return [OcrBox("斯卡菜", rect.x + 10, rect.y + 4, 60, 16)]
                return []
            if rect.y == 0:
                return [OcrBox("回合 1 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            if 460 < rect.y < 600 and rect.x > 900 and rect.h < 90:
                return [OcrBox("10", 1200, 520, 28, 24)]
            if rect.y > 300 and rect.x > 800 and rect.h > 120:
                return [OcrBox("解冻", 1040, 448, 45, 24)]
            return [
                OcrBox("LEVEL", 360, 560, 50, 20),
                OcrBox("I", 372, 585, 25, 20),
                OcrBox("截云", c2_r.x + 20, c2_r.y + 40, 55, 22),
                OcrBox("诗怀雅", c3_r.x + 20, c3_r.y + 40, 65, 22),
            ]

        vis_r = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_right_aligned_ocr)
        st_r = vis_r.read_state(None, right_img, read_shop=True)
        self.assertEqual(st_r.level, 1)
        self.assertGreaterEqual(len(slot5_reread_calls), 1)
        self.assertIn(5, st_r.shop_cards)
        self.assertEqual(st_r.shop_cards[5].name, "斯卡蒂")
        self.assertIn(4, st_r.uncertain_shop_slots)
        self.assertIn(4, st_r.shop_slot_visuals)
        self.assertTrue(st_r.shop_slot_visuals[4]["uncertain"])
        self.assertEqual(st_r.shop_slot_visuals[4]["inspect_status"], "uninspected")
        self._assert_valid_norm_rect(st_r.shop_slot_visuals[4]["norm_rect"])

        # slot 5 若同样有边缘但 OCR 全无命中，也必须进入 uncertain_shop_slots 与 shop_slot_visuals[5]
        def fake_right_aligned_miss(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 1 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            if rect.h <= 36 and rect.w <= int(round(190 * s_ui)):
                return []
            return [
                OcrBox("LEVEL", 360, 560, 50, 20),
                OcrBox("I", 372, 585, 25, 20),
                OcrBox("截云", c2_r.x + 20, c2_r.y + 40, 55, 22),
                OcrBox("诗怀雅", c3_r.x + 20, c3_r.y + 40, 65, 22),
            ]

        vis_r2 = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_right_aligned_miss)
        st_r2 = vis_r2.read_state(None, right_img, read_shop=True)
        self.assertIn(5, st_r2.uncertain_shop_slots)
        self.assertIn(5, st_r2.shop_slot_visuals)
        self.assertTrue(st_r2.shop_slot_visuals[5]["uncertain"])
        self.assertEqual(st_r2.shop_slot_visuals[5]["inspect_status"], "uninspected")
        self._assert_valid_norm_rect(st_r2.shop_slot_visuals[5]["norm_rect"])

        # 5) 纠偏表完整性 & 绝不把 流明/赤刃明霄陈 中的「明」替换掉
        self.assertEqual(_clean_text("复泰"), "复奏")
        self.assertEqual(_clean_text("卫成推荐信"), "卫戍推荐信")
        self.assertEqual(_clean_text("野繫"), "野鬃")
        self.assertEqual(_clean_text("野紫"), "野鬃")
        self.assertEqual(_clean_text("云边"), "云迹")
        self.assertEqual(_clean_text("タ"), "夕")
        self.assertEqual(_clean_text("傑"), "杰")
        self.assertEqual(_clean_text("奧"), "奥")
        self.assertEqual(_clean_text("異"), "异")
        self.assertEqual(_clean_text("流明"), "流明")
        self.assertEqual(_clean_text("赤刃明霄陈"), "赤刃明霄陈")

    def test_equip_row_bench_occlusion_filter(self) -> None:
        """M2-3: 第 4 行装备区受前方整备干员遮挡时过滤假阳性并标记 occluded。"""
        vis = StrongholdVision(self.geo, self.data_dir)
        img = np.full((720, 1280, 3), 28, dtype=np.uint8)
        self.assertEqual(vis.detect_occupied_equip_slots(img, shop_expanded=True), [])

        # 在 equip[2] 和 equip[3] 绘制高对比图标纹理
        for slot in (2, 3):
            pt = self.geo.equip_slot_point(slot, 1280, 720, shop_expanded=True)
            for dx in range(-20, 20, 4):
                img[pt.y - 18 : pt.y + 18, pt.x + dx : pt.x + dx + 2] = (240, 200, 30)
                img[pt.y - 18 : pt.y + 18, pt.x + dx + 2 : pt.x + dx + 4] = (20, 20, 20)

        # 无整备遮挡时：2 和 3 都检出
        self.assertEqual(vis.detect_occupied_equip_slots(img, shop_expanded=True, occupied_bench_slots=set()), [3, 2])

        # 传入 occupied_bench_slots={6}（展开态 bench[6] 位于 equip[2] 正前方）：剔除 2 仅留 3
        self.assertEqual(vis.detect_occupied_equip_slots(img, shop_expanded=True, occupied_bench_slots={6}), [3])
        readings = vis.scan_equip_slots(img, shop_expanded=True, occupied_bench_slots={6})
        self.assertTrue(readings[2].occluded)
        self.assertFalse(readings[2].occupied)
        self.assertTrue(readings[2].uncertain)
        self.assertEqual(readings[2].inspect_status, "uninspected")
        self.assertFalse(readings[3].occluded)
        self.assertTrue(readings[3].occupied)
        self.assertIsNotNone(readings[3].norm_rect)

        # 视觉自动检测：在整备区 bench[6] 绘制高对比立绘纹理（不显式传 occupied_bench_slots）
        bench_r = self.geo.bench_slot_rect(6, 1280, 720, shop_expanded=True)
        for col_x in range(bench_r.x + 8, bench_r.x + bench_r.w - 8, 4):
            img[bench_r.y + 6 : bench_r.y + bench_r.h - 6, col_x : col_x + 2] = (230, 190, 50)
            img[bench_r.y + 6 : bench_r.y + bench_r.h - 6, col_x + 2 : col_x + 4] = (18, 18, 18)
        self.assertEqual(vis.detect_occupied_equip_slots(img, shop_expanded=True), [3])

    def test_in_match_vitals_hp_covenant_deploy_and_question_round(self) -> None:
        """M2-4: 验证 HP 识别、顶栏盟约层数（模板匹配 & OCR 兜底 & 联防跳过）、两位数贴边可放置人数与 `?` 回合。"""
        # 1) HP 青蓝保护塔识别
        hp_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        hp_roi = self.geo.roi_hp_box(1280, 720)
        # 在 roi_hp_box 左侧绘制青蓝色保护塔矩形 (BGR=(220, 180, 20) -> H≈95, S≈232, V≈220)
        hp_img[hp_roi.y + 5 : hp_roi.y + 22, hp_roi.x + 6 : hp_roi.x + 16] = (220, 180, 20)

        def fake_hp_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.x >= hp_roi.x + 14 and rect.y <= hp_roi.y + 20:
                return [OcrBox("24", rect.x + 2, rect.y + 2, 22, 16)]
            if rect.y == 0:
                return [OcrBox("回合 ? 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            if rect.y > 460 and rect.x > 900 and rect.h < 90:
                return [OcrBox("15", 1200, 520, 28, 24)]
            if rect.x >= 1220 and 380 <= rect.y <= 440 and rect.h <= 60:
                return [OcrBox("12", rect.x + 2, rect.y + 2, 20, 20)]
            if rect.y > 300 and rect.x > 800 and rect.h > 120:
                # 剩余可放置角色标签不含数字，触发贴右边界补读返回 12
                return [OcrBox("冻结", 1040, 448, 45, 24), OcrBox("剩余可放置角色:", 1080, 405, 148, 24)]
            return []

        vis_hp = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_hp_ocr)
        st = vis_hp.read_state(None, hp_img, read_shop=True)
        self.assertEqual(st.hp, 24)
        self.assertTrue(st.is_question_round)
        self.assertIsNone(st.round_num)
        self.assertEqual(st.remaining_deploy, 12)

        # 全黑图无塔安全返回 None
        self.assertIsNone(vis_hp.read_hp(None, np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertEqual(vis_hp.read_covenant_bar(None, np.zeros((720, 1280, 3), dtype=np.uint8)), {})

        # 2) 两位数 remaining_deploy 10 不截断
        def fake_10_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合", 440, 20, 60, 32), OcrBox("？", 506, 20, 26, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.y > 300 and rect.x > 800 and rect.h > 120:
                return [OcrBox("剩余可放置角色: 10", 1020, 405, 200, 24)]
            return []

        vis_10 = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_10_ocr)
        st_10 = vis_10.read_state(None, np.zeros((720, 1280, 3), dtype=np.uint8), read_shop=True)
        self.assertTrue(st_10.is_question_round)
        self.assertEqual(st_10.remaining_deploy, 10)

        # 3) 顶栏盟约读数：合成 1920x1080 蓝圈 + 联防跳过 + covenant_bar_digits.json 汉明匹配
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_data = Path(tmpd)
            for fname in ("operators.json", "equipment.json", "covenants.json", "strategies.json", "garrison_maps.json"):
                (tmp_data / fname).write_text((self.data_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")

            # 构造数字 7 的 28x32=896 位模板，并在图中画出对应白字矩形
            tpl_mat = np.zeros((28, 32), dtype=np.uint8)
            tpl_mat[2:6, 8:24] = 1
            tpl_mat[6:26, 18:24] = 1
            tpl_str = "".join("1" if v else "0" for v in tpl_mat.reshape(-1))
            (tmp_data / "covenant_bar_digits.json").write_text(
                json.dumps([{"digit": 7, "pixels": tpl_str}, {"digit": 1, "pixels": "0" * 896}]),
                encoding="utf-8",
            )

            cov_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            bar_r = self.geo.roi_covenant_bar(1920, 1080)
            # 在 bar 左起 x=100..168 (c = 134) 画蓝圈外环（顶弧+左右弧，B=210, G=120, R=40）
            cov_img[bar_r.y + 22 : bar_r.y + 28, bar_r.x + 100 : bar_r.x + 168] = (210, 120, 40)
            cov_img[bar_r.y + 22 : bar_r.y + 61, bar_r.x + 100 : bar_r.x + 114] = (210, 120, 40)
            cov_img[bar_r.y + 22 : bar_r.y + 61, bar_r.x + 154 : bar_r.x + 168] = (210, 120, 40)
            # 在数字框 [c-28, 64, 57, 20] 内绘制匹配数字 7 的白字形状（宽 10, 高 16）
            c_center = 134
            dx0 = bar_r.x + c_center - 5
            dy0 = bar_r.y + 66
            cov_img[dy0 : dy0 + 3, dx0 : dx0 + 10] = (230, 230, 230)
            cov_img[dy0 + 3 : dy0 + 16, dx0 + 6 : dx0 + 10] = (230, 230, 230)

            state_flag = {"coop_overlay": False}

            def fake_cov_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if state_flag["coop_overlay"] and rect.x > bar_r.x + 300:
                    return [OcrBox("可与队友叠加盟约", rect.x + 10, rect.y + 5, 160, 22)]
                if rect.y >= bar_r.y + 85:
                    return [OcrBox("谢拉格", rect.x + 10, rect.y + 4, 60, 18)]
                return []

            vis_cov = StrongholdVision(self.geo, tmp_data, ocr_fn=fake_cov_ocr)
            self.assertEqual(vis_cov.read_covenant_bar(None, cov_img), {"谢拉格": 7})

            state_flag["coop_overlay"] = True
            self.assertEqual(vis_cov.read_covenant_bar(None, cov_img), {})

        # 4) 缺失 covenant_bar_digits.json 时自动降级到圈内数字 OCR 兜底（不依赖 StrongholdAssistant/）
        cov_img2 = np.zeros((1080, 1920, 3), dtype=np.uint8)
        bar_r2 = self.geo.roi_covenant_bar(1920, 1080)
        cov_img2[bar_r2.y + 22 : bar_r2.y + 28, bar_r2.x + 100 : bar_r2.x + 168] = (210, 120, 40)
        cov_img2[bar_r2.y + 22 : bar_r2.y + 61, bar_r2.x + 100 : bar_r2.x + 114] = (210, 120, 40)
        cov_img2[bar_r2.y + 22 : bar_r2.y + 61, bar_r2.x + 154 : bar_r2.x + 168] = (210, 120, 40)

        def fake_cov_ocr_fallback(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y >= bar_r2.y + 85:
                return [OcrBox("炎", rect.x + 10, rect.y + 4, 40, 18)]
            if bar_r2.y + 55 <= rect.y <= bar_r2.y + 80:
                return [OcrBox("6", rect.x + 8, rect.y + 2, 16, 16)]
            return []

        vis_cov_fb = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_cov_ocr_fallback)
        self.assertEqual(vis_cov_fb.read_covenant_bar(None, cov_img2), {"炎": 6})

    def test_normalized_visual_rects_and_m12_no_high_tiles(self) -> None:
        """M2-5 & M2-7: 校验全部区域 norm_rect 范围合法性，以及 m12 无高台地图边界安全。"""
        for w, h in ((1280, 720), (1920, 1080)):
            for expanded in (True, False):
                for col in range(7):
                    for row in range(4):
                        nr = self.geo.board_cell_norm_rect(col, row, w, h, shop_expanded=expanded)
                        self._assert_valid_norm_rect(nr)
                for b in range(10):
                    nr = self.geo.bench_slot_norm_rect(b, w, h, shop_expanded=expanded)
                    self._assert_valid_norm_rect(nr)
                for eq in range(5):
                    nr = self.geo.equip_slot_norm_rect(eq, w, h, shop_expanded=expanded)
                    self._assert_valid_norm_rect(nr)
            for th in ("terminal", "ursus", "closure"):
                for s in range(6):
                    nr = self.geo.shop_card_norm_rect(s, w, h, theme=th)
                    self._assert_valid_norm_rect(nr)

        # 验证 m12 无高台地图数据及配套调用不崩溃
        maps_doc = json.loads((self.data_dir / "garrison_maps.json").read_text(encoding="utf-8"))
        m12 = next(m for m in maps_doc["maps"] if m["id"] == "m12")
        high_tiles = [(c, r) for r, row_str in enumerate(m12["cells"]) for c, ch in enumerate(row_str) if ch == "H"]
        self.assertEqual(len(high_tiles), 0)
        self.assertEqual(len(m12.get("terrain", {}).get("speedup", [])), 3)

        # 商店 ShopSlotReading 携带 norm_rect / uncertain / inspect_status
        c0 = self.geo.shop_card_rect(0, 1280, 720, 1.0)
        img = np.zeros((720, 1280, 3), dtype=np.uint8)

        def fake_uncertain_shop(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 1 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            return [OcrBox("史尔特兰", c0.x + 20, c0.y + 40, 55, 22)]  # 模糊匹配到 史尔特尔 (conf=0.75 < 0.85)

        # 使用 1-char edit distance 模糊名触发 uncertain=True（全部无条件强断言）
        vis_u = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_uncertain_shop)
        st_u = vis_u.read_state(None, img, read_shop=True)
        self.assertIn(0, st_u.shop_cards)
        self.assertIn(0, st_u.uncertain_shop_slots)
        self.assertIn(0, st_u.shop_slot_visuals)
        sc0 = st_u.shop_cards[0]
        self.assertEqual(sc0.name, "史尔特尔")
        self.assertAlmostEqual(sc0.confidence, 0.75, places=4)
        self.assertIsNotNone(sc0.norm_rect)
        self._assert_valid_norm_rect(sc0.norm_rect)
        self.assertTrue(sc0.uncertain)
        self.assertEqual(sc0.inspect_status, "uninspected")
        vis0 = st_u.shop_slot_visuals[0]
        self.assertEqual(vis0["name"], "史尔特尔")
        self.assertEqual(vis0["kind"], "operator")
        self.assertAlmostEqual(vis0["confidence"], 0.75, places=4)
        self.assertTrue(vis0["uncertain"])
        self.assertEqual(vis0["inspect_status"], "uninspected")
        self._assert_valid_norm_rect(vis0["norm_rect"])

    def _assert_valid_norm_rect(self, nr: list[float] | None) -> None:
        self.assertIsNotNone(nr)
        assert nr is not None
        self.assertEqual(len(nr), 4)
        nx, ny, nw, nh = nr
        self.assertGreaterEqual(nx, 0.0)
        self.assertGreaterEqual(ny, 0.0)
        self.assertLessEqual(nx, 1.0)
        self.assertLessEqual(ny, 1.0)
        self.assertGreater(nw, 0.0)
        self.assertGreater(nh, 0.0)
        self.assertLessEqual(nx + nw, 1.0)
        self.assertLessEqual(ny + nh, 1.0)

    def test_has_detail_panel_blue_bar_geometry(self) -> None:
        """M2-6: 详情栏左侧蓝色血条几何判定（跨分辨率 + 局部城区蓝块防误报 + 异常图像安全返回 False）。"""
        vis = StrongholdVision(self.geo, self.data_dir)
        self.assertFalse(vis.has_detail_panel(None))  # type: ignore[arg-type]
        self.assertFalse(vis.has_detail_panel(np.zeros((10, 10, 3), dtype=np.uint8)))

        for w, h in ((1920, 1080), (1280, 720)):
            s = self.geo.base_scale(w, h)
            black = np.zeros((h, w, 3), dtype=np.uint8)
            self.assertFalse(vis.has_detail_panel(black))

            # 1) 连续蓝色血条 x=40s..520s, y=520s..530s -> True
            panel = black.copy()
            y1, y2 = int(round(520 * s)), int(round(530 * s))
            x1, x2 = int(round(40 * s)), int(round(520 * s))
            panel[y1:y2, x1:x2] = (210, 120, 40)
            self.assertTrue(vis.has_detail_panel(panel))

            # 2) 同行两段 190s 离散蓝色装饰块（间隔 120s，总蓝像素 380s > 360s 但不连续）-> False
            split = black.copy()
            split[y1:y2, int(round(20 * s)) : int(round(210 * s))] = (210, 120, 40)
            split[y1:y2, int(round(330 * s)) : int(round(520 * s))] = (210, 120, 40)
            self.assertFalse(vis.has_detail_panel(split))

    def test_read_detail_panel_fallback_elite_equips_and_traits(self) -> None:
        """M2-6: 验证详情栏固定左栏 ROI 兜底、特质正文装备词防误导、按阶数区分精锐(elite)与左下角白框装备读取。"""
        w, h = 1280, 720
        s = self.geo.base_scale(w, h)
        base_panel = np.zeros((h, w, 3), dtype=np.uint8)
        base_panel[int(round(520 * s)) : int(round(530 * s)), int(round(40 * s)) : int(round(520 * s))] = (210, 120, 40)

        # 1) 车尔尼详情栏 + 特质正文含「莱塔尼亚小鼓」+ LV=60 -> 精锐(1) 且不被装备词误导
        lv_roi = self.geo.roi_detail_level(w, h)

        def ocr_czerny(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.w <= int(round(130 * s)) and abs(rect.x - lv_roi.x) <= 10:
                return [OcrBox("60", rect.x + 10, rect.y + 10, 30, 22)]
            if rect.h <= int(round(110 * s)) and rect.y >= int(round(240 * s)):
                return [OcrBox("车尔尼", int(round(60 * s)), int(round(290 * s)), int(round(120 * s)), int(round(36 * s)))]
            if rect.y >= int(round(240 * s)) and rect.h >= int(round(250 * s)):
                return [OcrBox("特质 获得一件莱塔尼亚小鼓", int(round(40 * s)), int(round(420 * s)), int(round(420 * s)), int(round(32 * s)))]
            return []

        vis_cz = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_czerny)
        rd_cz = vis_cz.read_detail_panel(None, base_panel, before_image=None, expected_kind="auto")
        self.assertEqual(rd_cz.name, "车尔尼")
        self.assertEqual(rd_cz.kind, "operator")
        self.assertEqual(rd_cz.elite, 1)
        self.assertEqual(rd_cz.equips, [])  # 无左下角白框不误读商店第 0 格

        # 2) 按 tier 严格区分 elite: 1阶 LV55=初始(0)/LV50=精锐(1); 2阶 LV60=初始(0)/LV55=精锐(1)
        tier1_op = next(op for op, t in vis_cz._op_tiers.items() if t == 1)
        tier2_op = next(op for op, t in vis_cz._op_tiers.items() if t == 2)
        for op_name, lv_str, exp_elite in (
            (tier1_op, "55", 0),
            (tier1_op, "50", 1),
            (tier2_op, "60", 0),
            (tier2_op, "55", 1),
            ("车尔尼", "1", 0),
        ):
            def _ocr_tier(_img: np.ndarray, rect: PixelRect, _n=op_name, _lv=lv_str) -> list[OcrBox]:
                if rect.w <= int(round(130 * s)) and abs(rect.x - lv_roi.x) <= 10:
                    return [OcrBox(_lv, rect.x + 10, rect.y + 10, 30, 22)]
                if rect.h <= int(round(110 * s)) and rect.y >= int(round(240 * s)):
                    return [OcrBox(_n, int(round(60 * s)), int(round(290 * s)), int(round(120 * s)), int(round(36 * s)))]
                if rect.y >= int(round(240 * s)) and rect.h >= int(round(250 * s)):
                    return [OcrBox("特质", int(round(40 * s)), int(round(380 * s)), int(round(80 * s)), int(round(26 * s)))]
                return []

            v_t = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_tier)
            r_t = v_t.read_detail_panel(None, base_panel)
            self.assertEqual(r_t.name, op_name)
            self.assertEqual(r_t.elite, exp_elite, f"{op_name} @ LV={lv_str} 应为 elite={exp_elite}")

        # 3) 左下角绘制 2 个白框装备槽 (x=35..126s) 读取已穿戴装备；同图在商店 0 号位放文字时无白框不误读
        eq_panel = base_panel.copy()
        for sy_1080 in (760, 880):
            sy = int(round(sy_1080 * s))
            ey = int(round((sy_1080 + 70) * s))
            eq_panel[sy:ey, int(round(36 * s)) : int(round(39 * s))] = (220, 220, 220)
            eq_panel[sy:ey, int(round(122 * s)) : int(round(125 * s))] = (220, 220, 220)

        def ocr_with_equips(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y >= int(round(700 * s)):
                if rect.y < int(round(820 * s)):
                    return [OcrBox("雪祀之衣", rect.x + 10, rect.y + 6, 120, 22)]
                return [OcrBox("莱塔尼亚小鼓", rect.x + 10, rect.y + 6, 140, 22)]
            if rect.w <= int(round(130 * s)) and abs(rect.x - lv_roi.x) <= 10:
                return [OcrBox("60", rect.x + 10, rect.y + 10, 30, 22)]
            if rect.h <= int(round(110 * s)) and rect.y >= int(round(240 * s)):
                return [OcrBox("车尔尼", int(round(60 * s)), int(round(290 * s)), int(round(120 * s)), int(round(36 * s)))]
            if rect.y >= int(round(240 * s)) and rect.h >= int(round(250 * s)):
                return [OcrBox("特质", int(round(40 * s)), int(round(380 * s)), int(round(80 * s)), int(round(26 * s)))]
            return []

        vis_eq = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_with_equips)
        rd_eq = vis_eq.read_detail_panel(None, eq_panel)
        self.assertEqual(rd_eq.name, "车尔尼")
        self.assertEqual(rd_eq.equips, ["雪祀之衣", "莱塔尼亚小鼓"])

        # 无白框时即使底部有商店装备卡文字也绝不误记 equips
        vis_no_frame = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_with_equips)
        rd_no_frame = vis_no_frame.read_detail_panel(None, base_panel)
        self.assertEqual(rd_no_frame.equips, [])

        # 4) 兼容右侧差分装备弹窗 + expected_kind="auto"
        eq_before = np.full((h, w, 3), 25, dtype=np.uint8)
        eq_after = eq_before.copy()
        eq_after[120:460, 920:1240] = (220, 220, 220)

        def ocr_right_eq(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.x + rect.w > 880 and rect.y < 480:
                return [
                    OcrBox("雪祀之衣", 960, 160, 100, 26),
                    OcrBox("最大生命值+50%，防御力+200", 960, 220, 220, 22),
                ]
            return []

        vis_right = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_right_eq)
        rd_right = vis_right.read_detail_panel(None, eq_after, before_image=eq_before, expected_kind="auto")
        self.assertEqual(rd_right.name, "雪祀之衣")
        self.assertEqual(rd_right.kind, "equipment")
        self.assertEqual(rd_right.equip_role, "tank")
        self.assertIsNone(rd_right.elite)
        self.assertEqual(rd_right.equips, [])

        # 5) 跨屏宽差分高亮（左栏详情 + 中央绿范围高亮）裁剪左栏而不丢失左侧干员名
        wide_before = np.full((h, w, 3), 20, dtype=np.uint8)
        wide_after = wide_before.copy()
        wide_after[80:460, 10:1150] = (140, 210, 140)
        wide_after[int(round(520 * s)) : int(round(530 * s)), int(round(40 * s)) : int(round(520 * s))] = (210, 120, 40)

        def ocr_wide(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            # 验证 diff_roi 已被裁剪至左栏 (< 500px)，避免覆盖右侧范围高亮
            if rect.w <= int(round(700 * s)):
                if rect.w <= int(round(130 * s)) and abs(rect.x - lv_roi.x) <= 10:
                    return [OcrBox("60", rect.x + 10, rect.y + 10, 30, 22)]
                return [
                    OcrBox("车尔尼", int(round(60 * s)), int(round(290 * s)), int(round(120 * s)), int(round(36 * s))),
                    OcrBox("特质", int(round(40 * s)), int(round(380 * s)), int(round(80 * s)), int(round(26 * s))),
                ]
            return []

        vis_wide = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_wide)
        rd_wide = vis_wide.read_detail_panel(None, wide_after, before_image=wide_before)
        self.assertEqual(rd_wide.name, "车尔尼")
        self.assertEqual(rd_wide.kind, "operator")

        # 6) R4: 无蓝血条、before_image=None、expected_kind="equipment" 且左侧返回杂项干员文本时，仍必须扫 right_roi 命中装备弹窗
        dark_bg = np.full((h, w, 3), 22, dtype=np.uint8)

        def ocr_left_noise_right_eq(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.x >= int(w * 0.60):
                return [
                    OcrBox("雪祀之衣", 960, 160, 100, 26),
                    OcrBox("最大生命值+50%，防御力+200", 960, 220, 220, 22),
                ]
            if rect.x < int(w * 0.55):
                return [OcrBox("克洛丝", 120, 320, 70, 24)]
            return []

        vis_r4 = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_left_noise_right_eq)
        rd_r4 = vis_r4.read_detail_panel(None, dark_bg, before_image=None, expected_kind="equipment")
        self.assertEqual(rd_r4.name, "雪祀之衣")
        self.assertEqual(rd_r4.kind, "equipment")
        self.assertEqual(rd_r4.equip_role, "tank")

        # 7) R5-A: trait_roi 在 lv_roi 内返回无数字 "LV" 时，仍必须触发 lv_roi 二次 OCR 并解析出 elite=1
        lv_ocr_calls = {"count": 0}

        def ocr_lv_no_digit_retry(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.w <= int(round(130 * s)) and abs(rect.x - lv_roi.x) <= 10:
                lv_ocr_calls["count"] += 1
                return [OcrBox("60", lv_roi.x + 28, lv_roi.y + 6, 26, 20)]
            if rect.h <= int(round(110 * s)) and rect.y >= int(round(240 * s)):
                return [OcrBox("车尔尼", int(round(60 * s)), int(round(290 * s)), int(round(120 * s)), int(round(36 * s)))]
            if rect.y >= int(round(240 * s)) and rect.h >= int(round(250 * s)):
                return [
                    OcrBox("LV", lv_roi.x + 4, lv_roi.y + 6, 20, 18),
                    OcrBox("特质", int(round(40 * s)), int(round(380 * s)), int(round(80 * s)), int(round(26 * s))),
                ]
            return []

        vis_r5a = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_lv_no_digit_retry)
        rd_r5a = vis_r5a.read_detail_panel(None, base_panel)
        self.assertEqual(rd_r5a.name, "车尔尼")
        self.assertGreaterEqual(lv_ocr_calls["count"], 1)
        self.assertEqual(rd_r5a.elite, 1)

        # 8) R5-B: lv_roi ± 16px 内边缘干扰数字 "2" 先于 "LV.60" 出现时，"LV" 前缀高优先级必须胜出并给出 elite=1
        def ocr_stray_digit_before_lv(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.h <= int(round(110 * s)) and rect.y >= int(round(240 * s)):
                return [OcrBox("车尔尼", int(round(60 * s)), int(round(290 * s)), int(round(120 * s)), int(round(36 * s)))]
            if rect.y >= int(round(240 * s)) and rect.h >= int(round(250 * s)):
                return [
                    OcrBox("2", lv_roi.x - 10, lv_roi.y + 6, 14, 18),
                    OcrBox("LV.60", lv_roi.x + 10, lv_roi.y + 6, 60, 22),
                    OcrBox("特质", int(round(40 * s)), int(round(380 * s)), int(round(80 * s)), int(round(26 * s))),
                ]
            return []

        vis_r5b = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_stray_digit_before_lv)
        rd_r5b = vis_r5b.read_detail_panel(None, base_panel)
        self.assertEqual(rd_r5b.name, "车尔尼")
        self.assertEqual(rd_r5b.elite, 1)

    def test_abnormal_image_inputs_safe_fallback(self) -> None:
        """R6: 异常图像输入（None、2D 灰度、int32、含 NaN/Inf float32、空数组）在全部核心入口零崩溃降级。"""
        nan_img = np.full((720, 1280, 3), np.nan, dtype=np.float32)
        nan_img[0:20, 0:20] = np.inf
        nan_img[20:40, 0:20] = -np.inf

        abnormal_inputs: list[Any] = [
            None,
            np.zeros((720, 1280), dtype=np.uint8),
            np.zeros((720, 1280, 3), dtype=np.int32),
            nan_img,
            np.zeros((0, 0, 3), dtype=np.uint8),
        ]

        def fake_rest_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 1 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            return []

        vis_plain = StrongholdVision(self.geo, self.data_dir)
        vis_rest = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_rest_ocr)

        for bad_img in abnormal_inputs:
            self.assertFalse(vis_plain.has_shop_card_edges(bad_img, 0))
            self.assertFalse(vis_plain.is_hand_full(bad_img))
            self.assertIsNone(vis_plain.read_hp(None, bad_img))
            self.assertEqual(vis_plain.read_covenant_bar(None, bad_img), {})
            self.assertFalse(vis_plain.has_detail_panel(bad_img))
            self.assertEqual(vis_plain.detect_occupied_bench_slots(bad_img), [])
            eq_res = vis_plain.scan_equip_slots(bad_img)
            self.assertIsInstance(eq_res, list)
            self.assertTrue(all(not r.occupied for r in eq_res))

            rd = vis_plain.read_detail_panel(None, bad_img)
            self.assertIsInstance(rd, DetailPanelReading)

            st_plain = vis_plain.read_state(None, bad_img, read_shop=True)
            self.assertIsInstance(st_plain, LiveScreenState)

            st_rest = vis_rest.read_state(None, bad_img, read_shop=True)
            self.assertIsInstance(st_rest, LiveScreenState)

    def test_dismiss_detail_safe_avoids_occupied_cells(self) -> None:
        """M2-6: 安全关闭详情栏（ActionCompiler.EmptyBoardTap）逐级避开已占格并校验安全区域。"""
        w, h = 1280, 720
        img = np.zeros((h, w, 3), dtype=np.uint8)
        ctrl = _MockTouchController(img)
        act = NativeMaaActions(ctrl, self.geo, w, h, dry_run=False)

        def _proj(col: int, row: int, expanded: bool = False) -> tuple[int, int]:
            cam = self.geo.expanded if expanded else self.geo.collapsed
            nx, ny = cam.project_norm(col + 0.5, row + 0.5)
            return int(round(nx * w)), int(round(ny * h))

        # 1) 空盘 -> 点 (4, 0)
        p1 = act.dismiss_detail_safe(set(), self.geo, shop_expanded=False)
        self.assertEqual((p1.x, p1.y), _proj(4, 0, False))

        # 2) (4, 0) 被占 -> 跳过并点 (5, 0)
        p2 = act.dismiss_detail_safe({(4, 0)}, self.geo, shop_expanded=False)
        self.assertEqual((p2.x, p2.y), _proj(5, 0, False))

        # 3) (4, 0), (5, 0), (3, 0) 被占 -> 点 (4, 1)
        p3 = act.dismiss_detail_safe({(4, 0), (5, 0), (3, 0)}, self.geo, shop_expanded=False)
        self.assertEqual((p3.x, p3.y), _proj(4, 1, False))

        # 4) 全部 7 个候选格被占 -> 兜底 blank_dismiss_point
        all_7 = {(4, 0), (5, 0), (3, 0), (4, 1), (5, 1), (2, 0), (3, 1)}
        p4 = act.dismiss_detail_safe(all_7, self.geo, shop_expanded=False)
        fb = self.geo.blank_dismiss_point(w, h)
        self.assertEqual((p4.x, p4.y), (fb.x, fb.y))

        # 5) 全部落点均满足安全归一化区域 0.42<=nx<=0.78 且 0.16<=ny<=0.55
        for pt in (p1, p2, p3, p4):
            nx, ny = pt.x / w, pt.y / h
            self.assertGreaterEqual(nx, 0.42)
            self.assertLessEqual(nx, 0.78)
            self.assertGreaterEqual(ny, 0.16)
            self.assertLessEqual(ny, 0.55)

    def test_iter3_alter_typos_upgrade_slot_detail_and_noise_edges(self) -> None:
        """M2 Iter3 回归：4字异格前缀错字不退化、ux=None/偏左升级卡防误标、无蓝血条左噪不压右侧装备、随机白噪声抗误报。"""
        # 1) 5 对 4 字异格前缀 1 字错字均返回对应 4 字异格 (conf=0.75 < 0.85)，不退化为 2 字本体 0.92
        matcher = CardNameMatcher(self.data_dir)
        alter_cases = (
            ("凛冥银灰", "凛御银灰"),
            ("凛卸银灰", "凛御银灰"),
            ("冥星棘刺", "引星棘刺"),
            ("引冥棘刺", "引星棘刺"),
            ("斩冥星熊", "斩业星熊"),
            ("圣冥初雪", "圣聆初雪"),
            ("塑光星源", "溯光星源"),
        )
        for noisy, expected in alter_cases:
            for shop_flag in (True, False):
                res = matcher.match_with_confidence(noisy, in_shop_only=shop_flag)
                self.assertIsNotNone(res, f"{noisy} (shop={shop_flag}) 应匹配 {expected}")
                assert res is not None
                self.assertEqual(res[0], expected)
                self.assertEqual(res[1], "operator")
                self.assertAlmostEqual(res[2], 0.75, places=4)

        # 正常 2 字本体仍准确命中
        res_yh = matcher.match_with_confidence("5 银灰", in_shop_only=True)
        self.assertIsNotNone(res_yh)
        assert res_yh is not None
        self.assertEqual((res_yh[0], res_yh[1]), ("银灰", "operator"))
        res_jc = matcher.match_with_confidence("棘刺", in_shop_only=True)
        self.assertIsNotNone(res_jc)
        assert res_jc is not None
        self.assertEqual((res_jc[0], res_jc[1]), ("棘刺", "operator"))

        # 2) ux=None (level=1 / level=3) 及 ux 偏左落于升级卡左半侧时，升级卡不误入 uncertain_shop_slots
        w, h = 1280, 720
        img_lv1 = np.zeros((h, w, 3), dtype=np.uint8)
        for s_draw in (1, 2, 3, 4, 5):
            r_d = self.geo.shop_card_rect(s_draw, w, h, 1.0, theme="terminal")
            img_lv1[r_d.y : r_d.y + r_d.h, r_d.x : r_d.x + 8] = (190, 190, 190)
            img_lv1[r_d.y : r_d.y + r_d.h, r_d.x + r_d.w - 8 : r_d.x + r_d.w] = (190, 190, 190)

        def _ocr_lv1_ux_none(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 1 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            return []

        vis_u1 = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_lv1_ux_none)
        st_u1 = vis_u1.read_state(None, img_lv1, read_shop=True)
        self.assertEqual(st_u1.level, 1)
        self.assertNotIn(0, st_u1.uncertain_shop_slots)
        self.assertNotIn(1, st_u1.uncertain_shop_slots)
        self.assertEqual(st_u1.uncertain_shop_slots, [2, 3, 4, 5])

        # ux 偏左落于 slot 1 左半侧 (ux=412, slot 1 为 387..527) 同样不得把升级卡 slot 1 标为 uncertain
        def _ocr_lv1_ux_left(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 1 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            if rect.y > 460 and rect.x == 0:
                return [OcrBox("LEVEL", 392, 620, 40, 18), OcrBox("I", 402, 642, 18, 18)]
            return []

        vis_ul = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_lv1_ux_left)
        st_ul = vis_ul.read_state(None, img_lv1, read_shop=True)
        self.assertNotIn(0, st_ul.uncertain_shop_slots)
        self.assertNotIn(1, st_ul.uncertain_shop_slots)
        self.assertEqual(st_ul.uncertain_shop_slots, [2, 3, 4, 5])

        # ux=None 且仅从罗马数字读出 level=3 时，slot 0 升级卡不误入 uncertain_shop_slots，slot 1..5 正常检出
        img_lv3 = np.zeros((h, w, 3), dtype=np.uint8)
        for s_draw in (0, 1, 2, 3):
            r_d = self.geo.shop_card_rect(s_draw, w, h, 1.0, theme="terminal")
            img_lv3[r_d.y : r_d.y + r_d.h, r_d.x : r_d.x + 8] = (190, 190, 190)
            img_lv3[r_d.y : r_d.y + r_d.h, r_d.x + r_d.w - 8 : r_d.x + r_d.w] = (190, 190, 190)

        def _ocr_lv3_ux_none(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 4 休整期", 440, 20, 200, 32)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24)]
            if rect.y > 460 and rect.x == 0:
                return [OcrBox("III", 295, 585, 28, 22)]
            return []

        vis_u3 = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_lv3_ux_none)
        st_u3 = vis_u3.read_state(None, img_lv3, read_shop=True)
        self.assertEqual(st_u3.level, 3)
        self.assertNotIn(0, st_u3.uncertain_shop_slots)
        self.assertEqual(st_u3.uncertain_shop_slots, [1, 2, 3])

        # 3) read_detail_panel(before_image=None) 无蓝血条且左 title_roi 含场上干员 "诗怀雅" 时，auto 与模糊 equipment 均命中右侧装备
        dark_bg = np.full((h, w, 3), 24, dtype=np.uint8)

        def _ocr_left_title_right_eq_exact(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.x >= int(w * 0.60):
                return [
                    OcrBox("雪祀之衣", 960, 260, 100, 26),
                    OcrBox("最大生命值+50%，防御力+200", 960, 310, 220, 22),
                ]
            if rect.x < int(w * 0.55):
                return [OcrBox("诗怀雅", 120, 200, 70, 24)]
            return []

        vis_d1 = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_left_title_right_eq_exact)
        rd_auto = vis_d1.read_detail_panel(None, dark_bg, before_image=None, expected_kind="auto")
        self.assertEqual(rd_auto.name, "雪祀之衣")
        self.assertEqual(rd_auto.kind, "equipment")
        self.assertAlmostEqual(rd_auto.confidence, 1.0, places=4)

        def _ocr_left_title_right_eq_fuzzy(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.x >= int(w * 0.60):
                return [
                    OcrBox("雪祀之表", 960, 260, 100, 26),
                    OcrBox("最大生命值+50%，防御力+200", 960, 310, 220, 22),
                ]
            if rect.x < int(w * 0.55):
                return [OcrBox("诗怀雅", 120, 200, 70, 24)]
            return []

        vis_d2 = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_left_title_right_eq_fuzzy)
        rd_fuzzy = vis_d2.read_detail_panel(None, dark_bg, before_image=None, expected_kind="equipment")
        self.assertEqual(rd_fuzzy.name, "雪祀之衣")
        self.assertEqual(rd_fuzzy.kind, "equipment")
        self.assertAlmostEqual(rd_fuzzy.confidence, 0.75, places=4)

        # 4) has_shop_card_edges 对均匀随机白噪声返回 False，对真实合成边框返回 True
        rng = np.random.default_rng(2026)
        noise_img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        for s_i in range(6):
            self.assertFalse(vis_d1.has_shop_card_edges(noise_img, s_i))
        st_noise = vis_u1.read_state(None, noise_img, read_shop=True)
        self.assertEqual(st_noise.uncertain_shop_slots, [])
        self.assertTrue(vis_d1.has_shop_card_edges(img_lv1, 2))
        self.assertTrue(vis_d1.has_shop_card_edges(img_lv1, 5))

    def test_read_detail_equips_handles_live_138s_frame_and_high_no_trait_position(self) -> None:
        """验证真实实机 x=40..138s、高 98s 装备白框与无特质高位 y=600s 均可稳定检出，且单点噪声不误报。"""
        w, h = 960, 540
        s = self.geo.base_scale(w, h)
        panel = np.zeros((h, w, 3), dtype=np.uint8)
        panel[int(round(520 * s)) : int(round(530 * s)), int(round(40 * s)) : int(round(520 * s))] = (210, 120, 40)

        # 绘制两个真实比例 98x98 白框：第 1 件位于无特质高位 y=600s，第 2 件位于常规 y=778s，右边框在 x=138s
        for sy_1080 in (600, 778):
            sy = int(round(sy_1080 * s))
            ey = int(round((sy_1080 + 98) * s))
            xl = int(round(40 * s))
            xr = int(round(138 * s))
            panel[sy:ey, xl : xl + 2] = (230, 230, 230)
            panel[sy:ey, xr : xr + 2] = (230, 230, 230)
            panel[sy : sy + 2, xl : xr + 2] = (230, 230, 230)
            panel[ey - 2 : ey, xl : xr + 2] = (230, 230, 230)

        def _ocr_live(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.x >= int(round(140 * s)) and rect.y < int(round(700 * s)):
                return [OcrBox("迅捷作战粮", rect.x + 6, rect.y + 4, 90, 16)]
            if rect.x >= int(round(140 * s)) and rect.y >= int(round(700 * s)):
                return [OcrBox("变形同构体", rect.x + 6, rect.y + 4, 90, 16)]
            return []

        vis = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_live)
        self.assertEqual(
            vis._read_detail_equips(None, panel, operator_name="溯光星源"),
            ["迅捷作战粮", "变形同构体"],
        )

        # 仅有左竖条 + 右侧孤立单点亮点（非成对白框）必须拒绝，绝不误读
        noisy = np.zeros((h, w, 3), dtype=np.uint8)
        sy = int(round(778 * s))
        ey = int(round((778 + 98) * s))
        noisy[sy:ey, int(round(40 * s)) : int(round(42 * s))] = (230, 230, 230)
        noisy[sy + 20, int(round(138 * s))] = (230, 230, 230)
        self.assertEqual(vis._read_detail_equips(None, noisy, operator_name="溯光星源"), [])

    def test_round15_double_question_banner_and_negative_guards(self) -> None:
        """第 15 回合真实顶栏「回合 ??」应稳定识别为 (15, True)，同时守住正常数字与反例边界。"""
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        vis_plain = StrongholdVision(self.geo, self.data_dir)

        # 1) 正例：紧凑、带空格、全角双问号、粘连休整词、以及分拆为 2/3 个 OCR 框
        positive_cases = [
            # 实机 live_07.png 常见顶栏 OCR 分布：右侧伴随「休息一下」与血量「14」
            [
                OcrBox("回合??", 443, 20, 71, 23, 0.93),
                OcrBox("休息一下", 583, 17, 116, 26, 1.0),
                OcrBox("14", 792, 20, 40, 23, 1.0),
            ],
            [OcrBox("回合 ??", 443, 20, 76, 23, 0.95)],
            [OcrBox("回合 ？？", 443, 20, 76, 23, 0.95)],
            [OcrBox("回合?? 休整期", 443, 20, 150, 24, 0.95)],
            [OcrBox("回合??休息一下", 443, 20, 160, 24, 0.95)],
            [
                OcrBox("回合", 443, 20, 36, 23, 0.99),
                OcrBox("??", 482, 20, 32, 23, 0.96),
                OcrBox("14", 792, 20, 40, 23, 1.0),
            ],
            [
                OcrBox("回合", 443, 20, 36, 23, 0.99),
                OcrBox("?", 482, 20, 14, 23, 0.94),
                OcrBox("?", 497, 20, 14, 23, 0.94),
            ],
            [
                OcrBox("回合?", 443, 20, 52, 23, 0.95),
                OcrBox("?", 497, 20, 14, 23, 0.94),
            ],
        ]
        for boxes in positive_cases:
            with self.subTest(case=[b.text for b in boxes]):
                self.assertEqual(vis_plain._read_banner_round(None, blank, boxes), (15, True))

        # 2) 正例：首轮 OCR 仅读到「回合」，放大紧邻灰白徽章补读出「??」 -> (15, True)
        badge_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        badge_img[22:42, 480:516] = (170, 170, 170)
        badge_img[26:38, 490:496] = (20, 20, 20)
        badge_img[26:38, 502:508] = (20, 20, 20)
        vis_zoom = StrongholdVision(
            self.geo,
            self.data_dir,
            ocr_fn=lambda _img, _rect: [OcrBox("??", 8, 8, 40, 24, 0.99)],
        )
        self.assertEqual(
            vis_zoom._read_banner_round(
                None,
                badge_img,
                [OcrBox("回合", 443, 20, 36, 23, 0.99), OcrBox("14", 792, 20, 40, 23, 1.0)],
            ),
            (15, True),
        )

        # 3) 正例：purchase_phase_active 在 R15「回合??」画面下只接受 round_num=15
        def fake_r15_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [
                    OcrBox("回合??", 443, 20, 71, 23, 0.93),
                    OcrBox("休息一下", 583, 17, 116, 26, 1.0),
                    OcrBox("14", 792, 20, 40, 23, 1.0),
                ]
            if rect.x > 900 and rect.y < 160:
                return [OcrBox("准备就绪", 1140, 88, 95, 28, 0.99)]
            return []

        vis_r15 = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_r15_ocr)
        st_r15 = vis_r15.read_state(None, blank, read_shop=False)
        self.assertEqual((st_r15.round_num, st_r15.is_question_round, st_r15.is_rest_phase), (15, True, True))
        self.assertTrue(vis_r15.purchase_phase_active(None, blank, round_num=15))
        self.assertFalse(vis_r15.purchase_phase_active(None, blank, round_num=14))
        self.assertFalse(vis_r15.purchase_phase_active(None, blank, round_num=None))

        # 4) 正常数字与单问号遗留行为不变
        self.assertEqual(
            vis_plain._read_banner_round(
                None,
                blank,
                [
                    OcrBox("回合14", 443, 22, 71, 21, 1.0),
                    OcrBox("休息一下", 593, 18, 106, 25, 1.0),
                    OcrBox("14", 776, 19, 44, 27, 1.0),
                ],
            ),
            (14, False),
        )
        self.assertEqual(
            vis_plain._read_banner_round(None, blank, [OcrBox("回合 7", 443, 22, 65, 21, 1.0)]),
            (7, False),
        )
        self.assertEqual(
            vis_plain._read_banner_round(None, blank, [OcrBox("回合 ? 休整期", 440, 20, 200, 32, 0.95)]),
            (None, True),
        )

        # 5) 反例：空读数、普通失败、其它区域问号、旁边血量 14、结算「通过回合 14」、超长问号或数字粘连
        negative_cases = [
            [],
            [OcrBox("14", 792, 20, 40, 23, 1.0)],
            [OcrBox("休息一下??", 583, 17, 130, 26, 0.95)],
            [OcrBox("??", 620, 20, 32, 23, 0.95)],
            [OcrBox("回合", 443, 20, 36, 23, 0.99), OcrBox("??", 540, 20, 32, 23, 0.95)],
            [OcrBox("回合", 443, 20, 36, 23, 0.99), OcrBox("14", 792, 20, 40, 23, 1.0)],
            [OcrBox("通过回合 14", 443, 20, 120, 23, 0.99)],
            [OcrBox("通过", 400, 20, 40, 23, 0.99), OcrBox("回合14", 443, 20, 71, 23, 0.99)],
            [OcrBox("通过回合 ??", 443, 20, 120, 23, 0.99)],
            [OcrBox("回合???", 443, 20, 82, 23, 0.95)],
            [OcrBox("回合??4", 443, 20, 82, 23, 0.95)],
        ]
        for boxes in negative_cases:
            with self.subTest(negative=[b.text for b in boxes]):
                self.assertEqual(vis_plain._read_banner_round(None, blank, boxes), (None, False))

    def test_detail_elite_level_digits_glued_and_conflict_guards(self) -> None:
        """干员详情栏等级→精锐映射：纯数字子区、LV粘连(160/L60/V60)、防阶数/商店/裸LV混同与冲突保守判未知。"""
        w, h = 1280, 720
        s = self.geo.base_scale(w, h)
        base_panel = np.zeros((h, w, 3), dtype=np.uint8)
        base_panel[int(round(520 * s)) : int(round(530 * s)), int(round(40 * s)) : int(round(520 * s))] = (210, 120, 40)
        lv_roi = self.geo.roi_detail_level(w, h)
        digits_roi = self.geo.roi_detail_level_digits(w, h)
        self.assertGreater(digits_roi.x, lv_roi.x)
        self.assertGreater(digits_roi.y, lv_roi.y)

        vis_base = StrongholdVision(self.geo, self.data_dir)
        # 1) 实机高频粘连正例：R15 精锐华法琳 '160'、精锐迷迭香 'L60'、2阶普通 'V60'
        for op_name, glued_text, exp_elite, exp_lv in (
            ("华法琳", "160", 1, 60),
            ("迷迭香", "L60", 1, 60),
            ("折光", "V60", 0, 60),
            ("夏栎", "150", 1, 50),
            ("真理", "155", 1, 55),
        ):
            with self.subTest(glued=(op_name, glued_text)):
                boxes = [OcrBox(glued_text, lv_roi.x, lv_roi.y + 4, lv_roi.w - 2, lv_roi.h - 4, 0.85)]
                self.assertEqual(
                    vis_base._parse_detail_level_and_elite(None, base_panel, op_name, boxes),
                    (exp_elite, exp_lv),
                )

        # 2) 主栏误读 '7' 或出现冲突 ['L1', '60'] 时，优先切纯数字子区 roi_detail_level_digits 纠偏
        def ocr_digits_fix(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect == digits_roi:
                return [OcrBox("1", rect.x + 4, rect.y + 4, 24, 30, 0.98)]
            return []

        vis_fix = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_digits_fix)
        conflict_main = [
            OcrBox("LV1", lv_roi.x, lv_roi.y + 4, 32, 24, 0.70),
            OcrBox("60", lv_roi.x + 20, lv_roi.y + 4, 40, 28, 0.80),
        ]
        self.assertEqual(
            vis_fix._parse_detail_level_and_elite(None, base_panel, "华法琳", conflict_main),
            (0, 1),
        )

        # 3) 双增强结果冲突保护：desat 读 '1'、zoom 读 '60' 时必须保守返回 (None, None) 不盲猜
        textured_panel = base_panel.copy()
        textured_panel[digits_roi.y : digits_roi.y + digits_roi.h, digits_roi.x : digits_roi.x + digits_roi.w] = (30, 30, 30)
        textured_panel[digits_roi.y + 6 : digits_roi.y + 30, digits_roi.x + 8 : digits_roi.x + 28] = (240, 240, 240)
        enh_calls = {"n": 0}

        def ocr_conflict_enh(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect == digits_roi:
                return [OcrBox("7", rect.x + 4, rect.y + 4, 24, 30, 0.65)]
            if rect.x == 0 and rect.y == 0:
                enh_calls["n"] += 1
                txt = "1" if enh_calls["n"] == 1 else "60"
                return [OcrBox(txt, 20, 20, 40, 40, 0.90)]
            return []

        vis_conflict = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_conflict_enh)
        self.assertEqual(
            vis_conflict._parse_detail_level_and_elite(None, textured_panel, "华法琳", []),
            (None, None),
        )

        # 4) 反例：裸 LV、干员阶数 IV/V/VI、商店 LEVEL 5、非目标数字 7/20/1368 绝不误判为精锐或初始
        for bad_txt in ("LV", "IV", "V", "VI", "LEVEL V", "LEVEL 5", "7", "20", "1368", "M1", "E"):
            with self.subTest(bad=bad_txt):
                bad_boxes = [OcrBox(bad_txt, lv_roi.x, lv_roi.y + 4, 48, 28, 0.95)]
                self.assertEqual(
                    vis_base._parse_detail_level_and_elite(None, base_panel, "华法琳", bad_boxes),
                    (None, None),
                )

    def test_per_operator_level_rule_table_aliases_conflicts_and_cross_tier_semantics(self) -> None:
        """逐干员 normalStats/eliteStats 等级查表：全量核对、同数值不同干员精锐语义、特殊别名与冲突安全熔断。"""
        import json
        import tempfile

        w, h = 1280, 720
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        lv_roi = self.geo.roi_detail_level(w, h)
        vis = StrongholdVision(self.geo, self.data_dir)

        # 1) 全量对比 operator_profiles.json 的 221 名干员，逐名核对与 normalStats/eliteStats 100% 一致且零冲突
        profiles_path = self.data_dir / "operator_profiles.json"
        self.assertTrue(profiles_path.is_file())
        prof_ops = json.loads(profiles_path.read_text(encoding="utf-8"))["operators"]
        self.assertGreaterEqual(len(prof_ops), 221)
        self.assertEqual(vis._op_level_conflicts, set())
        for nm, prof in prof_ops.items():
            exp = (int(prof["normalStats"]["level"]), int(prof["eliteStats"]["level"]))
            self.assertEqual(vis.get_operator_level_rule(nm), exp, msg=f"干员 {nm} 等级规则不符")

        # 2) 核实隐藏、别名、替补与自选干员全部可按真实表解析
        for special_op, exp_rule in (
            ("莫菲丝", (1, 60)),
            ("预备干员-先锋", (1, 60)),
            ("预备干员-近卫", (1, 60)),
            ("预备干员-重装", (1, 60)),
            ("预备干员-术师", (1, 60)),
            ("“暴躁铁皮”", (1, 60)),
            ("暴躁铁皮", (1, 60)),
            ("盟约·辅助干员", (1, 60)),
            ("Pith", (1, 60)),
            ("Pith（优等生）", (1, 60)),
            ("Pith(优等生)", (1, 60)),
            ("阿米娅", (1, 60)),
            ("医疗阿米娅", (1, 60)),
            ("阿米娅(医疗)", (1, 60)),
            ("阿米娅（医疗）", (1, 60)),
            ("领主·Sharp", (1, 60)),
            ("夏栎", (55, 50)),
            ("角峰", (55, 50)),
            ("折光", (60, 55)),
            ("承曦格雷伊", (60, 55)),
            ("真理", (60, 55)),
            ("华法琳", (1, 60)),
            ("迷迭香", (1, 60)),
        ):
            with self.subTest(special_op=special_op):
                self.assertEqual(vis.get_operator_level_rule(special_op), exp_rule)

        # 3) 同数值不同干员等级语义相反（LV 55 / LV 60 / LV 50 / LV 1），且绝不把错读 '7' 强改为 1
        cross_cases = [
            # LV 55: 1阶=初始(0), 2阶=精锐(1), 3-6阶=非法(None)
            ("夏栎", "55", (0, 55)),
            ("角峰", "55", (0, 55)),
            ("折光", "55", (1, 55)),
            ("承曦格雷伊", "55", (1, 55)),
            ("华法琳", "55", (None, None)),
            ("迷迭香", "55", (None, None)),
            # LV 60: 2阶=初始(0), 3-6阶/隐藏/替补=精锐(1), 1阶=非法(None)
            ("折光", "60", (0, 60)),
            ("承曦格雷伊", "60", (0, 60)),
            ("华法琳", "60", (1, 60)),
            ("迷迭香", "60", (1, 60)),
            ("莫菲丝", "60", (1, 60)),
            ("预备干员-先锋", "60", (1, 60)),
            ("盟约·辅助干员", "60", (1, 60)),
            ("“暴躁铁皮”", "60", (1, 60)),
            ("医疗阿米娅", "60", (1, 60)),
            ("夏栎", "60", (None, None)),
            # LV 50: 仅 1阶=精锐(1)
            ("夏栎", "50", (1, 50)),
            ("角峰", "50", (1, 50)),
            ("折光", "50", (None, None)),
            ("华法琳", "50", (None, None)),
            # LV 1: 仅 3-6阶/替补=初始(0)
            ("华法琳", "1", (0, 1)),
            ("迷迭香", "1", (0, 1)),
            ("莫菲丝", "1", (0, 1)),
            ("预备干员-术师", "1", (0, 1)),
            ("Pith", "1", (0, 1)),
            ("夏栎", "1", (None, None)),
            ("折光", "1", (None, None)),
            # 严禁把错误 OCR '7' 强改为 1
            ("华法琳", "7", (None, None)),
            ("迷迭香", "7", (None, None)),
            ("纯烬艾雅法拉", "7", (None, None)),
        ]
        for op_nm, lv_txt, expected in cross_cases:
            with self.subTest(case=(op_nm, lv_txt)):
                boxes = [OcrBox(lv_txt, lv_roi.x + 16, lv_roi.y + 8, 36, 28, 0.95)]
                self.assertEqual(vis._parse_detail_level_and_elite(None, blank, op_nm, boxes), expected)

        # 4) 未知干员与占位名「甄选干员」绝不套用默认卡阶/全局阈值
        for unknown_nm in ("甄选干员", "未知新干员ABC", ""):
            self.assertIsNone(vis.get_operator_level_rule(unknown_nm))
            for lv_txt in ("1", "50", "55", "60"):
                boxes = [OcrBox(lv_txt, lv_roi.x + 16, lv_roi.y + 8, 36, 28, 0.95)]
                self.assertEqual(vis._parse_detail_level_and_elite(None, blank, unknown_nm, boxes), (None, None))

        # 5) 跨表冲突安全熔断：若 chess.json 某干员等级与 operator_profiles.json 冲突，该干员立即退化为未知(None)
        with tempfile.TemporaryDirectory() as td:
            aa_tmp = Path(td)
            conflict_chess = {
                "c_a": {"chessId": "c_a", "baseId": "c_a", "isGolden": False, "isDiy": False, "name": "华法琳", "status": {"phase": 1, "level": 55}},
                "c_b": {"chessId": "c_b", "baseId": "c_a", "isGolden": True, "isDiy": False, "name": "华法琳", "status": {"phase": 2, "level": 50}},
            }
            (aa_tmp / "chess.json").write_text(json.dumps(conflict_chess, ensure_ascii=False), encoding="utf-8")
            vis_conf = StrongholdVision(self.geo, self.data_dir, alphaark_data_dir=aa_tmp)
            self.assertIn("华法琳", vis_conf._op_level_conflicts)
            self.assertIsNone(vis_conf.get_operator_level_rule("华法琳"))
            boxes60 = [OcrBox("60", lv_roi.x + 16, lv_roi.y + 8, 36, 28, 0.95)]
            self.assertEqual(vis_conf._parse_detail_level_and_elite(None, blank, "华法琳", boxes60), (None, None))
            # 不受影响的其他干员仍正常解析
            self.assertEqual(vis_conf.get_operator_level_rule("迷迭香"), (1, 60))

    def test_empty_shooting_platform_detail_treated_as_deployable_empty_cell(self) -> None:
        """m02/m03 空「射击台」点击弹左栏详情(无特质/天赋)应判为空位，防顶部噪点误匹配「年」，且守住真占格与背景误判反例。"""
        w, h = 1280, 720
        s = self.geo.base_scale(w, h)
        panel = np.zeros((h, w, 3), dtype=np.uint8)
        panel[int(round(520 * s)) : int(round(530 * s)), int(round(40 * s)) : int(round(520 * s))] = (210, 120, 40)

        # 1) 正例：实机 m03 (4,1)/(5,1) 空射击台 + 顶部盟约栏低置信噪点「年」(score=0.25)
        #    -> 在进全屏/mid_roi 兜底前直接判为 terrain_platform，绝不误匹配「年」
        scanned_mid = False

        def ocr_platform_with_bg_noise(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            nonlocal scanned_mid
            if rect.x >= int(w * 0.20) and rect.w >= int(w * 0.50):
                scanned_mid = True
                return [
                    OcrBox("远见", 843, 113, 32, 19, 1.0),
                    OcrBox("年", 845, 72, 26, 26, 0.25),
                ]
            return [
                OcrBox("射击台", 14, 182, 71, 29, 1.0),
                OcrBox("攻击O", 14, 244, 46, 18, 0.93),
                OcrBox("防御O", 15, 260, 45, 19, 0.83),
                OcrBox("技能", 61, 359, 39, 23, 1.0),
                OcrBox("被动", 115, 421, 38, 22, 1.0),
                OcrBox("可将高台干员部署于其上", 95, 446, 179, 20, 1.0),
                OcrBox("生命", 332, 334, 33, 20, 1.0),
                OcrBox("100/100", 377, 333, 75, 21, 1.0),
            ]

        vis_plat = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_platform_with_bg_noise)
        rd_plat = vis_plat.read_detail_panel(None, panel, expected_kind="operator")
        self.assertIsNone(rd_plat.name)
        self.assertEqual(rd_plat.kind, "terrain_platform")
        self.assertIs(rd_plat.panel_opened, False)
        self.assertFalse(scanned_mid, "空射击台应直接短路返回，不应继续触发 mid_roi 兜底扫描")

        # 2) 正例：真实单字干员「年」在左标题区 -> 正常识别，不被单字护栏误杀
        def ocr_real_nian(_img: np.ndarray, _rect: PixelRect) -> list[OcrBox]:
            return [
                OcrBox("年", 14, 182, 32, 29, 0.98),
                OcrBox("LV 1", 112, 211, 56, 30, 0.99),
                OcrBox("特质", 34, 360, 37, 22, 1.0),
                OcrBox("天赋", 359, 360, 37, 22, 1.0),
            ]

        vis_nian = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_real_nian)
        rd_nian = vis_nian.read_detail_panel(None, panel, expected_kind="operator")
        self.assertEqual(rd_nian.name, "年")
        self.assertEqual(rd_nian.kind, "operator")
        self.assertIs(rd_nian.panel_opened, True)

        # 3) 反例 1：含「特质/天赋」干员页签的未识别干员面板（即便正文提到射击台）-> 绝不判空，保持 panel_opened=True
        def ocr_unknown_op(_img: np.ndarray, _rect: PixelRect) -> list[OcrBox]:
            return [
                OcrBox("未知新干员", 14, 182, 90, 29, 0.95),
                OcrBox("攻击450", 14, 244, 60, 18, 0.99),
                OcrBox("特质", 34, 360, 37, 22, 1.0),
                OcrBox("天赋", 359, 360, 37, 22, 1.0),
                OcrBox("射击台", 95, 446, 60, 20, 0.9),
                OcrBox("生命", 332, 334, 33, 20, 1.0),
                OcrBox("1600/1600", 377, 333, 82, 21, 1.0),
            ]

        vis_unk = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_unknown_op)
        rd_unk = vis_unk.read_detail_panel(None, panel, expected_kind="operator")
        self.assertIsNone(rd_unk.name)
        self.assertNotEqual(rd_unk.kind, "terrain_platform")
        self.assertIs(rd_unk.panel_opened, True)

        # 4) 反例 2：已知干员站在射击台上（即便偶发漏扫特质页签、正文含部署于其上）-> 仍识别为真实干员，绝不判空
        def ocr_real_op_on_platform(_img: np.ndarray, _rect: PixelRect) -> list[OcrBox]:
            return [
                OcrBox("夏栎", 14, 182, 60, 29, 0.99),
                OcrBox("LV 55", 112, 211, 56, 30, 0.99),
                OcrBox("可将高台干员部署于其上", 95, 446, 179, 20, 0.95),
            ]

        vis_real_on_plat = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_real_op_on_platform)
        rd_real_on_plat = vis_real_on_plat.read_detail_panel(None, panel, expected_kind="operator")
        self.assertEqual(rd_real_on_plat.name, "夏栎")
        self.assertEqual(rd_real_on_plat.kind, "operator")
        self.assertIs(rd_real_on_plat.panel_opened, True)

        # 5) 反例 3：未知干员漏扫特质页签、左标题是其他非射击台汉字名 -> 保守不判为空位
        def ocr_unknown_no_tab_other_title(_img: np.ndarray, _rect: PixelRect) -> list[OcrBox]:
            return [
                OcrBox("未收录干员甲", 14, 182, 110, 29, 0.95),
                OcrBox("可将高台干员部署于其上", 95, 446, 179, 20, 0.95),
            ]

        vis_unk_notab = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_unknown_no_tab_other_title)
        rd_unk_notab = vis_unk_notab.read_detail_panel(None, panel, expected_kind="operator")
        self.assertIsNone(rd_unk_notab.name)
        self.assertNotEqual(rd_unk_notab.kind, "terrain_platform")
        self.assertIs(rd_unk_notab.panel_opened, True)

        # 6) 反例 4：无左栏详情面板弹出（panel_open=False, diff_roi=None）时，仅背景文字含「射击台」/「年」
        #    -> 绝不可误判为 terrain_platform，也绝不可误匹配背景单字「年」
        bg_no_panel = np.full((h, w, 3), 24, dtype=np.uint8)
        bg_no_panel[10, 10] = (80, 80, 80)

        def ocr_bg_only_platform_and_noise(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.x >= int(w * 0.20) and rect.w >= int(w * 0.50):
                return [OcrBox("年", 845, 72, 26, 26, 0.25)]
            return [
                OcrBox("射击台", 14, 182, 71, 29, 0.99),
                OcrBox("可将高台干员部署于其上", 95, 446, 179, 20, 0.99),
            ]

        vis_bg_only = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_bg_only_platform_and_noise)
        rd_bg_only = vis_bg_only.read_detail_panel(None, bg_no_panel, expected_kind="operator")
        self.assertIsNone(rd_bg_only.name)
        self.assertNotEqual(rd_bg_only.kind, "terrain_platform")

        # 7) 反例 5：未知左侧面板打开（非射击台）+ mid_roi 顶部盟约栏出现低置信「年」-> 拦截单字噪点，安全保持 name=None, panel_opened=True
        def ocr_unknown_panel_with_mid_nian(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.x >= int(w * 0.20) and rect.w >= int(w * 0.50):
                return [
                    OcrBox("远见", 843, 113, 32, 19, 1.0),
                    OcrBox("年", 845, 72, 26, 26, 0.25),
                ]
            return [
                OcrBox("神秘未知名", 14, 182, 95, 29, 0.95),
                OcrBox("特质", 34, 360, 37, 22, 1.0),
            ]

        vis_mid_noise = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_unknown_panel_with_mid_nian)
        rd_mid_noise = vis_mid_noise.read_detail_panel(None, panel, expected_kind="operator")
        self.assertIsNone(rd_mid_noise.name)
        self.assertIs(rd_mid_noise.panel_opened, True)

    def test_coop_strategy_top_roi_my_turn_priority_and_locked_bleed_guard(self) -> None:
        """校验联机策略页拓宽 top_roi、己方回合优先于左侧队友等待文案，以及详情栏全部锁定词均防第 4 列串扰。"""
        w, h = 1280, 720
        blank = np.full((h, w, 3), 24, dtype=np.uint8)

        def _intersect_ocr(all_boxes: list[OcrBox]):
            def _fn(_img: np.ndarray, roi: PixelRect) -> list[OcrBox]:
                rx0, ry0, rx1, ry1 = roi.x, roi.y, roi.x + roi.w, roi.y + roi.h
                return [
                    b for b in all_boxes
                    if (b.x < rx1 and b.x + b.w > rx0 and b.y < ry1 and b.y + b.h > ry0)
                ]
            return _fn

        # 1) 顶部右上角「正在选择策略」(x=920, y=48) 落在旧 roi_top_banner 外，coop_mode=True 拓宽 top_roi 后必须检出并返回 False
        boxes_wait_hdr = [
            OcrBox("2/3选择策略", 560, 20, 140, 30, 0.99),
            OcrBox("正在选择策略", 920, 48, 120, 25, 0.99),
        ]
        vis_wait_hdr = StrongholdVision(self.geo, self.data_dir, ocr_fn=_intersect_ocr(boxes_wait_hdr))
        ok_w, cands_w, btn_w = vis_wait_hdr.read_strategy_pick_screen(None, blank, coop_mode=True)
        self.assertFalse(ok_w)
        self.assertEqual(cands_w, [])
        self.assertIsNone(btn_w)

        # 2) 顶部命中「请选择策略」(COOP_MY_TURN_TOKENS) 且左侧队友栏含「等待选择」/「等待队友」-> 必须判定为己方回合不死锁
        boxes_my_turn_left_wait = [
            OcrBox("2/3选择策略", 560, 20, 140, 30, 0.99),
            OcrBox("请选择策略", 940, 20, 140, 32, 0.99),
            OcrBox("等待选择", 90, 280, 100, 28, 0.99),
            OcrBox("等待队友", 90, 420, 100, 28, 0.99),
            OcrBox("确认选择", 1040, 620, 120, 36, 0.99),
        ]
        vis_my_turn = StrongholdVision(self.geo, self.data_dir, ocr_fn=_intersect_ocr(boxes_my_turn_left_wait))
        ok_m, _cands_m, btn_m = vis_my_turn.read_strategy_pick_screen(None, blank, coop_mode=True)
        self.assertTrue(ok_m)
        self.assertEqual(btn_m, (1100, 638))

        # 3) 即使顶部漏读「请选择策略」，仅左侧队友栏 (cx < 0.55w) 含等待文案不拦截；右侧按钮区 (cx >= 0.55w) 含「等待选择」必须拦截
        boxes_left_only = [
            OcrBox("2/3选择策略", 560, 20, 140, 30, 0.99),
            OcrBox("等待队友", 110, 300, 100, 28, 0.99),
        ]
        vis_left_only = StrongholdVision(self.geo, self.data_dir, ocr_fn=_intersect_ocr(boxes_left_only))
        ok_lo, _, _ = vis_left_only.read_strategy_pick_screen(None, blank, coop_mode=True)
        self.assertTrue(ok_lo)

        boxes_right_wait = [
            OcrBox("2/3选择策略", 560, 20, 140, 30, 0.99),
            OcrBox("等待选择", 1070, 645, 110, 32, 0.99),
        ]
        vis_right_wait = StrongholdVision(self.geo, self.data_dir, ocr_fn=_intersect_ocr(boxes_right_wait))
        ok_rw, cands_rw, btn_rw = vis_right_wait.read_strategy_pick_screen(None, blank, coop_mode=True)
        self.assertFalse(ok_rw)
        self.assertEqual(cands_rw, [])
        self.assertIsNone(btn_rw)

        # 4) read_strategy_detail_panel 对全部 COOP_STRATEGY_LOCKED_TOKENS 均过滤 x < 0.75w 的右列串扰，仅 x >= 0.75w 生效
        dark_detail = np.zeros((h, w, 3), dtype=np.uint8)
        for tok in ("已禁用", "已被占用", "未解锁", "队友已选"):
            with self.subTest(locked_token=tok):
                bleed_boxes = [
                    OcrBox(tok, 860, 300, 80, 26, 0.99),  # cx = 900 < 960 (0.75 * 1280)
                    OcrBox("众志合一", 1020, 220, 120, 30, 0.99),
                    OcrBox("确认选择", 1040, 620, 120, 34, 0.99),
                ]
                vis_bleed = StrongholdVision(self.geo, self.data_dir, ocr_fn=_intersect_ocr(bleed_boxes))
                sid_b, pt_b, lit_b = vis_bleed.read_strategy_detail_panel(None, dark_detail)
                self.assertEqual(sid_b, "band_amiya")
                self.assertEqual(pt_b, (1100, 637))
                self.assertTrue(lit_b)

                real_lock_boxes = [
                    OcrBox(tok, 1020, 560, 100, 26, 0.99),  # cx = 1070 >= 960
                    OcrBox("众志合一", 1020, 220, 120, 30, 0.99),
                    OcrBox("确认选择", 1040, 620, 120, 34, 0.99),
                ]
                vis_lock = StrongholdVision(self.geo, self.data_dir, ocr_fn=_intersect_ocr(real_lock_boxes))
                sid_l, _pt_l, lit_l = vis_lock.read_strategy_detail_panel(None, dark_detail)
                self.assertEqual(sid_l, "band_amiya")
                self.assertFalse(lit_l)

    def test_promo_pick_low_conf_single_slot_precise_ocr_refines_name(self) -> None:
        """晋升三选一 conf < 0.85 的槽位（如单字「锏」/「青枳」）复用单槽精准补读更新置信度，仍低于 0.85 时保持 uncertain。"""
        from unittest import mock

        w, h = 1280, 720
        img = np.full((h, w, 3), 24, dtype=np.uint8)
        r3 = self.geo.shop_card_rect(3, w, h, 1.0, theme="terminal")
        r4 = self.geo.shop_card_rect(4, w, h, 1.0, theme="terminal")
        r5 = self.geo.shop_card_rect(5, w, h, 1.0, theme="terminal")
        strip_roi = self.geo.roi_shop_strip(w, h)

        # 1) 非 classic（terminal）：整条 OCR 读出 锏(0.72) / 青枳(0.76) / 山(0.95)，单槽红通道补读提升至 >= 0.94
        sub_calls: list[PixelRect] = []

        def _ocr_promo_non_classic(_im: np.ndarray, roi: PixelRect) -> list[OcrBox]:
            if roi.y == 0:
                return [OcrBox("回合 10 休息一下 晋升", 440, 20, 240, 32, 0.99)]
            if roi.y < 160 and roi.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28, 0.99)]
            if roi.x > 1000 and roi.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24, 0.99)]
            if roi == strip_roi:
                return [
                    OcrBox("锏", r3.x + 28, r3.y + r3.h - 46, 26, 20, 0.72),
                    OcrBox("青枳", r4.x + 28, r4.y + r4.h - 46, 54, 20, 0.76),
                    OcrBox("山", r5.x + 28, r5.y + r5.h - 46, 26, 20, 0.95),
                ]
            if roi.h <= 60 and roi.y > 550:
                sub_calls.append(roi)
                if r3.x <= roi.x < r3.x + r3.w:
                    return [OcrBox("锏", roi.x + 4, roi.y + 4, 24, 20, 0.96)]
                if r4.x <= roi.x < r4.x + r4.w:
                    return [OcrBox("青枳", roi.x + 4, roi.y + 4, 48, 20, 0.94)]
            return []

        vis_nc = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_promo_non_classic)
        st_nc = vis_nc.read_state(None, img, read_shop=True)
        self.assertTrue(st_nc.in_promo_pick)
        self.assertEqual(st_nc.shop_cards[3].name, "锏")
        self.assertFalse(st_nc.shop_cards[3].uncertain)
        self.assertGreaterEqual(st_nc.shop_cards[3].confidence, 0.95)
        self.assertEqual(st_nc.shop_cards[4].name, "青枳")
        self.assertFalse(st_nc.shop_cards[4].uncertain)
        self.assertGreaterEqual(st_nc.shop_cards[4].confidence, 0.93)
        self.assertEqual(st_nc.shop_cards[5].name, "山")
        self.assertFalse(st_nc.shop_cards[5].uncertain)
        self.assertEqual(st_nc.uncertain_shop_slots, [])
        self.assertEqual(len(sub_calls), 2)

        # 2) 反例：补读后置信度仍 < 0.85 时，不得降阈值放行，必须继续标 uncertain
        def _ocr_promo_still_low(_im: np.ndarray, roi: PixelRect) -> list[OcrBox]:
            if roi.h <= 60 and roi.y > 550:
                return [OcrBox("锏", roi.x + 4, roi.y + 4, 24, 20, 0.70)]
            return _ocr_promo_non_classic(_im, roi)

        vis_low = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_promo_still_low)
        st_low = vis_low.read_state(None, img, read_shop=True)
        self.assertTrue(st_low.in_promo_pick)
        self.assertTrue(st_low.shop_cards[3].uncertain)
        self.assertIn(3, st_low.uncertain_shop_slots)
        self.assertFalse(st_low.shop_cards[5].uncertain)

        # 3) classic 主题：conf < 0.85 槽位优先调用 _classic_card_name，高置信槽位不重复调用
        import agent.classic_shop as classic_shop_mod

        c_rects = [self.geo.shop_card_rect(i, w, h, 1.0) for i in range(6)]
        c_lbl3 = classic_shop_mod.name_rect(c_rects[3])
        c_lbl5 = classic_shop_mod.name_rect(c_rects[5])

        def _ocr_promo_classic(_im: np.ndarray, roi: PixelRect) -> list[OcrBox]:
            if roi.y == 0:
                return [OcrBox("回合 10 休息一下 晋升", 440, 20, 240, 32, 0.99)]
            if roi.y < 160 and roi.x > 900:
                return [OcrBox("准备就绪", 1140, 88, 95, 28, 0.99)]
            if roi.x > 1000 and roi.y > 580:
                return [OcrBox("收起", 1160, 655, 60, 24, 0.99)]
            if roi == strip_roi:
                return [
                    OcrBox("锏", c_lbl3.x + 8, c_lbl3.y + 2, 24, max(12, c_lbl3.h - 4), 0.70),
                    OcrBox("山", c_lbl5.x + 8, c_lbl5.y + 2, 24, max(12, c_lbl5.h - 4), 0.96),
                ]
            return []

        vis_cls = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_promo_classic)
        with (
            mock.patch.object(classic_shop_mod, "panel_scale", return_value=1.0),
            mock.patch.object(classic_shop_mod, "tag_strip", return_value={}),
            mock.patch.object(classic_shop_mod, "free_pick", return_value=True),
            mock.patch.object(classic_shop_mod, "infer_upgrade_column", return_value=None),
            mock.patch.object(vis_cls, "_classic_prices", return_value={}),
            mock.patch.object(vis_cls, "_classic_card_name", return_value=("锏", "operator", 0.97)) as m_cls_name,
        ):
            st_cls = vis_cls.read_state(None, img, read_shop=True)
        self.assertTrue(st_cls.in_promo_pick)
        self.assertEqual(m_cls_name.call_count, 1)
        self.assertEqual(st_cls.shop_cards[3].name, "锏")
        self.assertFalse(st_cls.shop_cards[3].uncertain)
        self.assertAlmostEqual(st_cls.shop_cards[3].confidence, 0.97, places=4)
        self.assertEqual(st_cls.uncertain_shop_slots, [])


if __name__ == "__main__":
    unittest.main()
