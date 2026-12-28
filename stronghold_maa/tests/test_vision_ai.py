"""阶段 5 集成测试：视觉 AI 引擎（商店卡面、棋盘小人、装备栏、轻量数字 OCR）与回退机制。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.vision_ai import (  # noqa: E402
    DIGITS_OCR_CONFIDENCE,
    DigitsOcrRecognizer,
    EquipmentBarRecognizer,
    FieldFrameFuser,
    FieldPieceRecognizer,
    ShopFaceRecognizer,
    VisionAiEngine,
    _build_label_name_lookup,
    detect_shop_gutter_shift,
    vision_ai_status,
)
import web_ui  # noqa: E402


LOCAL_SHOP_PACK = Path(
    r"e:\一堆代码\欧耶耶\何忆卫\stronghold_rl_ai\runs\community_models\arkharness_shop_recognition_onnx"
)


def test_real_shop_faces_onnx_cpu_inference() -> None:
    """使用本机已验证的 994 KB shop_faces.onnx 做真实 CPU 推理与背景拒识测试。"""
    model_path = LOCAL_SHOP_PACK / "model" / "classify" / "shop_faces.onnx"
    labels_path = LOCAL_SHOP_PACK / "labels.json"
    if not (model_path.is_file() and labels_path.is_file()):
        pytest.skip("本机未找到 arkharness_shop_recognition_onnx 缓存")

    lookup = _build_label_name_lookup(ROOT)
    assert len(lookup) >= 50
    rec = ShopFaceRecognizer(model_path, labels_path, lookup)
    assert rec._in_h == 104 and rec._in_w == 108

    # 纯黑空白图应被识别为背景或低于置信门槛，安全返回 None 以回退原 OCR
    blank = np.zeros((104, 108, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    hit = rec.classify_crop_rgb(blank)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert hit is None
    assert dt_ms < 250.0


def test_shop_gutter_motion_guard() -> None:
    """卡牌上升过渡帧（仅有下半卡缝无上半卡缝）必须被拦截，避免动画中误分类。"""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    rects = [SimpleNamespace(x=130 + i * 162, y=530, w=140, h=170) for i in range(6)]
    # 在每个卡缝下半段画两条平行亮边（模拟卡片刚冒头），上半段保持纯黑
    for i in range(5):
        mid = (rects[i].x + rects[i].w // 2 + rects[i + 1].x + rects[i + 1].w // 2) // 2
        img[610:655, mid - 6 : mid + 6] = 220
    stable, shift = detect_shop_gutter_shift(img, rects)
    assert stable is False and shift == 0


def test_field_fuser_voting_and_contradiction_reset() -> None:
    """多帧融合器：低置信单帧向高置信历史收敛，棋盘突变立即清空旧帧。"""
    now = [100.0]
    fuser = FieldFrameFuser(window=4, max_age=12.0, clock=lambda: now[0])

    f1 = [{"row": 9, "col": 4, "occupied": True, "p_empty": 0.02, "operator": "拉普兰德", "confidence": 0.96, "dir": "RIGHT", "dir_confidence": 0.95}]
    f2 = [{"row": 9, "col": 4, "occupied": True, "p_empty": 0.03, "operator": "拉普兰德", "confidence": 0.94, "dir": "RIGHT", "dir_confidence": 0.93}]
    f3 = [{"row": 9, "col": 4, "occupied": True, "p_empty": 0.05, "operator": "某低分误识", "confidence": 0.42, "dir": "LEFT", "dir_confidence": 0.40}]

    fuser.fuse("m01:normal", f1)
    now[0] += 0.5
    fuser.fuse("m01:normal", f2)
    now[0] += 0.5
    out = fuser.fuse("m01:normal", f3)
    assert out[0]["operator"] == "拉普兰德"
    assert out[0].get("fused_frames", 0) >= 2

    # 高置信切换成另一干员 -> 触发矛盾清空历史，立刻采信新干员
    now[0] += 0.5
    f4 = [{"row": 9, "col": 4, "occupied": True, "p_empty": 0.01, "operator": "风笛", "confidence": 0.98, "dir": "UP", "dir_confidence": 0.97}]
    out_changed = fuser.fuse("m01:normal", f4)
    assert out_changed[0]["operator"] == "风笛"
    assert "fused_frames" not in out_changed[0]


def test_field_recognizer_summon_owner_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """召唤物同帧核验：另一格无主人时标 owner_missing 并压低置信度；有主人时放行。"""
    meta = {
        "vocab": ["<empty>", "夜莺", "幻影"],
        "summons": ["幻影"],
        "substitutes": {},
        "dirs": ["UP", "RIGHT", "DOWN", "LEFT"],
    }
    meta_p = tmp_path / "field_meta.json"
    meta_p.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    dummy_model = tmp_path / "field_model.onnx"
    dummy_model.write_bytes(b"fake")

    mode = {"with_owner": False}

    class _FakeFieldSession:
        def get_inputs(self):
            return [SimpleNamespace(name="x")]

        def run(self, _out, feed):
            n = feed["x"].shape[0]
            cls_l = np.full((n, 3), -10.0, dtype=np.float32)
            dir_l = np.zeros((n, 4), dtype=np.float32)
            tier_l = np.zeros((n, 12), dtype=np.float32)
            # 默认全空
            cls_l[:, 0] = 10.0
            # 第 0 格放召唤物 幻影
            cls_l[0] = np.array([-10.0, -5.0, 10.0], dtype=np.float32)
            dir_l[0, 1] = 10.0
            tier_l[0, 2] = 10.0
            if mode["with_owner"] and n > 1:
                # 第 1 格放主人 夜莺
                cls_l[1] = np.array([-10.0, 10.0, -5.0], dtype=np.float32)
            return cls_l, dir_l, tier_l

    monkeypatch.setattr("agent.vision_ai._load_ort_session", lambda *_a, **_kw: _FakeFieldSession())
    rec = FieldPieceRecognizer(dummy_model, meta_p)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    tiles = [(9, 3), (9, 4)]

    rows_no_owner = rec.recognize_board(img, stage="m01", view="normal", tiles=tiles, fuse=False)
    assert len(rows_no_owner) == 1
    assert rows_no_owner[0]["summon"] is None
    assert rows_no_owner[0].get("owner_missing") is True
    assert rows_no_owner[0]["confidence"] <= 0.5

    mode["with_owner"] = True
    rows_with_owner = rec.recognize_board(img, stage="m01", view="normal", tiles=tiles, fuse=False)
    summon_row = next(r for r in rows_with_owner if (r["row"], r["col"]) == (9, 3))
    assert summon_row["summon"] == "幻影"
    assert summon_row.get("owner_missing") is not True


def test_equipment_and_digits_recognizers_mock_onnx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """装备栏空槽/金装解码 + 轻量数字 CTC 解码测试。"""
    # 1. EquipmentBarRecognizer
    emeta = tmp_path / "item_meta.json"
    emeta.write_text(json.dumps({"vocab": ["<empty>", "item_test_sword"]}, ensure_ascii=False), encoding="utf-8")
    emodel = tmp_path / "item_model.onnx"
    egold = tmp_path / "item_gold.onnx"
    emodel.write_bytes(b"fake")
    egold.write_bytes(b"fake")

    class _FakeEquipSess:
        def __init__(self, is_gold: bool) -> None:
            self.is_gold = is_gold

        def get_inputs(self):
            return [SimpleNamespace(name="x", shape=[1, 3, 64, 64])]

        def run(self, _out, feed):
            n = feed["x"].shape[0]
            if self.is_gold:
                out = np.tile(np.array([[-5.0, 5.0]], dtype=np.float32), (n, 1))
                return [out]
            out = np.zeros((n, 2), dtype=np.float32)
            out[:, 0] = 10.0  # 默认空槽
            out[0] = np.array([-10.0, 10.0], dtype=np.float32)  # 槽 0 命中装备
            return [out]

    monkeypatch.setattr(
        "agent.vision_ai._load_ort_session",
        lambda p, **_kw: _FakeEquipSess(is_gold=("gold" in Path(p).name)),
    )
    eq_rec = EquipmentBarRecognizer(emodel, emeta, egold, {"item_test_sword": ("测试大剑", "equipment")})
    rows = eq_rec.recognize(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert len(rows) == 5
    assert rows[0]["occupied"] is True and rows[0]["name"] == "测试大剑" and rows[0]["gold"] is True
    assert rows[1]["certain_empty"] is True

    # 2. DigitsOcrRecognizer (CTC decode: blank=0, '0'=1..'9'=10)
    dkeys = tmp_path / "keys.txt"
    dkeys.write_text("\n".join(str(i) for i in range(10)) + "\n", encoding="utf-8")
    dmodel = tmp_path / "rec.onnx"
    dmodel.write_bytes(b"fake")

    class _FakeDigitsSess:
        def get_inputs(self):
            return [SimpleNamespace(name="x", shape=["N", 3, 48, "W"])]

        def run(self, _out, _feed):
            # CTC 序列: [blank, '2', '2', blank, '5', blank] -> 25
            seq = [0, 3, 3, 0, 6, 0]
            logits = np.full((1, len(seq), 12), -10.0, dtype=np.float32)
            for t_i, cid in enumerate(seq):
                logits[0, t_i, cid] = 10.0
            return [logits]

    monkeypatch.setattr("agent.vision_ai._load_ort_session", lambda *_a, **_kw: _FakeDigitsSess())
    d_rec = DigitsOcrRecognizer(dmodel, dkeys)
    val, conf = d_rec.recognize_int(np.full((32, 60, 3), 240, dtype=np.uint8), min_val=0, max_val=99, color_filter="light")
    assert val == 25 and conf >= DIGITS_OCR_CONFIDENCE


def test_vision_ai_status_web_api_and_ui() -> None:
    st = vision_ai_status(ROOT)
    assert set(st.keys()) >= {"shop_faces", "field", "equipment", "ocr_ai", "any_ready"}

    ctrl = web_ui.StrongholdWebController(ROOT)
    api_st = ctrl.get_vision_ai_status()
    assert api_st["ok"] is True and "job" in api_st
    ok_bad, code_bad, _ = ctrl.start_vision_ai_install({"pack": "invalid_pack"})
    assert ok_bad is False and code_bad == 400

    html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "ui" / "console.js").read_text(encoding="utf-8")
    assert 'id="secVisionAi"' in html
    assert 'id="chkVisionAiEnabled"' in html
    assert 'id="btnInstallVisionAi"' in html
    assert 'id="btnInstallOcrV6"' in html
    assert 'id="vaiInstallStatus"' in html and 'role="status"' in html
    assert "async function refreshVisionAiStatus()" in js
    assert "async function installVisionAiPack(" in js
