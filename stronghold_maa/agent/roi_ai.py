"""Fast local shop calibration. No device, Maa tasker, network or saved frames."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

from . import classic_shop
from .geometry import StrongholdGeometry
from .vision_ai import VisionAiEngine, detect_shop_gutter_shift, shop_face_box

ROOT = Path(__file__).resolve().parents[1]


def inspect_shop(image: np.ndarray, config: dict, engine: VisionAiEngine) -> dict:
    data = ROOT / "data"
    if not (data / "garrison_maps.json").is_file():
        data = ROOT.parent / "stronghold_rl_ai" / "data"
    geo = StrongholdGeometry(data, roi_config_path=None)
    geo.set_roi_config(config)
    geo.update_viewport_from_image(image)
    k = classic_shop.panel_scale(image, geo) or 1.0
    geo.update_viewport_from_image(image, k=k)
    h, w = image.shape[:2]
    cards = [geo.shop_card_rect(i, w, h, k) for i in range(6)]
    calibrated = bool(config.get("rois", {}).get("classic_cards"))
    faces, digits = engine.get_shop(), engine.get_digits()
    if faces is None and digits is None:
        raise ValueError("未装商店与数字模型，请在设置中安装视觉 AI 组件")
    stable, shift = detect_shop_gutter_shift(image, cards)
    hits = {}
    if faces is not None and stable:
        stable, hits = engine.recognize_shop_slots(image, cards, calibrated=calibrated)
    slots = []
    for i, card in enumerate(cards):
        box = shop_face_box(card, w, h, shift_x=shift, calibrated=calibrated)
        x, y, right, bottom = (round(v * s) for v, s in zip(box, (w/1280, h/720, w/1280, h/720)))
        hit = hits.get(i, {})
        slots.append({
            "slot": i, "name": hit.get("name", ""), "confidence": hit.get("confidence"),
            "face": [x, y, max(1, right - x), max(1, bottom - y)],
        })
    area = geo.roi_money_box(w, h, k)
    x, y, width, height = area.to_roi()
    crop = image[max(0, y):max(0, y + height), max(0, x):max(0, x + width)]
    money, confidence = None, 0.0
    if digits is not None and crop.size:
        value, score = engine.recognize_digits(crop, max_val=99, color_filter="gold_or_light")
        if value is not None and score >= .90:
            money, confidence = int(value), round(float(score), 4)
    return {
        "ok": True, "mode": "ai", "stable": stable, "faces_ready": faces is not None,
        "digits_ready": digits is not None, "slots": slots, "money": money,
        "money_confidence": confidence, "money_box": area.to_roi(),
    }


def main():
    config = json.loads(sys.stdin.buffer.readline())
    png = sys.stdin.buffer.read()
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR) if png else None
    if image is None:
        raise ValueError("校准截图无效，请重新抓一帧")
    return inspect_shop(image, config, VisionAiEngine(ROOT))


if __name__ == "__main__":
    try:
        result = main()
    except (OSError, ValueError, RuntimeError) as exc:
        result = {"ok": False, "error": str(exc)}
    print("ROI_RESULT=" + json.dumps(result), flush=True)
