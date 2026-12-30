"""Read a frozen calibration frame in a separate, device-free Maa tasker.

The workbench supplies one validated geometry and an in-memory PNG on stdin.
Starting a private process keeps Maa's global toolkit settings and OCR buffers
independent of a running game task.
"""
from __future__ import annotations

import json
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .maa_ocr import OfflineOCR
from .geometry import StrongholdGeometry
from .onnx_brain import resolve_data_dir
from env import GameCatalog  # onnx_brain resolves the bundled simulation module
from .vision import StrongholdVision


def inspect_frame(context: OfflineOCR, image: np.ndarray, config: dict) -> dict:
    data = resolve_data_dir()
    geo = StrongholdGeometry(data, roi_config_path=None)
    geo.set_roi_config(config)
    vision = StrongholdVision(geo, data)
    with vision.same_frame_ocr(context, image):
        st = vision.read_state(context, image)
        if not st.classic_ui_scale or not st.shop_expanded:
            raise ValueError("没有识别到展开的经典商店，请核对有效画面和参考帧")
        selected = vision.selected_shop_slot(image, k=st.classic_ui_scale, context=context)
    hand = vision.scan_bench_slots(image, k=st.classic_ui_scale)
    equip = vision.scan_equip_slots(
        image, k=st.classic_ui_scale, occupied_bench_slots=[s.slot for s in hand if s.occupied],
    )
    mid, _, _ = vision.recognize_board_map(image)
    occupied = None
    overlaps = []
    covered = vision.has_detail_panel(image)
    if mid and not covered:
        board = GameCatalog.load(data).maps.get(mid)
        if board:
            scan = vision.scan_board(image, board.tiles)
            occupied = sorted(scan.scores)
            overlaps = [[col, row, region] for (col, row), region in sorted(scan.overlaps.items())]

    def states(readings):
        return ["occluded" if r.occluded else "occupied" if r.occupied else "none" for r in readings]

    slots = []
    for slot in range(6):
        card = st.shop_cards.get(slot)
        slots.append({
            "slot": slot, "name": card.name if card else "", "price": card.price if card else None,
            "uncertain": slot in st.uncertain_shop_slots or bool(card and card.uncertain),
            "selected": slot == selected,
        })
    return {
        "ok": True, "slots": slots, "money": st.money, "round_num": st.round_num,
        "hp": st.hp, "level": st.level, "upgrade_cost": st.upgrade_cost,
        "refresh_cost": st.refresh_cost, "remaining_deploy": st.remaining_deploy,
        "promo": st.in_promo_pick, "frozen": st.frozen, "map_id": mid,
        "board": occupied, "board_overlaps": overlaps, "covered": covered, "hand": states(hand), "equip": states(equip),
    }


def main():
    cfg = json.loads(sys.stdin.buffer.readline())
    image = cv2.imdecode(np.frombuffer(sys.stdin.buffer.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("校准图片无法解码，请重新抓一帧")
    with TemporaryDirectory(prefix="roi-") as runtime:
        return inspect_frame(OfflineOCR(runtime), image, cfg)


if __name__ == "__main__":
    try:
        result = main()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        result = {"ok": False, "error": str(exc)}
    print("ROI_RESULT=" + json.dumps(result), flush=True)
