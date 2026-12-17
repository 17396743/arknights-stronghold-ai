"""Read a frozen calibration frame in a separate, device-free Maa tasker.

The workbench supplies one validated geometry and an in-memory PNG on stdin.
Starting a private process keeps Maa's global toolkit settings and OCR buffers
independent of a running game task.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from maa.controller import CustomController
from maa.pipeline import JOCR, JRecognitionType
from maa.resource import Resource
from maa.tasker import Tasker
from maa.toolkit import Toolkit

from .geometry import StrongholdGeometry
from .onnx_brain import resolve_data_dir
from env import GameCatalog  # onnx_brain resolves the bundled simulation module
from .vision import StrongholdVision


class _ImageOnly(CustomController):
    def connect(self):
        return True

    def request_uuid(self):
        return "offline-roi-check"


class OfflineOCR:
    """Run the normal vision context, including its local contrast retries."""

    def __init__(self, runtime: str):
        bundle = Path(__file__).resolve().parents[1] / "resource" / "base"
        for name in ("det.onnx", "rec.onnx", "keys.txt"):
            if not (bundle / "model" / "ocr" / name).is_file():
                raise FileNotFoundError(f"缺少 OCR 资源 {name}")
        Toolkit.init_option(runtime, {"logging": False, "save_on_error": False, "stdout_level": 1})
        self._controller = _ImageOnly()
        self._resource = Resource()
        self._tasker = Tasker()
        if not (self._controller.post_connection().wait().succeeded
                and self._resource.post_bundle(bundle).wait().succeeded
                and self._tasker.bind(self._resource, self._controller) and self._tasker.inited):
            raise RuntimeError("离线 OCR 初始化失败")
        self._params = self._resource.get_node_data("Stronghold_OCR_ROI")["recognition"]["param"]

    def run_recognition(self, name, image, pipeline_override):
        if name != "Stronghold_OCR_ROI":
            raise ValueError("仅支持区域 OCR")
        param = JOCR(**{**self._params, "roi": pipeline_override[name]["roi"]})
        result = self._tasker.post_recognition(JRecognitionType.OCR, param, image).wait().get()
        if not result or not result.nodes:
            raise RuntimeError("本次 OCR 未返回结果")
        return result.nodes[0].recognition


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
