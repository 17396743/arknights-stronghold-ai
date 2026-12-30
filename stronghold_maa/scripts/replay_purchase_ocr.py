"""在本地截图上回放单个商店卡位的确认按钮识别，不连接游戏或执行输入。"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.geometry import StrongholdGeometry
from agent.maa_ocr import OfflineOCR
from agent.onnx_brain import resolve_data_dir
from agent.vision import ShopSlotReading, StrongholdVision, extract_ocr_boxes_from_maa_result


def replay(paths, slot, scale, runtime):
    context = OfflineOCR(runtime)
    data = resolve_data_dir()
    card = ShopSlotReading(slot, "", "operator")

    def ocr(image, rect):
        boxes = extract_ocr_boxes_from_maa_result(context.read_region(image, rect.to_roi()))
        record.update(roi=rect.to_roi(), boxes=[asdict(box) for box in boxes])
        return boxes

    vision = StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data, ocr_fn=ocr)
    for path in paths:
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法解码截图 {path}")
        vision.geo.update_viewport_from_image(frame, k=scale)
        record = dict(file=path.name, size=list(frame.shape[1::-1]), slot=slot, roi=None, boxes=[])
        point = vision.purchase_confirm_point(context, frame, card, k=scale)
        record["point"] = asdict(point) if point else None
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", type=int, choices=range(6), required=True, help="从左到右的物理槽号 0–5")
    parser.add_argument("--scale", type=float, default=1.0, choices=(0.9, 1.0), help="游戏 UI 缩放")
    parser.add_argument("images", nargs="+", type=Path, help="同一卡位的 Maa 完整截图，按原尺寸读取")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="purchase-ocr-") as tmp:
        replay(args.images, args.slot, args.scale, tmp)
