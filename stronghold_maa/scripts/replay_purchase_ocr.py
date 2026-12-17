"""在本地截图上回放单个商店卡位的确认按钮识别，不连接游戏或执行输入。"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from maa.controller import CustomController
from maa.pipeline import JOCR, JRecognitionType
from maa.resource import Resource
from maa.tasker import Tasker
from maa.toolkit import Toolkit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.geometry import StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.vision import ShopSlotReading, StrongholdVision, extract_ocr_boxes_from_maa_result


class OfflineController(CustomController):
    """仅供 Tasker 绑定。post_recognition 直接接收文件解码后的图像。"""

    def connect(self):
        return True

    def request_uuid(self):
        return "offline-purchase-ocr"


def replay(paths, slot, scale, runtime):
    bundle = ROOT / "resource" / "base"
    for name in ("det.onnx", "rec.onnx", "keys.txt"):
        path = bundle / "model" / "ocr" / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少 OCR 资源 {path}")
    Toolkit.init_option(runtime, {"logging": False, "save_on_error": False, "stdout_level": 1})
    controller = OfflineController()
    resource = Resource()
    tasker = Tasker()
    if not (controller.post_connection().wait().succeeded and resource.post_bundle(bundle).wait().succeeded
            and tasker.bind(resource, controller) and tasker.inited):
        raise RuntimeError("无法初始化 Maa 离线 OCR")
    params = resource.get_node_data("Stronghold_OCR_ROI")["recognition"]["param"]
    data = resolve_data_dir()
    card = ShopSlotReading(slot, "", "operator")

    def ocr(image, rect):
        param = JOCR(**{**params, "roi": rect.to_roi()})
        result = tasker.post_recognition(JRecognitionType.OCR, param, image).wait().get()
        if not result or not result.nodes:
            raise RuntimeError("Maa 未返回 OCR 节点")
        boxes = extract_ocr_boxes_from_maa_result(result.nodes[0].recognition)
        record.update(roi=rect.to_roi(), boxes=[asdict(box) for box in boxes])
        return boxes

    vision = StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data, ocr_fn=ocr)
    for path in paths:
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法解码截图 {path}")
        vision.geo.update_viewport_from_image(frame, k=scale)
        record = dict(file=path.name, size=list(frame.shape[1::-1]), slot=slot, roi=None, boxes=[])
        point = vision.purchase_confirm_point(tasker, frame, card, k=scale)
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
