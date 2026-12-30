"""Shared Maa OCR initialization for the live runner, calibration and offline replays."""
from __future__ import annotations

from pathlib import Path

from maa.controller import CustomController
from maa.pipeline import JOCR, JRecognitionType
from maa.tasker import Tasker
from maa.toolkit import Toolkit


def create_ocr_resource(*, force_cpu=False):
    from maa.resource import Resource

    # Select the provider before post_bundle. Automatic hardware setup can outlast
    # the calibration worker's whole time budget on a cold Windows profile.
    resource = Resource()
    from . import gpu_settings as gpu
    if not force_cpu and gpu.enabled("ocr"):
        try:
            idx = gpu.device()
            if resource.use_directml(idx):
                gpu.report("ocr", f"DirectML · GPU {idx} 已配置")
                return resource
        except Exception as exc:
            print("[OCR] DirectML 初始化失败", exc, flush=True)
        resource = Resource()
    gpu.report("ocr", "CPU 回退" if gpu.enabled("ocr") else "CPU")
    choose_cpu = getattr(resource, "use_cpu", None) or getattr(resource, "set_cpu", None)
    if not choose_cpu or not choose_cpu():
        raise RuntimeError("Maa 无法启用 CPU 识别，请检查随包的 Maa 运行库")
    return resource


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
        self._resource = create_ocr_resource()
        self._tasker = Tasker()
        if not (self._controller.post_connection().wait().succeeded
                and self._resource.post_bundle(bundle).wait().succeeded
                and self._tasker.bind(self._resource, self._controller) and self._tasker.inited):
            raise RuntimeError("离线 OCR 初始化失败")
        self._params = self._resource.get_node_data("Stronghold_OCR_ROI")["recognition"]["param"]

    def run_recognition(self, name, image, pipeline_override):
        if name != "Stronghold_OCR_ROI":
            raise ValueError("仅支持区域 OCR")
        return self.read_region(image, pipeline_override[name]["roi"])

    def read_region(self, image, roi):
        param = JOCR(**{**self._params, "roi": roi})
        result = self._tasker.post_recognition(JRecognitionType.OCR, param, image).wait().get()
        if not result or not result.nodes:
            raise RuntimeError("本次 OCR 未返回结果")
        return result.nodes[0].recognition
