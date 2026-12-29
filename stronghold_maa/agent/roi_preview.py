"""Read-only calibration snapshots. Each draft uses an isolated game geometry."""
from __future__ import annotations

import json
import subprocess
import sys
from hashlib import blake2s
from pathlib import Path
from threading import Lock
from typing import Any

from .roi_store import ASPECT_PRESETS, ROI_NODE_DEFS, VALID_ASPECT_MODES, normalize_and_validate_roi_config


class RoiPreview:
    """Keep a small set of frozen frames so the image and its boxes never race."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self._frames: dict[str, bytes] = {}
        self._lock = Lock()
        self._reading = Lock()

    def png(self, frame_id: str) -> bytes | None:
        with self._lock:
            return self._frames.get(frame_id)

    def read_draft(self, raw: Any) -> dict[str, Any]:
        """Only previously frozen local frames can be read. Never capture or save."""
        if not isinstance(raw, dict) or not isinstance(raw.get("frame_id"), str):
            raise ValueError("请先加载一张经典商店截图")
        png = self.png(raw["frame_id"])
        if png is None:
            raise ValueError("校准画面已过期，请重新抓一帧")
        cfg, err = normalize_and_validate_roi_config(raw.get("config"))
        if err or cfg is None:
            raise ValueError(err or "无效的识别区草稿")
        mode = raw.get("mode", "full")
        if mode not in ("full", "ai"):
            raise ValueError("未知校准模式")
        module = "agent.roi_ai" if mode == "ai" else "agent.roi_probe"
        if not self._reading.acquire(blocking=False):
            raise RuntimeError("上一帧尚在识别，请稍后再试")
        try:
            result = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-m", module],
                cwd=Path(__file__).resolve().parents[1],
                input=json.dumps(cfg).encode() + b"\n" + png, capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=35,
            )
            prefix = b"ROI_RESULT="
            for line in reversed(result.stdout.splitlines()):
                if not result.returncode and line.startswith(prefix):
                    data = json.loads(line[len(prefix):])
                    if not data.get("ok"):
                        raise ValueError(data.get("error") or "无法识别当前帧")
                    return {**data, "frame_id": raw["frame_id"]}
            if mode == "ai":
                raise RuntimeError("无法启动 AI 校准，请检查本地识图模型和运行环境")
            raise RuntimeError("无法启动离线识别，请检查 MaaFramework 和 OCR 资源")
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("本帧试读超时，请稍后重试") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("未收到有效的离线识别结果") from exc
        finally:
            self._reading.release()

    def _snapshot(self, path: Path, frame_id: str | None):
        import cv2
        import numpy as np

        if frame_id == "":
            return None, None
        if frame_id:
            raw = self.png(frame_id)
            if raw is None:
                raise ValueError("校准画面已过期，请重新抓一帧")
        else:
            try:
                raw = path.read_bytes()
            except OSError:
                return None, None
        try:
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
        except cv2.error:
            img = None
        if img is None or min(img.shape[:2]) < 16:
            return None, None
        if not frame_id:
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                ok, png = cv2.imencode(".png", img)
                if not ok:
                    return None, None
                raw = png.tobytes()
            frame_id = blake2s(raw, digest_size=12).hexdigest()
            with self._lock:
                self._frames.pop(frame_id, None)
                self._frames[frame_id] = raw
                while len(self._frames) > 4:
                    self._frames.pop(next(iter(self._frames)))
        return frame_id, img

    def payload(self, path: Path, config: dict[str, Any], *, frame_id: str | None = None,
                aspect_mode_preview: str | None = None, shop_expanded: bool = True,
                ui_scale: float = 1.0) -> dict[str, Any]:
        from . import classic_shop
        from .geometry import BoardSampling, PixelRect, StrongholdGeometry

        token, img = self._snapshot(path, frame_id)
        h, w = img.shape[:2] if img is not None else (720, 1280)
        geo = StrongholdGeometry(self.data_dir, roi_config_path=None)
        auto = None
        if img is not None:
            x, y, vw, vh = geo.update_viewport_from_image(img)
            auto = [round(n, 6) for n in (x / w, y / h, vw / w, vh / h)]
        mode = str(aspect_mode_preview or "").lower()
        cfg = geo.set_roi_config({**config, "aspect_mode": mode} if mode in VALID_ASPECT_MODES else config)
        k = max(0.5, min(2.0, float(ui_scale or 1)))
        detected = classic_shop.panel_scale(img, geo) if img is not None else None
        if detected:
            k = detected
        if img is not None:
            geo.update_viewport_from_image(img, k=k)
        effective = geo.compute_roi_nodes_norm(w, h, k=k, shop_expanded=shop_expanded)
        corners = geo.board_corners(w, h, shop_expanded=shop_expanded)
        hand = [geo.bench_slot_rect(i, w, h, shop_expanded=shop_expanded, k=k) for i in range(10)]
        if not shop_expanded:
            # 收起态只预览。真实整备区与展开态的 y 位置不同。
            x, y = hand[0].x, hand[0].y
            effective["hand_area"] = PixelRect(x, y, hand[-1].x + hand[-1].w - x, hand[0].h).to_norm_rect(w, h)
        guides = {
            "board": BoardSampling.cells(BoardSampling.matrix(corners, w, h)),
            "hand": [r.to_roi() for r in hand],
            "equip": [geo.equip_slot_rect(i, w, h, shop_expanded=shop_expanded).to_roi() for i in range(5)],
        }
        classic = self._classic_regions(geo, w, h, k, bool(detected))
        # Resetting a child keeps the draft viewport. Resetting the viewport
        # itself returns to the requested aspect preset.
        geo.set_roi_config({**cfg, "rois": {}})
        if img is not None:
            geo.update_viewport_from_image(img, k=k)
        defaults = geo.compute_roi_nodes_norm(w, h, k=k, shop_expanded=shop_expanded)
        geo.set_roi_config({"aspect_mode": cfg["aspect_mode"]})
        defaults["viewport"] = geo.compute_roi_nodes_norm(w, h, k=k, shop_expanded=shop_expanded)["viewport"]
        return {
            "ok": True, "config": config, "guides": guides,
            "frame": {"width": w, "height": h, "has_screenshot": img is not None,
                      "id": token, "auto_viewport": auto},
            "defaults": defaults, "effective": effective, "classic": classic,
            "aspect_presets": list(ASPECT_PRESETS), "nodes": list(ROI_NODE_DEFS),
        }

    @staticmethod
    def _classic_regions(geo, w, h, k, detected):
        from . import classic_shop

        _, vy, vw, vh = geo.resolve_viewport(w, h)
        scale = geo.base_scale(vw, vh) * k / 0.9
        controls = geo.roi_right_controls(w, h, k)
        cards = []
        for slot in range(6):
            rect = geo.shop_card_rect(slot, w, h, k, theme="terminal")
            cards.append({
                "slot": slot,
                "card": rect.to_roi(),
                "price": classic_shop.price_rect(rect, vy + vh, scale).to_roi(),
                "name": classic_shop.name_rect(rect).to_roi(),
                "confirm": classic_shop.confirm_rect(rect).to_roi(),
            })
        return {
            "detected": detected, "scale": k, "cards": cards,
            "refresh_cost": classic_shop.refresh_cost_rect(controls).to_roi(),
            "remaining_deploy": classic_shop.deploy_count_rect(controls).to_roi(),
        }
