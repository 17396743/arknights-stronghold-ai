"""Recognize a just-retained solo result after restarting the workbench."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from .preset_store import atomic_write_json


# The return button can fade in after the result has already been recognised.
# Both bit planes are row-major, MSB first. The last 26 columns of the last
# nine rows cover the button, below the result, roster and covenant panels.
_RETURN_BUTTON = sum(((1 << 26) - 1) << (plane * 54 * 96 + row * 96)
                     for plane in range(2) for row in range(9))


def _same_report(previous: int, current: int) -> bool:
    """Compare old full-frame markers as well as reports caught mid-animation."""
    if min(previous, current) <= 0 or max(previous, current).bit_length() > 2 * 54 * 96:
        return False
    a, b = previous & ~_RETURN_BUTTON, current & ~_RETURN_BUTTON
    if min(a.bit_count(), b.bit_count()) < 140:
        return False
    return (a & b).bit_count() >= .98 * max(a.bit_count(), b.bit_count())


def _edges(image):
    """Two bit sets of strong edges. Keep neither the screenshot nor its text."""
    import cv2
    import numpy as np

    if getattr(image, "ndim", 0) != 3 or min(image.shape[:2]) < 200:
        return None
    small = cv2.resize(image, (97, 54), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)
    delta = np.diff(gray, axis=1)
    edges = np.packbits(np.stack((delta > 12, delta < -12)))
    signature = int.from_bytes(edges.tobytes(), "big")
    return signature if signature.bit_count() >= 140 else None


def repeat_report(folder: Path, image, result: str, loop_id: str, turn: int,
                  *, retain: bool, startup: bool) -> bool:
    """Ignore only a matching report left visible by another recent solo task.

    Called after the ordinary title, mode, pause and repeat checks. Does not
    select a button or change whether navigation is allowed.
    """
    if not loop_id or not result or not (retain or startup):
        return False
    path = folder / "last_solo_report.json"
    try:
        bits = _edges(image)
        if not bits:
            return False
        job = hashlib.sha256(loop_id.encode()).hexdigest()
        now = time.time()
        if startup and path.is_file() and path.stat().st_size < 4096:
            try:
                data = json.loads(path.read_bytes())
                if (data["result"] == result and isinstance(data["job"], str)
                        and len(data["job"]) == 64 and data["job"] != job
                        and type(data["turn"]) is int and data["turn"] >= 0
                        and (not turn or data["turn"] == turn) and 0 <= now - data["at"] <= 180):
                    previous = int(data["edges"], 16)
                    if _same_report(previous, bits):
                        return True
            except (ValueError, TypeError, KeyError, OSError):
                pass
        if retain:
            atomic_write_json(path, dict(job=job, result=result, turn=turn, at=now, edges=format(bits, "x")))
    except Exception:
        # Cache or image errors must not block a confirmed settlement.
        return False
    return False
