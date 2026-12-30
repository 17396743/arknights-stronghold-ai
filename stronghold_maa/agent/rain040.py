"""Pinned Rain 0.4.0 preset. The legacy Rain ID remains a valid saved selection."""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

from .model_registry import ALPHAARK_V040_ID, RAIN_ID

SHA256 = "f86e274ade3c6d9135a32d14bec43e6c56115c37785b3f4f24e5e274149f5e9d"
TOKEN = "local_" + SHA256
FOLDER = Path("weights") / "economy" / TOKEN
TITLE = "AlphaArk · 幻雨之秋 · 0.4.0 微调（hs040_r3_it3）"


def installed(app: Path) -> bool:
    # A partial installation must report an error instead of silently running HS5.
    return os.path.lexists(app / FOLDER)


def active(app: Path, key: str) -> bool:
    return key == RAIN_ID and installed(app)


@lru_cache(maxsize=4)
def _verified(app: Path, stamp: tuple) -> None:
    from .weight_bank import _local
    _local(app, ALPHAARK_V040_ID, "economy", TOKEN)


def check(app: Path) -> dict:
    from . import alphaark_v040
    versions = alphaark_v040.check(root=app / "models" / ALPHAARK_V040_ID)
    paths = (app / FOLDER / "weight.json", app / FOLDER / "data.bin")
    stamp = tuple((s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in (p.stat() for p in paths))
    _verified(app, stamp)
    return dict(versions, rain040=True, economy_sha256=SHA256)


def runtime_weights(app: Path) -> dict:
    """Keep the chosen reranker separate from the economic network it reranks."""
    from . import weight_bank as bank
    if not installed(app):
        raise FileNotFoundError("幻雨之秋 0.4.0 经济权重已移除，请重新选择模型")
    cfg = bank.requested(RAIN_ID) or {}
    economy = cfg.get("economy", bank.ORIGINAL)
    if economy in (bank.ORIGINAL, bank.V440, bank.SP3):
        economy = TOKEN
    return {"base": ALPHAARK_V040_ID, "economy": economy, "placement": cfg.get("placement", bank.DEFAULT)}
