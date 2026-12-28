"""Solo20 economy decisions with the existing roster, receipts and layout executor."""
from __future__ import annotations

import atexit
from pathlib import Path
import sys

from .alphaark_policy import AlphaArkBrain
from .alphaark_runtime import AlphaArkError, AlphaArkRuntime, runtime
from .model_router import SOLO20_MODEL_ID
from .solo20_adapter import SOLO20_SPECS, solo20_dir
from .solo20_assets import runtime_ready


class Solo20Runner(AlphaArkRuntime):
    """Use our framed child-process protocol to isolate Core's process-wide environment."""

    def __init__(self, root: Path, bond: str):
        if bond not in SOLO20_SPECS:
            raise AlphaArkError("Solo20 需要先选择已安装的主盟约")
        self.spec = SOLO20_SPECS[bond]
        super().__init__(root=root, checker=self._check_assets, expected_version={"bond": bond})
        atexit.register(self.close)

    def _check_assets(self, *, force):
        if not runtime_ready(self._root):
            raise AlphaArkError("缺少 Solo20 编码运行库，请从模型库导入 ArkHarness v0.7.0 Windows x64 便携包")
        if not (solo20_dir(self._root) / self.spec.filename).is_file():
            raise AlphaArkError(f"未安装 Solo20 {self.spec.bond_name} 权重")

    def _command(self) -> list[str]:
        return [sys.executable, "-I", "-B", "-u", str(Path(__file__).with_name("solo20_worker.py")),
                str(self._root), self.spec.bond_id]

    def request(self, op, state=None):
        if op in ("catalog", "layout"):
            return runtime.request(op, state)
        if op not in ("status", "rank", "card"):
            raise AlphaArkError(f"Solo20 不支持操作 {op}")
        return super().request(op, state)


class Solo20Brain(AlphaArkBrain):
    def __init__(self, *, root: Path, bond: str, data_dir=None):
        runner = Solo20Runner(root, bond)
        try:
            super().__init__(runner=runner, data_dir=data_dir, difficulty_mode="mode_single_20")
        except Exception:
            runner.close()
            raise
        self.variant = SOLO20_MODEL_ID
        self.spec = runner.spec
        self.set_strategy(self.spec.commanders[0])

    @property
    def active_engine_name(self):
        return f"Solo20 · {self.runner.spec.bond_name}（CPU）"

    def reset_for_new_match(self):
        super().reset_for_new_match()
        self.set_strategy(self.spec.commanders[0])

    def predict_opening_strategy(self, candidate_ids, *, preferred_ids=()):
        for sid in (*preferred_ids, *self.spec.commanders):
            if sid in self.spec.commanders and sid in candidate_ids:
                return sid, 0.0
        raise AlphaArkError(f"{self.active_engine_name} 未找到支持的指挥官，请手动复核")

    def _read_shop(self, seat, st):
        super()._read_shop(seat, st)
        # Core expects the final displayed price. The native runner normally
        # consumes a base price and applies its own discounts.
        if not seat.state["promo"]:
            for row in seat.state["shop"]:
                row["price"] = st.shop_cards[seat.slots[row["idx"]]].price

    def observe(self, owner, st, locked=(), *, map_id=None):
        seat = super().observe(owner, st, locked, map_id=map_id)
        view = self._layout_live_context
        seat.state["boss_id"] = view.get("boss_id")
        seat.state["wave_enemies"] = [row["id"] for row in view.get("wave_enemies", [])]
        return seat
