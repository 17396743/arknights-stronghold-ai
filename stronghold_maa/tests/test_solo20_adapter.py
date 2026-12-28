"""Phase 3C 回归测试：Solo20 七盟约权重元数据、导入校验、主动技候选扩展与推理器协议。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agent.solo20_adapter import (
    SOLO20_CORE_ORDER,
    SOLO20_SPECS,
    SOLO20_USE_CAND_TYPE,
    Solo20PolicyRuntime,
    append_active_command_candidates,
    discover_solo20_weights,
    import_solo20_onnx,
    solo20_summary,
)


def test_solo20_specs_cover_all_7_bonds():
    assert len(SOLO20_SPECS) == 7
    for bid, spec in SOLO20_SPECS.items():
        assert bid in SOLO20_CORE_ORDER
        assert spec.filename.startswith("solo20-") and spec.filename.endswith(".onnx")
        assert len(spec.commanders) >= 1
        assert set(spec.squad_picks) == {"赤刃明霄陈", "莫菲丝"}


def test_append_active_command_candidates_adds_ct12_row():
    n = 3
    inputs = {
        "ct": np.array([[0], [1], [2]], dtype=np.int64),
        "cy": np.zeros((n, 2), dtype=np.int64),
        "ca": np.zeros((n, 2), dtype=np.int64),
        "cb": np.zeros((n, 2), dtype=np.int64),
        "ci": np.zeros((n, 2), dtype=np.int64),
        "cd": np.zeros((n, 48), dtype=np.float32),
        "ptr": np.zeros((n, 1), dtype=np.int64),
    }
    inputs["cd"][0, 42] = 0.5  # funds = 10
    actions = [{"kind": "end"}, {"kind": "buy", "slot": 0}, {"kind": "sell", "uid": 7}]

    merged, out_actions = append_active_command_candidates(
        inputs, actions, band_id="band_closeout", cost=2,
    )
    assert len(out_actions) == 4
    assert out_actions[-1] == {"kind": "clickCommand", "bandId": "band_closeout", "cost": 2}
    assert int(merged["ct"][-1, 0]) == SOLO20_USE_CAND_TYPE
    assert pytest.approx(float(merged["cd"][-1, 43]), rel=1e-4) == 0.2


def test_solo20_runtime_rank_and_import_flow(tmp_path: Path, monkeypatch):
    import onnxruntime as ort

    fake_onnx = tmp_path / "source" / "solo20-siracusa.onnx"
    fake_onnx.parent.mkdir(parents=True)
    fake_onnx.write_bytes(b"FAKE-ONNX-SIRACUSA")

    class FakeSession:
        def __init__(self, path, opts=None, providers=None):
            self.path = path
            self.last_feed = None

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={"core": "siracusaShip"})

        def get_inputs(self):
            return [
                SimpleNamespace(name="ti", type="tensor(int64)", shape=["n", 17]),
                SimpleNamespace(name="tf", type="tensor(float)", shape=["n", 32]),
                SimpleNamespace(name="core", type="tensor(int64)", shape=[]),
                SimpleNamespace(name="cd", type="tensor(float)", shape=["k", 92]),
                SimpleNamespace(name="ptr", type="tensor(int64)", shape=["k", 2]),
                *(SimpleNamespace(name=k, type="tensor(int64)", shape=["k"]) for k in ("ct","cy","ca","cb","ci")),
            ]

        def get_outputs(self):
            return [
                SimpleNamespace(name="logits", type="tensor(float)", shape=["k"]),
                SimpleNamespace(name="value", type="tensor(float)", shape=[]),
            ]

        def run(self, _outs, feed):
            self.last_feed = feed
            return np.array([0.2, 2.5, -0.4], dtype=np.float32), np.array([0.73], dtype=np.float32)

    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    info = import_solo20_onnx(fake_onnx, tmp_path)
    assert info["bond_id"] == "siracusaShip"
    assert Path(info["path"]).is_file()

    found = discover_solo20_weights(tmp_path)
    assert "siracusaShip" in found
    summ = solo20_summary(tmp_path)
    assert summ["available"] is True and summ["installed_count"] == 1

    rt = Solo20PolicyRuntime(Path(info["path"]))
    res = rt.rank_inputs(
        {
            "ti": np.zeros((4, 20), dtype=np.int64),
            "tf": np.zeros((4, 32), dtype=np.float32),
            "ptr": np.zeros((3, 2), dtype=np.int64),
            "cd": np.zeros((3, 92), dtype=np.float32),
            **{k: np.zeros(3, dtype=np.int64) for k in ("ct", "cy", "ca", "cb", "ci")},
        },
        doll_income=3,
        doll_due=5,
    )
    assert res["best_index"] == 1
    assert res["order"][0] == 1
    assert 0.8 < res["best_prob"] < 1.0
    assert pytest.approx(res["value"], rel=1e-4) == 0.73
    assert int(rt.session.last_feed["core"]) == SOLO20_CORE_ORDER.index("siracusaShip") + 1
    assert rt.session.last_feed["ti"].shape == (4, 17)
    assert pytest.approx(float(rt.session.last_feed["tf"][0, 30]), rel=1e-5) == 1.0
    assert pytest.approx(float(rt.session.last_feed["tf"][0, 31]), rel=1e-5) == 1.0
