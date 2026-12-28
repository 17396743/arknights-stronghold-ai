"""Cross the actual controller, worker and native layout boundary on recorded-sized input."""
from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import pytest

from agent.alphaark_runtime import AlphaArkError, alphaark_status
from agent.main import StrongholdAgentController
from agent.solo20_adapter import SOLO20_SPECS, solo20_dir
from agent import solo20_assets as assets
from agent.solo20_live import Solo20Runner
from agent.solo20_worker import Solo20Engine

ROOT = Path(__file__).resolve().parents[1]


def test_runner_requires_installed_bond_and_encoder(tmp_path):
    with pytest.raises(AlphaArkError, match="主盟约"):
        Solo20Runner(tmp_path, "unlisted")
    runner = Solo20Runner(tmp_path, "yanShip")
    with pytest.raises(AlphaArkError, match="运行库"):
        runner.request("status")
    assert runner._proc is None


def test_bad_bundle_does_not_replace_or_extract_other_files(tmp_path):
    src = tmp_path / "bad.zip"
    dst = solo20_dir(tmp_path)
    dst.mkdir(parents=True)
    original = dst / SOLO20_SPECS["yanShip"].filename
    original.write_bytes(b"previous")
    with ZipFile(src, "w") as zf:
        zf.writestr("ArkHarness/NOTICE", "irrelevant")
        zf.writestr("ArkHarness/LICENSE", "altered")
        zf.writestr("ArkHarness/../outside.py", "ignored")
    with pytest.raises(ValueError, match="校验失败"):
        assets.import_solo20_assets(src, tmp_path)
    assert list(dst.iterdir()) == [original]
    assert original.read_bytes() == b"previous"
    assert not (tmp_path / "outside.py").exists()


def test_worker_checks_core_bytes_before_import(tmp_path, monkeypatch):
    base = solo20_dir(tmp_path) / assets.RUNTIME_DIR
    base.mkdir(parents=True)
    filename = "example.py"
    monkeypatch.setattr(assets, "FILES", {filename: hashlib.sha256(b"original").hexdigest()})
    (base / filename).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="校验失败"):
        Solo20Engine(tmp_path, "siracusaShip")


def test_no_commander_or_auto_route_substitution(tmp_path):
    ctrl = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    ctrl.configure_model_router(configured_model="solo20", target_bond="sargonShip")
    assert ctrl._opening_strategy({"model_path": "solo20"}) == "band_sargon"
    with pytest.raises(ValueError, match="不支持"):
        ctrl._opening_strategy(dict(model_path="solo20", strategy_id="band_gain"))
    ctrl.set_play_mode("coop")
    with pytest.raises(ValueError, match="单人"):
        ctrl._get_brain("onnx", "solo20")


@pytest.mark.parametrize("bond", SOLO20_SPECS)
def test_installed_policy_decides_on_real_core_without_any_input(bond, tmp_path):
    # A Windows Core bundle and the original layout runner are optional user assets.
    spec = SOLO20_SPECS[bond]
    if (not assets.runtime_ready(ROOT) or not (solo20_dir(ROOT) / spec.filename).is_file()
            or not alphaark_status().get("available")):
        pytest.skip("Optional Solo20 and original layout packages required")
    from test_alphaark_live import scene

    ctrl = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    ctrl.configure_model_router(configured_model="solo20", target_bond=bond)
    brain = ctrl._get_brain("onnx", "solo20")
    try:
        assert brain.runner.request("status")["bond"] == bond
        assert brain.env.strategy_id == spec.commanders[0]
        st = scene(ctrl, brain)
        for card in st.shop_cards.values():
            card.price = 1
        seat = brain.observe(ctrl, st)
        choice = brain.decide(seat, st, preview=True)
        assert choice.kind and choice.label
        if choice.kind == "buy":
            assert choice.slot == seat.slots[choice.raw["idx"]]
            assert st.shop_cards[choice.slot].price == choice.raw["price"]
        promo = brain.runner.request("rank", dict(seat.state, promo=True))
        assert promo["phase"] == "offer" and promo["bond"] == bond
        assert {row["idx"] for row in promo["ranked"]} == {row["idx"] for row in seat.state["shop"]}
        cards = [{"kind": "item", "id": "chess_item_1_01_e_a", "name": "维式重锤"},
                 {"kind": "item", "id": "chess_item_3_03_e_a", "name": "炎国短刀"}]
        reply = brain.runner.request("card", dict(seat.state, shop=[], cards=cards))
        assert reply["phase"] == "card" and reply["ranked"][0]["idx"] in (0, 1)
        for change, reason in ((dict(bans=[bond]), "已禁用"), (dict(band="unsupported"), "不支持指挥官"),
                               (dict(shop=[dict(p, price=None) for p in seat.state["shop"]]), "价格")):
            with pytest.raises(AlphaArkError, match=reason):
                brain.runner.request("rank", dict(seat.state, **change))
        brain.reset_for_new_match()
        assert brain.env.strategy_id == spec.commanders[0]
    finally:
        brain.runner.close()
