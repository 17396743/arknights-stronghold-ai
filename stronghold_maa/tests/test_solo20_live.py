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


def test_no_commander_or_auto_route_substitution(tmp_path, monkeypatch):
    ctrl = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    ctrl.configure_model_router(configured_model="solo20", target_bond="sargonShip")
    assert ctrl._opening_strategy({"model_path": "solo20"}) == "band_sargon"
    with pytest.raises(ValueError, match="不支持"):
        ctrl._opening_strategy(dict(model_path="solo20", strategy_id="band_gain"))
    from unittest.mock import MagicMock

    make_brain = MagicMock(side_effect=lambda **kw: MagicMock(**kw))
    monkeypatch.setattr("agent.solo20_live.Solo20Brain", make_brain)
    solo = ctrl._get_brain("onnx", "solo20")
    ctrl.set_play_mode("coop")
    coop = ctrl._get_brain("onnx", "solo20")
    assert solo is not coop and solo.bond == coop.bond == "sargonShip"
    assert solo.difficulty_mode == "mode_single_20" and coop.difficulty_mode == "mode_multi_abyss"
    assert ctrl._get_brain("onnx", "solo20", difficulty_mode="mode_multi_abyss") is coop
    with pytest.raises(ValueError, match="难度模式"):
        Solo20Runner(tmp_path, "sargonShip", "unknown")
    with pytest.raises(ValueError, match="阵营脚本"):
        ctrl._get_brain("onnx", "solo20", focus_faction="炎")


@pytest.mark.parametrize("bond", SOLO20_SPECS)
@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_installed_policy_decides_on_real_core_without_any_input(bond, tmp_path, mode):
    # A Windows Core bundle and the original layout runner are optional user assets.
    spec = SOLO20_SPECS[bond]
    if (not assets.runtime_ready(ROOT) or not (solo20_dir(ROOT) / spec.filename).is_file()
            or not alphaark_status().get("available")):
        pytest.skip("Optional Solo20 and original layout packages required")
    from test_alphaark_live import scene

    ctrl = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    ctrl.set_play_mode(mode)
    ctrl.configure_model_router(configured_model="solo20", target_bond=bond)
    brain = ctrl._get_brain("onnx", "solo20")
    try:
        status = brain.runner.request("status")
        assert status["bond"] == bond
        expected = "mode_multi_abyss" if mode == "coop" else "mode_single_20"
        assert status["mode"] == expected == brain.env.difficulty_mode
        assert brain.env.strategy_id == spec.commanders[0]
        st = scene(ctrl, brain)
        for card in st.shop_cards.values():
            card.price = 1
        seat = brain.observe(ctrl, st)
        if mode == "coop" and bond == "siracusaShip":
            from types import SimpleNamespace
            for difficulty in ("mode_multi_hard", "mode_multi_normal", "mode_multi_funny"):
                ctrl._packet_bridge = SimpleNamespace(pf=SimpleNamespace(state=SimpleNamespace(mode_id=difficulty)))
                observed = brain.observe(ctrl, st)
                assert brain.runner.request("rank", observed.state)["mode"] == difficulty
            ctrl._packet_bridge = None
            with pytest.raises(AlphaArkError, match="模式与启动配置"):
                brain.runner.request("rank", dict(seat.state, difficulty_mode="mode_single_20"))
        choice = brain.decide(seat, st, preview=True)
        assert choice.kind and choice.label
        if choice.kind == "buy":
            assert choice.slot == seat.slots[choice.raw["idx"]]
            assert st.shop_cards[choice.slot].price == choice.raw["price"]
        if bond == "siracusaShip":
            # The original rules accept both forms of 角峰. 折桠 has no SERVER_GAIN event.
            hand = [dict(name=name, elite=elite, uid=9900 + i, slot=i) for i, (name, elite) in
                    enumerate([("角峰", True), ("折桠", False), ("角峰", False)])]
            ready = dict(seat.state, bench=hand, board=[], band="band_gain", strategy_skill_ready=True)
            skills = [a for a in brain.runner.request("rank", ready)["ranked"] if a["kind"] == "strategy_skill"]
            assert {s["target_uid"] for s in skills} == {9900, 9902}
            assert all(s["effectId"] == "aceffect_band_97" for s in skills)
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


def test_controller_launches_only_valid_routes(tmp_path, monkeypatch):
    from test_alphaark_web import _DummyProc, _prepare_temp_root
    from web_ui import StrongholdWebController

    web = StrongholdWebController(root_dir=_prepare_temp_root(str(tmp_path), with_onnx=False))
    starts = []

    def popen(cmd, **kwargs):
        starts.append((cmd, kwargs["env"]))
        return _DummyProc()

    monkeypatch.setattr("web_ui.subprocess.Popen", popen)
    monkeypatch.setattr(web, "_community_native_status", lambda key: {"available": key == "siracusa_v23"})
    monkeypatch.setattr(web, "_native_status", lambda key: {"available": key in ("alphaark", "metav3_split_d2")})
    monkeypatch.setattr("web_ui.solo20_summary", lambda _: {
        "available": True, "installed_bonds": ["sargonShip"], "runtime_ready": True,
    })
    cfg = dict(brain="onnx", model_path="auto_route", mode="dry", device="win32",
               play_mode="solo", win32_input="window_pos", auto_next=False)
    for change in ({"route_fallback_model": "models/local.onnx"}, {"route_fallback_model": "siracusa_v23"},
                   {"model_path": "solo20"}, {"model_path": "solo20", "target_bond": "yanShip"},
                   {"model_path": "solo20", "target_bond": "sargonShip", "strategy_id": "band_bonus"}):
        assert not web.start_task(dict(cfg, **change))[0]
        assert not starts
    for model, additional in (("auto_route", {"target_bond": "sargonShip"}), ("solo20", {"target_bond": "sargonShip"}),
                              ("auto_route", {"play_mode": "coop"}),
                              ("solo20", {"target_bond": "sargonShip", "play_mode": "coop"}),
                              ("mcp:agent", {"brain": "mcp"})):
        ok, reason = web.start_task(dict(cfg, **additional, model_path=model))
        assert ok, reason
        cmd, env = starts[-1]
        if additional.get("play_mode") == "coop":
            assert cmd[cmd.index("--play-mode") + 1] == "coop"
        assert cmd[cmd.index("--model") + 1] == model
        assert cmd[cmd.index("--win32-input") + 1] == "window_pos"
        if model == "auto_route":
            assert "--target-bond" not in cmd
            assert cmd[cmd.index("--route-fallback-model") + 1] == "metav3_split_d2"
        elif model == "solo20":
            assert cmd[cmd.index("--target-bond") + 1] == "sargonShip"
            assert "band_sargon" in cmd and "--lock-strategy" in cmd
        else:
            assert cmd[cmd.index("--brain") + 1] == "mcp" and env["STRONGHOLD_MCP_SESSION"]
            web._mcp_bridge.close()
    assert len(starts) == 5


def test_runtime_check_rejects_extra_importable_files(tmp_path, monkeypatch):
    base = solo20_dir(tmp_path) / assets.RUNTIME_DIR
    package = base / assets.CORE_PACKAGES / "arkguardrl_core"
    package.mkdir(parents=True)
    file = package / "live.py"
    file.write_bytes(b"version=1")
    monkeypatch.setattr(assets, "FILES", {file.relative_to(base).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()})
    assert assets.runtime_ready(tmp_path, verify=True)
    (package / "extra.py").write_bytes(b"extra")
    assert not assets.runtime_ready(tmp_path, verify=True)


def test_import_reserves_library_and_releases_preview_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from web_ui import StrongholdWebController

    ctrl = StrongholdWebController(root_dir=tmp_path)
    cache = SimpleNamespace(is_alphaark=True, runner=Mock())
    ctrl._shadow_controller = SimpleNamespace(_brains={"solo20": cache}, _active_brain=cache)
    ctrl._attached_controller = object()
    path = tmp_path / "test.zip"
    with pytest.raises(ValueError, match="实机"):
        ctrl.import_solo20_files(path)
    cache.runner.close.assert_not_called()
    ctrl._attached_controller = None

    def installing(src, root):
        assert root == tmp_path and src == path
        assert not ctrl._shadow_controller._brains and ctrl._shadow_controller._active_brain is None
        cache.runner.close.assert_called_once()
        assert ctrl.model_library_state()["busy"]
        ok, message = ctrl.start_task({})
        assert not ok and "模型库" in message
        with pytest.raises(ValueError, match="等待"):
            ctrl.import_solo20_files(src)
        raise ValueError("bad package")

    monkeypatch.setattr("web_ui.import_solo20_assets", installing)
    with pytest.raises(ValueError, match="bad package"):
        ctrl.import_solo20_files(path)
    assert not ctrl._model_job["busy"] and ctrl._model_job["failed"]
    monkeypatch.setattr("web_ui.import_solo20_assets", lambda *_: [{"bond_id": "yanShip"}])
    assert ctrl.import_solo20_files(path)[0]["bond_id"] == "yanShip"
    assert not ctrl._model_job["busy"] and not ctrl._model_job["failed"]
