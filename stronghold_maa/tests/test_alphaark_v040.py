"""Offline checks for the shared 0.4.0 model and two-step live swaps."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from agent import alphaark_v040 as v
from agent.alphaark_runtime import AlphaArkError
from test_alphaark_ready import case


def _setup():
    b, seat, st, rows = case()
    b.variant = v.ID
    b.env = NS()
    q = seat.state
    q.update(round=12, tiles=[[1, 0, False], [2, 0, False], [3, 0, False]], cap=2)
    st.remaining_deploy = 0
    rows[:] = [dict(kind="end", logit=7.)]
    responses = dict(rank=b.runner.request.return_value, swaps={"swaps": [[109, 201]]})
    b.runner.request.side_effect = lambda op, state: responses[op]
    b.layout = Mock(return_value={"plan": [dict(uid=109, cell=[3, 0], dir="right")]})
    return b, seat, st, responses


def _withdraw(b, seat, st):
    choice = b.decide(seat, st)
    assert choice.kind == "bench" and choice.raw["uid"] == 201
    assert b.last_decision["phase"] == "swaps"
    b.record("bench", uid=201, dest=106)
    row = seat.state["board"].pop(0)
    del seat.pieces[201], row["cell"]
    seat.add("bench", dict(row, uid=106, slot=6))
    st.remaining_deploy = 1


def test_each_swap_requires_two_receipts_and_never_uses_a_sale():
    b, seat, st, _ = _setup()
    _withdraw(b, seat, st)
    choice = b.decide(seat, st)
    assert choice.kind == "field" and choice.raw["uid"] == 109
    with pytest.raises(AlphaArkError, match="回执"):
        b.decide(seat, st)
    b.record("field", uid=109, dest=203)
    row = seat.state["bench"].pop(0)
    del seat.pieces[109], row["slot"]
    seat.add("board", dict(row, uid=203, cell=[3, 0]))
    st.remaining_deploy = 0
    assert b.decide(seat, st).kind == "end"
    assert b.counts["steps"] == 2 and not b.counts["sells"] and b._swap_plan is None
    assert [call.args[0] for call in b.runner.request.call_args_list] == ["rank", "swaps"]


@pytest.mark.parametrize("case", ["preview", "locked", "blocked", "boss", "partial", "bench", "full", "invalid",
                                  "no_landing", "double", "other", "spectator", "promo_pending", "end_review"])
def test_no_unconfirmed_swaps(case):
    from agent.onnx_brain import ACT_REFRESH
    b, seat, st, responses = _setup()
    kw = {}
    if case == "preview":
        kw.update(preview=True)
    if case == "locked":
        kw.update(locked={"board"})
    if case == "blocked":
        kw.update(blocked={ACT_REFRESH})
    if case == "boss":
        seat.state["round"] = 14
    if case == "partial":
        seat.unknown_board.add((0, 0))
    if case == "bench":
        seat.state["unknown_bench"] = [4]
    if case == "full":
        st.hand_full = True
    if case == "invalid":
        responses["swaps"]["swaps"] = [[201, 109]]
    if case == "no_landing":
        b.layout.side_effect = AlphaArkError("无可用空格")
    if case == "double":
        responses["swaps"]["swaps"] *= 2
    if case == "other":
        b.variant = "alphaark_carry_v23"
    if case == "spectator":
        st.is_spectating = True
    if case == "promo_pending":
        st.in_promo_pick = True
    if case == "end_review":
        responses["rank"]["ranked"].append(dict(kind="refresh", logit=6.99))
        kw.update(ready_review_pct=90, ready_review_actions=["refresh"])
    assert b.decide(seat, st, **kw).kind == ("refresh" if case == "end_review" else "end")
    assert b._swap_plan is None and not b.counts["sells"]


@pytest.mark.parametrize("case", ["money", "round", "slot", "name", "spent", "lock", "equipment", "blocked", "full"])
def test_recheck_same_operator_after_withdraw(case):
    b, seat, st, _ = _setup()
    _withdraw(b, seat, st)
    kw = {}
    if case == "money":
        seat.state["money"] -= 1
    if case == "round":
        seat.state["round"] += 1
    if case == "slot":
        seat.pieces[109]["slot"] = 3
    if case == "name":
        seat.pieces[109]["name"] = "伊桑"
    if case == "spent":
        b.record("buy")
    if case == "lock":
        kw.update(locked={"bench"})
    if case == "equipment":
        seat.pieces[106]["items"] = [dict(name="测试")]
    if case == "blocked":
        kw.update(blocked={("unverified", 109)})
    if case == "full":
        st.remaining_deploy = 0
    with pytest.raises(AlphaArkError):
        b.decide(seat, st, **kw)
    assert not b.counts["sells"]
    b._new_round(13)
    assert b._swap_plan is None


def test_shared_worker_restarts_on_rain_and_table_changes(monkeypatch):
    runner = v._SharedRuntime()
    monkeypatch.setattr(v, "_worker", runner)
    monkeypatch.setattr(runner, "close", Mock())
    calls = []
    monkeypatch.setattr(v.AlphaArkRuntime, "request", lambda self, op, st: calls.append((self.coop, self.rain)))
    modes = [(False, False), (False, True), (False, True), (True, True), (True, False)]
    for coop, rain in modes:
        v.Runner(coop, rain=rain).request("status")
    assert calls == modes
    assert runner.close.call_count == 3


def test_rain_economy_is_scoped_to_preset(tmp_path, monkeypatch):
    import json
    from agent import rain040, weight_bank as bank
    from agent.model_registry import RAIN_ID

    monkeypatch.delenv(bank.ENV, raising=False)
    assert not rain040.active(tmp_path, RAIN_ID)
    with pytest.raises(FileNotFoundError):
        rain040.runtime_weights(tmp_path)
    (tmp_path / rain040.FOLDER).mkdir(parents=True)
    assert rain040.active(tmp_path, RAIN_ID)
    assert not rain040.active(tmp_path, v.ID)
    monkeypatch.setattr(rain040, "check", lambda app: {})
    spec = bank.selection(tmp_path, RAIN_ID, placement=RAIN_ID)
    assert spec == dict(base=RAIN_ID, economy=bank.ORIGINAL, placement=bank.ORIGINAL)
    for choice in (bank.ORIGINAL, bank.V440, bank.SP3):
        monkeypatch.setenv(bank.ENV, json.dumps(dict(spec, economy=choice)))
        assert bank.requested(v.ID) is None
        assert rain040.runtime_weights(tmp_path) == dict(
            base=v.ID, economy=rain040.TOKEN, placement=bank.ORIGINAL)
    custom = "local_" + "1" * 64
    monkeypatch.setenv(bank.ENV, json.dumps(dict(spec, economy=custom)))
    assert rain040.runtime_weights(tmp_path)["economy"] == custom
    monkeypatch.setenv(bank.ENV, json.dumps(dict(spec, base=v.ID, economy=custom)))
    assert rain040.runtime_weights(tmp_path)["economy"] == rain040.TOKEN


def test_incomplete_rain_does_not_fall_back_silently(tmp_path, monkeypatch):
    from agent import alphaark_rain as legacy, rain040
    monkeypatch.setattr(legacy, "RAIN_ROOT", tmp_path / "models" / legacy.RAIN_ID)
    old = Mock(return_value={"econ": "hs5"})
    monkeypatch.setattr(legacy, "check_rain", old)
    monkeypatch.setattr(v, "check", lambda **kw: dict(v.VERSION))
    assert legacy.rain_status()["econ"] == "hs5"
    folder = tmp_path / rain040.FOLDER
    folder.mkdir(parents=True)
    assert not legacy.rain_status()["available"]
    old.assert_called_once()
    folder.rename(tmp_path / "backup")
    assert legacy.rain_status()["econ"] == "hs5"


def test_one_serial_runtime_switches_tables(monkeypatch):
    runner = v._SharedRuntime()
    monkeypatch.setattr(v, "_worker", runner)
    monkeypatch.setattr(runner, "close", Mock())
    calls = []
    monkeypatch.setattr(v.AlphaArkRuntime, "request", lambda self, op, st: calls.append(self.coop))
    single, coop = v.Runner(False), v.Runner(True)
    for model in (single, coop, coop, single):
        model.request("status")
    assert calls == [False, True, True, False]
    assert runner.close.call_count == 2


@pytest.mark.skipif(not (v.ROOT / "manifest.json").is_file(), reason="optional official 0.4.0 data pack")
def test_installed_mode_switch_swaps_and_layout():
    from scripts.verify_stronghold_engine import samples

    v.check(force=True)
    q = dict(samples(v.ID, v.ROOT))["layout-full"]
    for coop in (False, True, False):
        runner = v.Runner(coop)
        assert runner.request("status")["coop"] is coop
        frame = deepcopy(q)
        pairs = runner.request("swaps", frame)["swaps"]
        assert pairs and all(i in (201, 202) and o in (101, 102) for i, o in pairs)
        plan = runner.request("layout", frame)["plan"]
        assert {p["uid"] for p in plan} == {101, 102}
        assert {p["uid"] for p in runner.request("layout", dict(q, field_uid=201))["plan"]} == {201}
    v._worker.close()


@pytest.mark.skipif(not (v.ROOT / "manifest.json").is_file(), reason="optional official 0.4.0 data pack")
def test_v040_compact_install_and_hydration(tmp_path):
    import shutil
    from agent.model_library import ModelLibrary
    from agent.portable_assets import package_files
    from scripts.build_full_portable import stage_v040
    from scripts.release_check import verify_engine_assets

    src = tmp_path / "src"
    lib = ModelLibrary(src)
    with lib.connect():
        pass
    stage_v040(lib, v.ROOT)
    with lib.connect() as db:
        active = lib.active(db)
        assert active[v.ID]["version"] == "0.4.0"
        packed = package_files(src, active)
    dst = tmp_path / "pack" / "stronghold_maa"
    files = {name.removeprefix("stronghold_maa/"): path for name, path in packed.items()}
    files["model_library/models.sqlite3"] = lib.db
    files["bin/stronghold_engine_cpu.exe"] = v.profiles.ENGINE
    files["alphaark/engine_profiles.json"] = v.profiles.REGISTRY
    assert f"weights/placement/{v.ID}/placement-v0.3.0.genrs" in files
    assert f"models/{v.ID}/placement-v0.3.0.genrs" not in files
    verify_engine_assets(set(files), lambda name: files[name].read_bytes())
    with pytest.raises(ValueError):
        verify_engine_assets(set(files) - {f"weights/economy/{v.ID}/econ-v0.4.0"},
                             lambda name: files[name].read_bytes())
    for name, p in files.items():
        target = dst / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(p, target)
    restored = ModelLibrary(dst)
    assert restored.list()["models"][0]["installed"] == "0.4.0"
    restored.verify(v.ID)
    assert (dst / "models" / v.ID / "econ-v0.4.0").is_file()
    assert not (dst / "model_library" / "packed-v1").exists()
    assert not list((dst / "models").rglob("*.exe"))
    assert not list(v.ROOT.rglob("*.exe"))
