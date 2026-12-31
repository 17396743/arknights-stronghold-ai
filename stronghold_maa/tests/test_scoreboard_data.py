"""Validate the embedded, public scoreboard without network or private inputs."""
import json
import hashlib
import re
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import pytest


def test_embedded_scoreboard_coverage_and_pairing():
    src = (Path(__file__).resolve().parents[1] / "ui/leaderboard.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="raw" type="application/json">(.*?)</script>', src, re.S)[1])
    first, control = data["blocks"]
    assert (first["pre"], control["pre"]) == ("", "ctrl")
    assert first["runs"].keys() == control["runs"].keys()
    for b, other in ((first, control), (control, first)):
        runs, tables = b["runs"], b["rows"]
        assert b["n"] == 8 * len(runs)
        assert b["common"] == 8 * len({x["key"] for cat in "MPE" for x in tables[cat]})
        seen = set()
        for cat, rows in tables.items():
            opposite = {r["id"]: r for r in other["rows"][cat]}
            assert len({r["key"] for r in rows}) == len(rows)
            assert {r["id"] for r in rows} == opposite.keys()
            if cat in "MPE":
                assert rows == sorted(rows, key=lambda r: (-r["score"], -r["hc"], -r["fa"], r["name"]))
            for row in rows:
                for k in ("key", "rkey", "main", "ref"):
                    if row.get(k):
                        seen.add(row[k].removeprefix("ctrl"))
                run = runs[row["key"].removeprefix("ctrl")]
                assert run["key"] == row["key"]
                assert run["he"] == row["he"] and run["hp"] == row["hp"]
                g = run["g"]
                assert len(g) == row["n"] == 8
                assert len({m[0] for m in g}) == 8
                assert row["score"] == pytest.approx(mean(m[2] for m in g), abs=5.1e-6)
                assert row["fa"] == sum(m[3] for m in g) and row["hc"] == sum(m[5] for m in g)
                if cat in "MPE":
                    assert opposite[row["id"]]["rank"] == row["other"]
                if row.get("added"):
                    peer = opposite[row["id"]]
                    assert peer.get("added") and (row["he"], row["hp"]) == (peer["he"], peer["hp"])
                    baseline = runs[("xcheck" if cat == "T" else "solo") + "_a32_a32"]
                    assert [(m[0], m[1], m[7], m[8]) for m in g] == [
                        (m[0], m[1], m[7], m[8]) for m in baseline["g"]
                    ]
                    if cat != "T":
                        assert row["rkey"] and row["ref"] == baseline["key"]
                        assert row["delta"] == pytest.approx(
                            mean(m[2] - base[2] for m, base in zip(g, baseline["g"])), abs=1.01e-5
                        )
                if row.get("rkey"):
                    check = runs[row["rkey"].removeprefix("ctrl")]
                    assert (run["he"], run["hp"]) == (check["he"], check["hp"])
                    assert {m[0] for m in g}.isdisjoint(m[0] for m in check["g"])
                    assert row["combined"] == pytest.approx((row["score"] + row["recheck"]) / 2)
        assert seen == runs.keys()
        additions = [r for cat in "MPEX" for r in tables[cat] if r.get("added")]
        assert {r["rkey"]: r["key"] for r in additions} == {
            r["key"]: r["main"] for r in tables["T"] if r.get("added")
        }
        assert len(additions) == len({(r["he"], r["hp"]) for r in additions})
        for key in ("solo_rain403_a40", "solo_rain403_a32", "solo_gf07s7_v8deid", "solo_a32_told1", "solo_a32_lead2"):
            new = runs[key]
            assert all(re.fullmatch("[0-9a-f]{64}", new[k]) for k in ("he", "hp", "bin"))
            assert new["key"] == b["pre"] + key


def test_offline_roster_uses_real_pairs_and_fixed_openings():
    from agent import leaderboard, model_registry
    source = (Path(__file__).resolve().parents[1] / "ui/leaderboard.html").read_bytes()
    assert leaderboard._read_script(source, "installed") is None
    roster = leaderboard._read_script(source, "roster")
    stock = [item for item in roster if not item.get("optional")]
    assert len(stock) == 6
    assert {c["id"] for c in stock} == {*model_registry.UNIVERSAL_ALPHAARK_IDS, "uabq_gf_split"}
    assert {c["id"] for c in stock if c.get("fixed")} == model_registry.FIXED_OPENINGS.keys()
    for b in leaderboard._read_script(source, "raw")["blocks"]:
        for item in roster:
            row, = [r for r in b["rows"]["X" if item.get("fixed") else "M"]
                    if r["key"] == b["pre"] + item["key"]]
            record = b["runs"][item["key"]]
            if item.get("fixed"):
                assert {m[1] for m in record["g"]} == {item["fixed"]}
            for table, col in (("P", "hp"), ("E", "he")):
                assert sum(other[col] == row[col] for other in b["rows"][table]) == 1
        rain, = [c for c in stock if c["id"] == "alphaark_rain_hs5"]
        assert b["runs"][rain["key"]]["he"] == leaderboard.rain040.SHA256
        assert b["runs"][rain["key"]]["hp"] == b["runs"]["solo_a40_a40"]["hp"]


def test_runtime_rain_selection_rechecks_actual_weights(tmp_path):
    from agent import leaderboard, rain040, weight_bank
    raw = (Path(__file__).resolve().parents[1] / "ui/leaderboard.html").read_bytes()
    runs = leaderboard._read_script(raw, "raw")["blocks"][0]["runs"]
    key, alt = "alphaark_rain_hs5", "alphaark_v040"
    names = [tmp_path / "models" / key / f for f in weight_bank.paths(key)]
    names.extend([tmp_path / rain040.FOLDER / "data.bin",
                  tmp_path / "models" / alt / weight_bank.paths(alt)[1]])
    for i, path in enumerate(names):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes([i]))
        row = runs["solo_rain_a32" if i < 2 else "solo_rain403_a40"]
        raw = raw.replace(row[("he", "hp")[i % 2]].encode(), hashlib.sha256(bytes([i])).hexdigest().encode())
    ctrl = SimpleNamespace(root_dir=tmp_path, list_available_models=lambda: [dict(id=key)])

    def active():
        return leaderboard._read_script(leaderboard.workbench_page(raw, ctrl), "installed")

    assert active()["keys"] == ["solo_rain403_a40"]
    names[3].write_bytes(b"changed")
    assert active() == {"keys": [], "count": 1, "missing": 1}
    names[2].unlink()
    assert not active()["keys"]  # Partial installation must not fall back to HS5.
    names[2].parent.rmdir()
    assert active()["keys"] == ["solo_rain_a32"]
    names[0].write_bytes(b"changed")
    assert not active()["keys"]


def test_snapshot_failure_or_unknown_entry_never_invents_installed_models(tmp_path):
    from agent import leaderboard
    source = (Path(__file__).resolve().parents[1] / "ui/leaderboard.html").read_bytes()
    def failed():
        raise OSError("private error")

    ctrl = SimpleNamespace(root_dir=tmp_path, list_available_models=failed)
    page = leaderboard.workbench_page(source, ctrl)
    assert b"private error" not in page
    snap = leaderboard._read_script(page, "installed")
    assert not snap["keys"] and snap["unavailable"]
    ctrl.list_available_models = lambda: [{"id": "retired"}, {"id": "models/../private.onnx"},
                                          {"id": "not_solo", "supports_solo": False}]
    snap = leaderboard._read_script(leaderboard.workbench_page(source, ctrl), "installed")
    assert snap == {"keys": [], "count": 2, "missing": 2}
    assert leaderboard.workbench_page(b"<h1>test</h1>", ctrl) == b"<h1>test</h1>"
