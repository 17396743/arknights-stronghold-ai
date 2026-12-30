"""Regression checks for JayziLi/siracusa-ai's normal, told and lead roles."""
import hashlib
import json

import pytest

from agent import siracusa_placement as roles, weight_bank
from agent.model_catalog import ModelError
from agent.model_registry import SIRACUSA_V23_ID
from test_alphaark_live import demo
from test_live_guards import game


def digest(b):
    return hashlib.sha256(b).hexdigest()


@pytest.mark.parametrize("rnd,question,hidden,expected", [
    (14, False, "boss_8", "boss_1"),
    (15, False, "boss_8", "boss_8"),
    (14, True, "boss_15", "boss_15"),
    (15, False, None, None),
    (14, True, "   ", None),
])
def test_hidden_boss_is_independent_of_round14(demo, rnd, question, hidden, expected):
    owner, brain, _, state, _ = demo
    brain.variant = SIRACUSA_V23_ID
    owner.match_boss_id = "boss_1"
    owner.match_hidden_boss_id = hidden
    state.round_num, state.is_question_round = rnd, question
    result = brain.observe(owner, state, (), map_id="m10").state
    assert result["round"] == (15 if question else rnd)
    assert result.get("boss") == expected


@pytest.fixture
def model(tmp_path, monkeypatch):
    root = tmp_path / "models" / SIRACUSA_V23_ID
    folder = root / "placement"
    folder.mkdir(parents=True)
    (folder / "gen3.genrs").write_bytes(b"gen3")
    for name in ("GEN3", "LEAD", "TOLD"):
        monkeypatch.setattr(roles, name, digest(name.lower().encode()))
    return root


def test_cloud_pair_verified_before_staging(model, monkeypatch):
    calls = []
    def fetch(url, path, limit, report):
        calls.append(url)
        path.write_bytes(b"told" if len(calls) == 1 else b"wrong")
    monkeypatch.setattr(roles.catalog, "download_community", fetch)
    with pytest.raises(ModelError, match="摘要不符"):
        roles.prepare(model, [], offline=False, report=lambda _: None)
    assert calls == [roles.SOURCE + "/told1.genrs", roles.SOURCE + "/lead2.pt"]
    assert [p.name for p in (model / "placement").iterdir()] == ["gen3.genrs"]


def test_offline_and_cached_reinstall(model, tmp_path, monkeypatch):
    monkeypatch.setattr(roles.catalog, "download_community", lambda *_: pytest.fail("network"))
    log = []
    assert not roles.prepare(model, [], offline=True, report=log.append)
    assert "gen3" in log[0]
    (tmp_path / "told1.genrs").write_bytes(b"told")
    with pytest.raises(ModelError, match="缺少"):
        roles.prepare(model, [tmp_path], offline=True, report=log.append)
    objects = tmp_path / "objects"
    objects.mkdir()
    (objects / roles.LEAD).write_bytes(b"lead")
    assert roles.prepare(model, [tmp_path], offline=True, report=log.append, objects=objects)
    for name in ("told", "lead"):
        filename = name + ("1" if name == "told" else "2") + ".genrs"
        assert (model / "placement" / filename).read_text() == name


def test_untrusted_checkpoint_is_not_interpreted():
    with pytest.raises(ModelError, match="来源校验失败"):
        roles.export_lead(b"untrusted", b"not a valid GenRS bundle")


def test_explicit_custom_placement_remains_in_force(model, tmp_path):
    primary = "placement/gen3.genrs"
    files = {primary: "stub", **roles.LEADERS}
    for n in roles.LEADERS:
        (model / n).write_bytes(b"leader")
    (model / "manifest.json").write_text(json.dumps({"sha256": files}))
    custom = tmp_path / "custom.genrs"
    custom.write_bytes(b"user")
    with weight_bank.mount(model, None, candidate=("placement", custom)) as view:
        assert (view / primary).read_bytes() == b"user"
        assert not any((view / n).exists() for n in roles.LEADERS)
    assert all((model / n).exists() for n in roles.LEADERS)


def test_reuse_siracusa_tables_requires_complete_pinned_data(tmp_path, monkeypatch):
    from agent import model_community
    from agent.model_library import ModelLibrary

    monkeypatch.delenv("STRONGHOLD_COMMUNITY_RUNNERS_DIR", raising=False)
    store = ModelLibrary(tmp_path)
    root = store.models / SIRACUSA_V23_ID
    dest = tmp_path / "stage"
    tables = {"data/gain.json": digest(b"gain"), "runner_data/diy.json": digest(b"diy")}
    monkeypatch.setattr(roles, "RULE_TABLES", tables)
    for rel in tables:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(f.stem.encode())
    reuse = model_community._reuse_siracusa_tables
    # Neither incomplete file sets nor altered inputs may be reused.
    assert not reuse(store, dest, {"data/gain.json"})
    (root / "runner_data/diy.json").write_bytes(b"bad")
    assert not reuse(store, dest, set(tables))
    assert not dest.exists()
    (root / "runner_data/diy.json").write_bytes(b"diy")
    monkeypatch.setenv("STRONGHOLD_COMMUNITY_RUNNERS_DIR", str(tmp_path))
    assert not reuse(store, dest, set(tables))
    monkeypatch.delenv("STRONGHOLD_COMMUNITY_RUNNERS_DIR")
    assert reuse(store, dest, set(tables))
    assert all(digest((dest / rel).read_bytes()) == sha for rel, sha in tables.items())
