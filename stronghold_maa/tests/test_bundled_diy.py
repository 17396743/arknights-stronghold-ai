"""A local package may describe its own shop slots without changing the shared game data."""
import json
from types import SimpleNamespace

from agent.alphaark_policy import AlphaArkBrain, BUNDLED_POLICIES


def test_local_diy_metadata_is_scoped_to_its_model(tmp_path, monkeypatch):
    known, extra = object(), object()
    catalog = SimpleNamespace(operators={"自选一": known, "其他": extra})
    overrides = {"自选一": dict(core_covenants=("炎",), additional_covenants=("协同",),
                            normal_power=24, elite_power=62),
                 "无此卡": dict(normal_power=100)}
    monkeypatch.setitem(BUNDLED_POLICIES, "test_bundle", SimpleNamespace(diy_overrides=lambda: overrides))
    record = dict(profession="warrior", subProfessionId="fighter", position="MELEE",
                  dmgType="arts", canHitFly=False, bonds=["yanShip"], rangeId="1", rangeGrid=[[0, 1]],
                  stats=dict(atk=1, maxHp=2, res=3, blockCnt=1, aspd=2, bat=3, **{"def": 4}))
    cands = [dict(name=name, forms=[dict(rec=dict(record, isGolden=g)) for g in (False, True)])
             for name in ("自选一", "无此卡")]
    table = {"tiers": {"6": {"cands": cands}, "5": {"cands": cands}}}
    (tmp_path / "diy_v3_1_1.json").write_text(json.dumps(table), encoding="utf-8")
    brain = SimpleNamespace(variant="test_bundle", _asset_root=tmp_path, env=SimpleNamespace(catalog=catalog),
                            ops=frozenset({"自选一", "其他"}))
    assert AlphaArkBrain._load_diy(brain) == ("自选一",)
    spec = brain.env.catalog.operators["自选一"]
    assert (spec.tier, spec.normal_power, spec.elite_power) == (5, 24, 62)
    assert spec.all_covenants == ("炎", "协同")
    assert not spec.n_stack_rules and not spec.e_stack_rules
    assert "无此卡" not in brain.env.catalog.operators
    assert catalog.operators == {"自选一": known, "其他": extra}
    brain.variant, brain.env.catalog = "generic", catalog
    assert AlphaArkBrain._load_diy(brain) == ()
    assert brain.env.catalog is catalog
