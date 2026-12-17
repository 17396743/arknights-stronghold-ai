"""The learned purchase head may only compare the current discard with a legal purchase."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from env import StrongholdRLEnv, UnitInst, ShopCard, ACT_REFRESH, ACT_END_TURTLE, ACT_END_BALANCED, ACT_UPGRADE, get_equipment_price
from item_policy import opportunity
from recruitment import TARGET_ITEMS
from facing_rollout import SETTINGS


@pytest.fixture()
def scene():
    e=StrongholdRLEnv(**SETTINGS)
    e.reset(seed=5)
    e._apply_opening_strategy(e.strategy_candidates[0])
    e.board=[UnitInst(e.allowed_ops_by_tier[2][0])]
    e.bench=[]
    e.money=8
    e.level=5
    e.frozen=False
    e.shop=[ShopCard(i,"operator","",1,99,bought=True) for i in range(6)]
    return e

def put(e,name):
    q=e.catalog.equipments[name]
    e.shop[5]=ShopCard(5,"equipment",name,q.tier,get_equipment_price(q),eq_spec=q)

@pytest.mark.parametrize("name",sorted(TARGET_ITEMS))
def test_available_but_not_forced(scene,name):
    e=scene
    put(e,name)
    mask=e.action_mask()
    rng=e.rng.getstate()
    assert not mask[ACT_END_TURTLE] and opportunity(e,ACT_END_TURTLE,mask) is None
    for a in (ACT_REFRESH,ACT_END_BALANCED):
        slot,ev=opportunity(e,a,mask)
        assert slot==5 and not e.shop[slot].bought
        assert set(ev)=={"item","rnd","level","money","price","count","action"}
        assert ev["item"]==name and ev["price"]==e.shop[5].price and ev["action"]==a
    assert opportunity(e,5,mask) is None
    assert opportunity(e,ACT_UPGRADE,mask) is None
    assert not opportunity(e,ACT_REFRESH,mask,units=[])
    for idx in (ACT_REFRESH,5):
        m=mask.copy()
        m[idx]=False
        assert opportunity(e,ACT_REFRESH,m) is None
    assert e.rng.getstate()==rng
    e.frozen=True
    assert opportunity(e,ACT_REFRESH,mask) is None
    e.frozen=False
    e.money=0
    assert opportunity(e,ACT_REFRESH,mask) is None
    e.money=8
    e.shop[5].bought=True
    assert opportunity(e,ACT_REFRESH,mask) is None

@pytest.mark.parametrize("name",["卫戍推荐信","紧急调度券","信标","投机骰子","人事部文档"])
def test_reject_similar_features(scene,name):
    put(scene,name)
    assert opportunity(scene,ACT_REFRESH,scene.action_mask()) is None
