"""在真实的本地 HTTP 服务和离屏 Qt 视图检查技能标签。"""


def test_gesture_labels_search_and_detail(live_server, qt_browser):
    ui = qt_browser
    assert ui.open(live_server["base_url"] + "/")
    ui.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    ui.eval_js("resetCoopFallbacks()")
    assert ui.eval_js("allStrategies.filter(x => !x.coop_only).length") == 60
    for tag, n in (("点击", 12), ("滑动", 18), ("被动", 29), ("随机指令", 1)):
        assert ui.eval_js(f"allStrategies.filter(x => !x.coop_only && x.gesture === '{tag}').length") == n
    for sid, tag, hint, description in (
        ("band_yan", "点击", "点一下", "每回合限2次"),
        ("band_equipment", "点击", "点一下", "被动效果"),
        ("band_gain", "滑动", "我方干员", "获得时"),
        ("band_transfer", "滑动", "商店干员", "调度中心"),
        ("band_pudd", "滑动", "商店装备", "装备时销毁"),
        ("band_dance", "滑动", "通行地块", "恐惧"),
        ("band_treasure", "滑动", "可通行的空地", "模拟宝藏"),
        ("band_bonus", "被动", "被动", "被动效果"),
        ("band_random", "随机指令", "随机指令", "替换当前指令"),
    ):
        assert ui.set_value("#selStrategy", sid)
        assert tag in ui.eval_js("byId('selStrategy').selectedOptions[0].textContent")
        assert ui.eval_js("!byId('strategySkillInfo').hidden")
        assert ui.eval_js("byId('strategySkillBadge').textContent") == tag
        assert hint in ui.eval_js("byId('strategySkillTag').textContent")
        assert description in ui.eval_js("byId('strategySkillDescription').textContent")
    assert ui.set_value("#selStrategy", "")
    assert ui.eval_js("byId('strategySkillInfo').hidden")
    assert ui.eval_js("byId('chkAutoCommanderSkill').parentNode.textContent.includes('点击和滑动')")
    for query, count in (("滑动", 18), ("商店装备", 1), ("杜遥夜", 1)):
        assert ui.set_value("#strategyFilter", query)
        assert ui.eval_js("byId('coopFallbackChips').childElementCount") == count
    assert not ui.console_errors
