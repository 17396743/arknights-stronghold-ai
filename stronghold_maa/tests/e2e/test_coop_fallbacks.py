"""用离屏工作台验证联机备选、开局策略下拉框和启动参数一致。"""


def test_coop_disabled_strategy_stays_disabled(live_server, qt_browser):
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    qt_browser.eval_js("setBrainZone('coop', 'alphaark')")
    qt_browser.eval_js("resetCoopFallbacks()")
    assert qt_browser.eval_js("selectedBrainConfig().model_path") == "alphaark"
    assert qt_browser.set_value("#selStrategy", "band_amiya")
    assert qt_browser.eval_js("byId('selStrategy').value") == "band_amiya"
    assert qt_browser.click("#coopFallbackChips button[title^='band_amiya']")
    assert qt_browser.eval_js("byId('selStrategy').value") == ""
    assert not qt_browser.eval_js("Boolean(byId('selStrategy').querySelector('[value=band_amiya]'))")
    assert "band_amiya" not in qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")

    # 取消勾选复奏后，原版 AlphaArk 仍正常运行其余启用策略，且不强锁复奏；重新启用需点击恢复默认
    assert qt_browser.click("#coopFallbackChips button[title^='band_bonus']")
    saved = qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")
    assert saved and "band_bonus" not in saved
    assert qt_browser.eval_js("document.getElementById('chkCoopModelHandoff') === null")

    # 人工锁定策略刷：即使锁定某策略，也只将本次请求 strategy_fallbacks 锁定为 [explicit]，不篡改已保存列表
    assert qt_browser.set_value("#selStrategy", "band_damaztic")
    assert qt_browser.set_value("#chkLockStrategy", True)
    locked_cfg = qt_browser.eval_js("selectedBrainConfig()")
    assert locked_cfg["lock_strategy"] is True
    assert locked_cfg["strategy_fallbacks"] == ["band_damaztic"]
    assert qt_browser.set_value("#chkLockStrategy", False)
    assert qt_browser.set_value("#selStrategy", "")

    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    qt_browser.eval_js("""syncCoopConfigFromStatus({
        play_mode: "coop", model_path: "alphaark", strategy_fallbacks: ["band_bonus"]
    }, false)""")
    assert qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks") == saved

    qt_browser.eval_js("setBrainZone('coop', 'alphaark_bloodwolf')")
    cfg = qt_browser.eval_js("selectedBrainConfig()")
    assert cfg["model_path"] == "alphaark_bloodwolf"
    options = qt_browser.eval_js("Array.from(byId('selStrategy').options, o => o.value).filter(Boolean)")
    assert options and set(cfg["strategy_fallbacks"]) <= set(options)
    assert "band_bonus" in options
    # 停用血狼某备选后，该策略从下拉框移除且不出现在启动备选链中
    assert qt_browser.click("#coopFallbackChips button[title^='band_amiya']")
    assert not qt_browser.eval_js("Boolean(byId('selStrategy').querySelector('[value=band_amiya]'))")
    assert "band_amiya" not in qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks")


def test_onnx_explicit_strategy_does_not_reenable_disabled_fallback(live_server, qt_browser):
    url = live_server["base_url"] + "/"
    assert qt_browser.open(url)
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    qt_browser.eval_js("setBrainZone('coop', coopModels.find(m => m.id.endsWith('.onnx')).id)")
    qt_browser.eval_js("resetCoopFallbacks()")
    defaults = qt_browser.eval_js("selectedBrainConfig()")
    assert "band_kjerag2" not in defaults["strategy_fallbacks"]
    assert qt_browser.click("#coopFallbackChips button[title^='band_amiya']")
    assert qt_browser.set_value("#selStrategy", "band_kjerag2")
    cfg = qt_browser.eval_js("selectedBrainConfig()")
    assert cfg["strategy_fallbacks"][0] == "band_kjerag2"
    assert "band_amiya" not in cfg["strategy_fallbacks"]
    assert not qt_browser.eval_js("Boolean(byId('selStrategy').querySelector('[value=band_amiya]'))")

    # 重载后即使收到已经结束的旧任务状态，也不能覆盖本地取消的选项；已持久化的手动首选策略保留在首位，清空后恢复纯启用备选列表。
    assert qt_browser.open(url)
    qt_browser.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    qt_browser.eval_js("""syncCoopConfigFromStatus({
        play_mode: "coop", model_path: byId("selModel").value,
        strategy_fallbacks: defaultFallbacksForModelId(byId("selModel").value)
    }, false)""")
    reloaded = qt_browser.eval_js("selectedBrainConfig()")
    expected_without_amiya = [sid for sid in defaults["strategy_fallbacks"] if sid != "band_amiya"]
    assert reloaded["model_path"] == defaults["model_path"]
    assert qt_browser.eval_js("byId('selStrategy').value") == "band_kjerag2"
    assert "band_amiya" not in reloaded["strategy_fallbacks"]
    assert reloaded["strategy_fallbacks"] == ["band_kjerag2", *expected_without_amiya]
    assert qt_browser.set_value("#selStrategy", "")
    assert qt_browser.eval_js("selectedBrainConfig().strategy_fallbacks") == expected_without_amiya
