"""Start-control wiring only. No live device, downloads or game tasks."""
import shutil

import pytest

from .harness import MAA_ROOT


def test_mcp_launch_config_and_solo20_import_panel(live_server, qt_browser):
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    page.eval_js("(() => { setBrainZone('solo'); byId('selBrain').value = 'mcp'; onBrainChange(); })()")
    assert page.eval_js("selectedBrainConfig().brain") == "mcp"
    assert page.eval_js("selectedBrainConfig().model_path") == "mcp:agent"
    assert page.eval_js("!supportsDecisionMode() && !byId('mcpInlineCard').hidden")
    page.eval_js("(() => { switchDockTab('model'); byId('solo20ImportPanel').open = true; })()")
    assert page.eval_js("!!byId('solo20File') && byId('solo20Import').disabled")
    assert "/7" in page.eval_js("byId('solo20InstallSummary').textContent")
    assert not page.console_errors


def test_community_engine_health_controls_start(live_server, qt_browser, monkeypatch):
    """A ready package must survive /api/meta, including mixed or stale installs."""
    controller = live_server["controller"]
    original = controller.get_meta
    ids = ("siracusa_v23", "victoria_v1", "alphaark_cond_v031")
    statuses = dict.fromkeys(ids, True)

    def meta():
        data = original()
        aa = dict(data["alphaark"], available=False, error="原版未安装")
        for key, ready in statuses.items():
            aa[key + "_available"] = ready
            aa[key + "_error"] = "" if ready else key + " 权重缺失"
        return {**data, "alphaark": aa}

    monkeypatch.setattr(controller, "get_meta", meta)
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    for key in ids:
        assert page.eval_js(f"alphaArkEngineStatus('{key}').available") is True
        assert page.eval_js(f"validateAlphaArkStart({{brain:'onnx', model_path:'{key}'}})") == ""

    # Refresh on the same page so stale positive and negative states are exercised.
    statuses["victoria_v1"] = False
    page.eval_js("void loadMeta()")
    page.wait_for("alphaArkEngineStatus('victoria_v1').error.includes('权重缺失')")
    assert "victoria_v1 权重缺失" in page.eval_js(
        "validateAlphaArkStart({brain:'onnx', model_path:'victoria_v1'})"
    )
    assert page.eval_js("alphaArkEngineStatus('siracusa_v23').available") is True
    statuses["victoria_v1"] = True
    page.eval_js("void loadMeta()")
    page.wait_for("alphaArkEngineStatus('victoria_v1').available")
    assert page.eval_js("alphaArkEngineStatus('victoria_v1').error") == ""
    assert not page.console_errors


def test_route_selections_in_real_workbench(make_isolated_root, live_server_factory, qt_browser):
    # Link the parent so the installed native engines retain their verified paths.
    # The community runner rejects junctions at the individual model root.
    root = make_isolated_root(models_mode="junction")
    for key in ("alphaark_bloodwolf", "siracusa_v23", "metav3_split_d2"):
        if not (root / "models" / key / "manifest.json").exists():
            pytest.skip(f"Optional {key} package not installed")
    live_server = live_server_factory(root)
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    page.eval_js("setBrainZone('solo', 'siracusa_v23')")
    assert page.eval_js("selectedBrainConfig().target_bond") == "siracusaShip"
    assert page.eval_js("validateAlphaArkStart(selectedBrainConfig())") == ""
    assert page.eval_js("byId('alphaArkInlineState').textContent") == "已就绪"
    page.eval_js("setBrainZone('solo', 'alphaark_bloodwolf')")
    assert page.eval_js("selectedBrainConfig().model_path") == "alphaark_bloodwolf"
    assert page.eval_js("!selectedBrainConfig().target_bond && !launchSnapshot().targetBond")
    page.eval_js("setBrainZone('solo', 'siracusa_v23')")
    page.eval_js("setBrainZone('solo', 'auto_route')")
    assert page.eval_js("!selectedBrainConfig().target_bond && !launchSnapshot().targetBond")
    assert page.eval_js("selectedBrainConfig().model_path") == "auto_route", page.eval_js(
        "availableModels.map(m => m.id)"
    )
    assert page.eval_js("selectedBrainConfig().route_fallback_model") == "metav3_split_d2"
    assert page.eval_js("!supportsDecisionMode()")
    assert page.eval_js("!Array.from(byId('selRouteFallbackModel').options).some(o => o.value.endsWith('.onnx') || o.value === 'siracusa_v23')")
    solo_ids = page.eval_js("Array.from(byId('selModel').options, o => o.value)")
    assert page.click("#btnZoneCoop")
    assert page.eval_js("Array.from(byId('selModel').options, o => o.value)") == solo_ids
    config = page.eval_js("selectedBrainConfig()")
    assert config["model_path"] == "auto_route" and config["coop"] and config["play_mode"] == "coop"
    assert config["route_fallback_model"] == "metav3_split_d2"
    assert page.eval_js("!byId('openingRouteRow').hidden && !byId('fieldRouteFallback').hidden")
    page.eval_js("setBrainZone('coop', 'siracusa_v23')")
    assert page.eval_js("validateAlphaArkStart(selectedBrainConfig())") == ""
    assert page.eval_js("byId('alphaArkInlineState').textContent") == "已就绪"
    assert page.eval_js("selectedBrainConfig().model_path") == "siracusa_v23"
    assert page.click("#btnZoneSolo")
    assert page.eval_js("selectedBrainConfig().model_path") == "siracusa_v23"
    assert page.eval_js("launchSnapshot().lastModelId") == "siracusa_v23"
    assert page.eval_js("!('lastSoloModelId' in launchSnapshot()) && !('lastCoopModelId' in launchSnapshot())")

    assert page.eval_js("!byId('solo20InstallSummary').textContent.includes('待安装')")
    # A bundled reranker changes the weights on the existing model. It is not
    # a separate game brain or a dependency of the Solo20 installation.
    page.eval_js("""(() => {
      weightIndex.economy.push({id: 'alpha_stronghold_v440', name: 'AlphaStronghold v440',
        base: '*', path: 'weights/economy/alpha_stronghold_v440/v440.onnx'});
      availableModels.push({id: 'bundled_demo', display_name: 'Demo', bundled: true, desc:'CPU'});
    })()""")
    assert page.click(".library-open")
    assert page.click("#libraryFilters [data-filter='local']")
    page.wait_for("!!document.querySelector('#libraryRows [data-model-id=bundled_demo]')")
    assert page.click("#libraryRows [data-model-id=alpha_stronghold_v440] button")
    page.wait_for("!byId('utilityDock').open")
    assert page.eval_js("selectedBrainConfig().model_path") == "siracusa_v23"
    assert page.eval_js("selectedBrainConfig().economy_weight") == "alpha_stronghold_v440"
    assert page.click("#btnZoneCoop")
    assert page.eval_js("launchSnapshot().economyWeight") == "alpha_stronghold_v440"
    assert page.eval_js("selectedBrainConfig().economy_weight") == "alpha_stronghold_v440"
    assert page.click("#btnWeights")
    assert page.eval_js("byId('weightPaths').textContent.includes('v440.onnx')")
    assert page.eval_js("byId('weightPaths').textContent.includes('suzuran')")
    assert not page.console_errors


def test_solo20_selection_uses_installed_bond(live_server, qt_browser):
    from agent.solo20_assets import runtime_ready

    if not runtime_ready(MAA_ROOT):
        pytest.skip("Optional Solo20 runtime not installed")
    root = live_server["root_dir"]
    if not (root / "models/alphaark/manifest.json").exists():
        pytest.skip("Optional AlphaArk package not installed")
    shutil.copytree(MAA_ROOT / "models/solo20", root / "models/solo20")
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    page.eval_js("setBrainZone('solo', 'solo20')")
    assert page.eval_js("selectedBrainConfig().model_path") == "solo20"
    page.eval_js("(() => { byId('selTargetBond').value = 'sargonShip'; onTargetBondChange(); })()")
    assert page.eval_js("selectedBrainConfig().target_bond") == "sargonShip"
    assert page.eval_js("byId('selStrategy').value === 'band_sargon' && byId('selStrategy').disabled")
    assert page.eval_js("!supportsDecisionMode()")
    assert page.eval_js("Array.from(byId('selStrategy').options).every(o => !o.value || o.value === 'band_sargon')")
    assert page.click("#btnZoneCoop")
    cfg = page.eval_js("selectedBrainConfig()")
    assert cfg["model_path"] == "solo20" and cfg["target_bond"] == "sargonShip"
    assert cfg["coop"] and cfg["play_mode"] == cfg["zone"] == "coop"
    assert page.eval_js("!byId('openingRouteRow').hidden && !byId('fieldTargetBond').hidden")
    assert page.eval_js("Array.from(byId('selStrategy').options).every(o => !o.value || o.value === 'band_sargon')")
    assert page.click("#btnZoneSolo")
    assert page.eval_js("selectedBrainConfig().target_bond") == "sargonShip"
    page.eval_js("""(() => {
      const other = solo20Meta.bonds.find(b => b.installed && b.commanders.length > 1);
      if (other) { byId('selTargetBond').value = other.bond_id; onTargetBondChange(); }
    })()""")
    assert page.eval_js("""byId('selTargetBond').value === 'sargonShip' ||
      (!byId('selStrategy').disabled && byId('selStrategy').options.length > 2)""")
    assert not page.console_errors


def test_link_and_restore_ui_on_isolated_disposable_files(make_isolated_root, live_server_factory, qt_browser):
    from agent.slim_workbench import MIN_DEDUP_BYTES

    root = make_isolated_root(models_mode="empty")
    folder = root / "models" / "fixtures"
    folder.mkdir(parents=True)
    a, b = folder / "a.bin", folder / "b.bin"
    for p in (a, b):
        p.write_bytes(b"K" * MIN_DEDUP_BYTES)
    server = live_server_factory(root)
    page = qt_browser
    assert page.open(server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    page.eval_js("(() => { window.confirm = () => false; byId('btnDedupModels').click(); })()")
    assert not a.samefile(b)
    page.eval_js("(() => { window.confirm = () => true; byId('btnDedupModels').click(); })()")
    page.wait_for("byId('slimActionStatus').textContent.includes('已合并 1')")
    assert a.samefile(b)
    page.eval_js("byId('btnRestoreModels').click()")
    page.wait_for("byId('slimActionStatus').textContent.includes('已还原 1')")
    assert not a.samefile(b) and a.read_bytes() == b.read_bytes() == b"K" * MIN_DEDUP_BYTES
    assert not page.console_errors


@pytest.mark.parametrize("active, coop_id, expected", [
    ("solo", "siracusa_v23", "metav3_split_d2"),
    ("coop", "siracusa_v23", "siracusa_v23"),
    ("coop", "models/missing.onnx", "metav3_split_d2"),
])
def test_migrate_split_preferences_keeps_one_existing_selection(
        active, coop_id, expected, make_isolated_root, live_server_factory, qt_browser):
    from agent.launch_preferences import save_launch_choices

    root = make_isolated_root(models_mode="junction")
    for model in ("metav3_split_d2", "siracusa_v23"):
        if not (root / "models" / model / "manifest.json").is_file():
            pytest.skip(f"Optional {model} package not installed")
    server = live_server_factory(root)
    path = server["controller"].launch_file
    save_launch_choices(path, dict(brainZone=active, lastSoloModelId="metav3_split_d2", lastCoopModelId=coop_id))
    page = qt_browser
    assert page.open(server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    assert page.eval_js("brainZone") == active
    assert page.eval_js("selectedBrainConfig().model_path") == expected
    assert page.click("#btnZoneSolo" if active == "coop" else "#btnZoneCoop")
    assert page.eval_js("selectedBrainConfig().model_path") == expected
    assert not page.console_errors


def _opening_root(make_isolated_root, *specialists):
    root = make_isolated_root(models_mode="junction")
    for key in (*specialists, "metav3_split_d2"):
        if not (root / "models" / key / "manifest.json").exists():
            pytest.skip(f"Optional {key} package not installed")
    return root


def test_fixed_pair_and_manual_choice_are_independent(make_isolated_root, live_server_factory, qt_browser):
    root = _opening_root(make_isolated_root, "siracusa_v23", "victoria_v1")
    page = qt_browser
    assert page.open(live_server_factory(root)["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    page.eval_js("selectMode('auto')")
    assert page.set_value("#chkAutoNext", True)
    page.eval_js("""(() => {
      setBrainZone('solo', 'metav3_split_d2');
      byId('selTargetBond').value = 'yanShip'; onTargetBondChange();
      byId('selStrategy').value = 'band_amiya'; onStrategyChange();
      byId('chkLockStrategy').checked = true; onLockStrategyChange();
    })()""")
    assert page.eval_js("isStrategyLockActive()")
    for key, bond, sid, label in (("victoria_v1", "victoriaShip", "band_damaztic", "变形者集群"),
                                  ("siracusa_v23", "siracusaShip", "band_gain", "铃兰")):
        for mode in ("solo", "coop"):
            page.eval_js(f"setBrainZone('{mode}', '{key}')")
            cfg = page.eval_js("selectedBrainConfig()")
            assert (cfg["target_bond"], cfg["strategy_fallbacks"][0]) == (bond, sid)
            assert len(cfg["strategy_fallbacks"]) == 61
            assert page.eval_js("byId('selStrategy').value") == sid
            assert label in page.eval_js("byId('selStrategy').selectedOptions[0].textContent")
            card = page.eval_js(f"""document.querySelector('#coopModelGrid [data-model-id="{key}"] .coop-strats').textContent""")
            assert "固定搭配" in card and label in card
            assert page.eval_js("byId('selTargetBond').disabled && byId('selStrategy').disabled")
            if mode == "solo":
                assert page.eval_js("byId('repeatHint').textContent") == "每局重新核对搭配"
            assert page.eval_js("""['selTargetBond', 'selStrategy'].every(id =>
                getComputedStyle(byId(id)._cselect.trigger.querySelector('.cselect-arrow')).display === 'none')""")
            assert page.eval_js("byId('chkFarmBadges').disabled && byId('lockStrategyWrap').hidden")
            assert page.eval_js("!isStrategyLockActive() && !byId('chkModelHandoff').disabled")
            assert page.eval_js("launchSnapshot().preferredManualStrategy") == "band_amiya"
            assert page.eval_js("launchSnapshot().manualLockStrategy")
    page.eval_js("setBrainZone('coop', 'metav3_split_d2')")
    assert page.eval_js("!byId('selTargetBond').disabled && !byId('selStrategy').disabled")
    assert page.eval_js("byId('selTargetBond').value") == "yanShip"
    assert page.eval_js("byId('selStrategy').value") == "band_amiya"
    assert page.eval_js("isStrategyLockActive() && !byId('lockStrategyWrap').hidden")
    assert not page.console_errors


@pytest.mark.parametrize("model,bond", [("siracusa_v23", "siracusaShip"), ("victoria_v1", "victoriaShip")])
def test_manual_bond_survives_restart_on_same_faction_specialist(
    make_isolated_root, live_server_factory, qt_browser, model, bond,
):
    from agent.launch_preferences import load_launch_choices

    root = _opening_root(make_isolated_root, model)
    page = qt_browser
    url = live_server_factory(root)["base_url"] + "/"
    ready = "typeof metadataReady !== 'undefined' && metadataReady && launchLoaded"
    assert page.open(url)
    page.wait_for(ready)
    page.eval_js("setBrainZone('solo','metav3_split_d2')")
    assert page.set_value("#selTargetBond", bond)
    page.eval_js(f"setBrainZone('coop','{model}')")
    page.eval_js("void saveLaunchChoices()")
    page.wait_for("!launchSaving && !launchPending && !launchWarned")
    saved = load_launch_choices(root / "presets" / "workbench_preferences.json")
    assert saved["lastModelId"] == model
    assert page.open(url + "?reopened=1")
    page.wait_for(ready)
    assert page.eval_js("byId('selTargetBond').disabled && byId('selTargetBond').value") == bond
    page.eval_js("setBrainZone('coop','metav3_split_d2')")
    assert page.eval_js("byId('selTargetBond').value") == bond
    assert not page.console_errors


@pytest.mark.parametrize("model,bond,manual", [
    ("siracusa_v23", "siracusaShip", ""),  # Older V23 always saved its forced bond.
    ("victoria_v1", "victoriaShip", "victoriaShip"),  # Previously a manual pick.
])
def test_migrate_legacy_faction_choices(make_isolated_root, live_server_factory, qt_browser, model, bond, manual):
    from agent.launch_preferences import save_launch_choices

    root = _opening_root(make_isolated_root, model)
    save_launch_choices(root / "presets" / "workbench_preferences.json",
                        {"soloBrain": "onnx", "lastModelId": model, "targetBond": bond})
    page = qt_browser
    assert page.open(live_server_factory(root)["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady && launchLoaded")
    assert page.eval_js("byId('selTargetBond').disabled && byId('selTargetBond').value") == bond
    page.eval_js("setBrainZone('solo','metav3_split_d2')")
    assert page.eval_js("byId('selTargetBond').value") == manual
    assert not page.console_errors
