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


def test_route_selections_in_real_workbench(make_isolated_root, live_server_factory, qt_browser):
    # Link the parent so the installed native engines retain their verified paths.
    # The community runner rejects junctions at the individual model root.
    root = make_isolated_root(models_mode="junction")
    for key in ("alphaark", "siracusa_v23", "metav3_split_d2"):
        if not (root / "models" / key / "manifest.json").exists():
            pytest.skip(f"Optional {key} package not installed")
    live_server = live_server_factory(root)
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    page.eval_js("setBrainZone('solo', 'siracusa_v23')")
    assert page.eval_js("selectedBrainConfig().target_bond") == "siracusaShip"
    page.eval_js("setBrainZone('solo', 'alphaark')")
    assert page.eval_js("selectedBrainConfig().model_path") == "alphaark"
    assert page.eval_js("!selectedBrainConfig().target_bond && !launchSnapshot().targetBond")
    page.eval_js("setBrainZone('solo', 'siracusa_v23')")
    page.eval_js("setBrainZone('solo', 'auto_route')")
    assert page.eval_js("!selectedBrainConfig().target_bond && !launchSnapshot().targetBond")
    assert page.eval_js("selectedBrainConfig().model_path") == "auto_route", page.eval_js(
        "availableModels.map(m => m.id)"
    )
    assert page.eval_js("selectedBrainConfig().route_fallback_model") == "metav3_split_d2"
    assert page.eval_js("!supportsDecisionMode()")
    assert page.eval_js("!Array.from(byId('selRouteFallbackModel').options).some(o => o.value.endsWith('.onnx'))")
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
    assert page.eval_js("!supportsDecisionMode()")
    assert page.eval_js("Array.from(byId('selStrategy').options).every(o => !o.value || o.value === 'band_sargon')")
    assert not page.console_errors
