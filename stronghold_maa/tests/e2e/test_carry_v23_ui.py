"""A locally retained historical export must not reappear in either selector."""

import pytest

from .harness import MAA_ROOT


@pytest.mark.skipif(
    not (MAA_ROOT / "models/alphaark_carry_v23/manifest.json").is_file(),
    reason="需要 V2.3 IT64 模型",
)
def test_workbench_native_carry_it64(live_server, qt_browser):
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    key = "alphaark_carry_v23"
    for zone in ("solo", "coop"):
        page.eval_js(f"setBrainZone('{zone}', '{key}')")
        assert page.eval_js("selectedBrainConfig().model_path") != key
        assert page.eval_js("selectedBrainConfig().play_mode") == zone
        assert key not in page.eval_js("Array.from(byId('selModel').options, o => o.value)")
        assert page.eval_js("launchSnapshot().lastModelId") != key
    assert not page.console_errors
