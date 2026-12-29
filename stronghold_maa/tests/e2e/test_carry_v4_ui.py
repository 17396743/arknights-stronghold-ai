"""A locally retained historical export must not reappear in either selector."""
import pytest

from .harness import MAA_ROOT


@pytest.mark.parametrize("suffix,title,band", [
    ("amiya", "阿米娅特化 S62 IT64", "band_amiya"),
    ("bonus", "复奏特化 S54 IT24", "band_bonus"),
])
def test_v4_workbench(live_server, qt_browser, suffix, title, band):
    key = "alphaark_carry_v4_" + suffix
    if not (MAA_ROOT / "models" / key / "manifest.json").is_file():
        pytest.skip("需要 V4 特化模型")
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof metadataReady !== 'undefined' && metadataReady")
    for zone in ("solo", "coop"):
        page.eval_js(f"setBrainZone('{zone}', '{key}')")
        assert page.eval_js("selectedBrainConfig().model_path") != key
        assert page.eval_js("selectedBrainConfig().play_mode") == zone
        assert key not in page.eval_js("Array.from(byId('selModel').options, o => o.value)")
        assert page.eval_js("launchSnapshot().lastModelId") != key
    assert not page.console_errors
