"""Offline leaderboard interactions with the same Qt engine used in the desktop."""
import json
from pathlib import Path


def test_offline_roster_and_rankings(qt_browser):
    page = qt_browser
    page.view.resize(1260, 780)
    file = Path(__file__).resolve().parents[2] / "ui/leaderboard.html"
    assert page.open(file.as_uri())
    rows = "document.querySelectorAll('#workbenchRows tr[data-score]')"
    page.wait_for(rows + ".length===6")
    assert page.eval_js("$('archive').hidden && !$('workbench').hidden")
    assert "预装" in page.eval_js("$('workbenchStatus').textContent")
    assert page.eval_js("JSON.stringify([..." + rows + "].map(tr=>tr.cells[0].textContent))") == (
        '["1","2","3","4","—","—"]'
    )
    names = page.eval_js("$('workbenchRows').textContent")
    assert all(s in names for s in ("啊噗噜派 0.6", "R3 IT3", "铃兰", "变形者集群"))
    assert "0.7 ·" not in names and "幻雨之秋 HS5" not in names
    page.eval_js("$('workbenchRows').querySelector('.rowbtn').click()")
    assert page.eval_js("document.querySelectorAll('#workbenchRows td.fold tbody tr').length") == 16
    assert "NaN" not in page.eval_js("$('workbenchRows').textContent")
    assert not page.eval_js("$('workOrder').hidden")
    page.eval_js("$('workOrder').value='combined'")
    page.eval_js("$('workOrder').dispatchEvent(new Event('change'))")
    assert page.eval_js(rows + "[1].cells[1].textContent.includes('MetaV3')")
    assert page.eval_js(rows + "[0].cells[3].textContent") == "15/16"
    assert page.eval_js(rows + "[4].cells[3].textContent") == "8/8"
    assert page.eval_js(rows + "[4].cells[0].textContent") == "—"
    page.eval_js("$('workOrder').value='first'")
    page.eval_js("$('workOrder').dispatchEvent(new Event('change'))")
    page.eval_js("$('stock').click()")
    assert page.eval_js(rows + "[0].cells[1].textContent.includes('MetaV3')")
    assert page.eval_js(rows + "[0].cells[0].textContent") == "1"
    page.eval_js("document.querySelector('#workbenchNav [data-kind=E]').click()")
    assert page.eval_js("$('workOrder').hidden")
    assert page.eval_js(rows + ".length") == 6
    page.eval_js("document.querySelector('#workbenchNav [data-kind=P]').click()")
    assert page.eval_js(rows + ".length") == 5
    assert "共用同一份权重" in page.eval_js("$('workbenchRows').textContent")
    page.view.resize(390, 844)
    page.wait_for("document.documentElement.scrollWidth <= innerWidth+1")
    page.eval_js("$('historyTab').click()")
    assert page.eval_js("!$('archive').hidden && $('workbench').hidden")
    page.eval_js("$('recent').click()")
    assert page.eval_js("$('recent').checked")
    page.eval_js("$('workbenchTab').click()")
    assert page.eval_js("$('archive').hidden && !$('workbench').hidden")
    assert page.eval_js(rows + ".length") == 5
    assert page.eval_js("$('stock').getAttribute('aria-pressed')") == "true"
    page.eval_js("$('historyTab').click()")
    assert page.eval_js("$('recent').checked")
    assert not page.console_errors


def test_picker_changes_availability_without_leaking_names(live_server, qt_browser, monkeypatch):
    from agent import leaderboard
    ctrl, page = live_server["controller"], qt_browser
    url = live_server["base_url"] + "/leaderboard"
    current = []
    monkeypatch.setattr(ctrl, "list_available_models", lambda: current)
    assert page.open(url)
    page.wait_for("!!document.querySelector('#workbenchRows .empty')")
    assert page.eval_js("$('exportWorkbench').disabled && $('archive').hidden")
    assert "尚未安装" in page.eval_js("$('workbenchRows').textContent")
    current.extend([dict(id="alphaark_v040"), dict(id="models/private.onnx")])
    payload = (Path(__file__).resolve().parents[2] / "ui/leaderboard.html").read_bytes()
    run = leaderboard._read_script(payload, "raw")["blocks"][0]["runs"]["solo_a40_a40"]
    monkeypatch.setattr(leaderboard, "_weights", lambda root, entry: (run["he"], run["hp"]))
    assert page.open(url + "?refresh=1")
    page.wait_for("document.querySelectorAll('#workbenchRows .rowbtn').length===1")
    assert "另有 1 套" in page.eval_js("$('workbenchStatus').textContent")
    assert "private.onnx" not in page.eval_js("$('installed').textContent")
    assert page.eval_js("$('workbenchRows').querySelector('.rownum').textContent") == "1"
    page.eval_js("(() => { URL.createObjectURL = b => { b.text().then(s => window.liveCSV = s); "
                 "return 'blob:mock'; }; HTMLAnchorElement.prototype.click = () => {}; "
                 "$('exportWorkbench').click(); })()")
    page.wait_for("typeof window.liveCSV==='string'")
    csv = page.eval_js("window.liveCSV")
    assert len(csv.strip().splitlines()) == 2 and "AlphaArk 0.4.0" in csv and "solo_a40_a40" in csv
    assert "private.onnx" not in csv and "啊噗噜派" not in csv
    assert not page.console_errors


def test_new_scores_filter_both_tables_and_export(live_server, qt_browser):
    page = qt_browser
    assert page.open(live_server["base_url"] + "/leaderboard?theme=dark")
    page.eval_js("document.querySelector('#historyTab').click()")
    page.wait_for("document.querySelectorAll('#tbody .rowbtn').length>1")
    assert page.eval_js("document.documentElement.dataset.theme") == "dark"
    count = "document.querySelectorAll('#tbody .rowbtn').length"
    total = page.eval_js(count)
    page.eval_js("document.querySelector('#recent').click()")
    filtered = page.eval_js(count)
    assert 0 < filtered < total
    assert page.eval_js("document.querySelectorAll('#tbody .recentMark').length") == filtered
    page.eval_js("document.querySelector('#stock').click()")
    assert page.eval_js(count) == filtered
    assert page.eval_js("document.querySelector('#recent').checked")
    page.eval_js("document.querySelector('#nav [data-tab=E]').click()")
    page.eval_js("document.querySelector('#query').value='hs040_r3_it3'")
    page.eval_js("document.querySelector('#query').dispatchEvent(new Event('input'))")
    assert page.eval_js(count) == 1
    page.eval_js("document.querySelector('#tbody .rowbtn').click()")
    assert "幻雨之秋" in page.eval_js("document.querySelector('td.fold').textContent")
    assert page.eval_js("document.querySelectorAll('td.fold table tbody tr').length") >= 8
    # Observe the CSV content without starting a system download.
    page.eval_js("(() => { URL.createObjectURL = b => { b.text().then(s => window.testCSV = s); "
                 "return 'blob:mock'; }; HTMLAnchorElement.prototype.click = () => {}; "
                 "document.querySelector('#download').click(); })()")
    page.wait_for("typeof window.testCSV==='string'")
    csv = page.eval_js("window.testCSV")
    assert len(csv.strip().splitlines()) == 2 and "本次补测" in csv and "幻雨之秋" in csv
    page.eval_js("document.querySelector('#nav [data-tab=X]').click()")
    labels = json.loads(page.eval_js(
        """JSON.stringify([...document.querySelectorAll('#tbody .rowbtn')].map(e=>e.innerText))"""
    ))
    assert sorted(name.split(" ").pop() for name in labels if "叙拉古" in name) == ["Lead2", "Told1"]
    assert len([name for name in labels if "蒸馏 V1 站位" in name or "V2.1 IT35" in name]) == 3
    page.eval_js("document.querySelector('#nav [data-tab=T]').click()")
    page.eval_js("document.querySelector('#tbody .rowbtn').click()")
    assert page.eval_js("document.querySelectorAll('td.fold table tbody tr').length") == 16
    assert not page.console_errors
