"""A real local workbench with isolated preferences, no game connection."""
import json


def test_coop_emote_dialog_drafts_persistence_and_disable(live_server, qt_browser):
    web = live_server["controller"]
    page = qt_browser
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("typeof CoopEmotes !== 'undefined' && !byId('openEmotes').disabled")
    page.eval_js("byId('openEmotes').click()")
    assert page.eval_js("byId('emoteDialog').open")
    assert page.eval_js("document.querySelectorAll('#emoteChoices input:checked').length") == 3
    assert page.eval_js("[...document.querySelectorAll('#emoteChoices input:checked')].every(x=>x.value==='0')")
    assert page.eval_js("document.querySelectorAll('#emoteChoices input').length") == 21

    def set_draft():
        for key, value in {"opening": 1, "win": 4, "loss": 6}.items():
            page.eval_js(f"byId('emoteForm').elements.{key}.value = '{value}'")

    draft = "JSON.stringify([...document.querySelectorAll('#emoteChoices input:checked')].map(i=>i.value))"
    set_draft()
    page.eval_js("CoopEmotes.sync({coop_emotes:{opening:0,win:0,loss:0}})")
    assert json.loads(page.eval_js(draft)) == ["1", "4", "6"]
    page.eval_js("byId('cancelEmotes').click()")
    page.wait_for("!byId('emoteDialog').open && !byId('openEmotes').disabled")
    page.eval_js("byId('openEmotes').click()")
    page.wait_for("byId('emoteDialog').open")
    assert json.loads(page.eval_js(draft)) == ["0", "0", "0"]
    set_draft()
    page.eval_js("byId('saveEmotes').click()")
    page.wait_for("!byId('emoteDialog').open && byId('openEmotes').classList.contains('configured')")
    assert web.get_manual_control()["coop_emotes"] == {"opening": 1, "win": 4, "loss": 6}
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("byId('openEmotes').classList.contains('configured')")
    page.eval_js("byId('openEmotes').click()")
    assert json.loads(page.eval_js(draft)) == ["1", "4", "6"]
    page.eval_js("byId('clearEmotes').click()")
    assert web.get_manual_control()["coop_emotes"]["loss"] == 6
    page.eval_js("byId('saveEmotes').click()")
    page.wait_for("!byId('emoteDialog').open")
    assert not any(web.get_manual_control()["coop_emotes"].values())
    assert not page.console_errors


def test_emote_dialog_explains_failed_first_read_and_recovers(live_server, qt_browser, monkeypatch):
    web = live_server["controller"]
    page = qt_browser
    slots = {"opening": 4, "win": 2, "loss": 1}
    assert web.update_manual_control({"coop_emotes": slots})[0]
    raw = web.control_file.read_bytes()
    original = web.get_manual_control
    failed = dict(original(), control_unavailable=True, control_error="操作偏好没有读取权限")
    monkeypatch.setattr(web, "get_manual_control", lambda: failed)
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("byId('openEmotes').title.includes('权限') && !byId('openEmotes').disabled")
    page.eval_js("byId('openEmotes').click()")
    assert page.eval_js("byId('emoteDialog').open && !byId('emoteError').hidden")
    assert page.eval_js("byId('emoteError').textContent.includes('权限')")
    assert page.eval_js("byId('clearEmotes').disabled && byId('saveEmotes').disabled")
    assert page.eval_js("!document.querySelector('#emoteChoices input:checked, #emoteChoices input:enabled')")
    monkeypatch.setattr(web, "get_manual_control", original)
    page.wait_for("!byId('saveEmotes').disabled && byId('emoteError').hidden")
    assert page.eval_js("byId('emoteForm').elements.opening.value") == "4"
    page.eval_js("byId('emoteForm').elements.opening.value='6'")
    page.eval_js("CoopEmotes.sync({control_unavailable:true})")
    page.eval_js("CoopEmotes.sync({coop_emotes:{opening:4,win:2,loss:1}})")
    assert page.eval_js("byId('emoteForm').elements.opening.value") == "6"
    page.eval_js("byId('cancelEmotes').click()")
    assert web.control_file.read_bytes() == raw
    assert not page.console_errors


def test_emote_write_denied_keeps_draft_for_retry(live_server, qt_browser, monkeypatch):
    web, page = live_server["controller"], qt_browser
    assert web.update_manual_control({"coop_emotes": {"opening": 2, "win": 3, "loss": 0}})[0]
    raw = web.control_file.read_bytes()
    assert page.open(live_server["base_url"] + "/")
    page.wait_for("byId('openEmotes').classList.contains('configured')")
    page.eval_js("byId('openEmotes').click()")
    page.eval_js("byId('emoteForm').elements.win.value='5'")

    def denied(*args):
        raise PermissionError("private-file-location")

    with monkeypatch.context() as m:
        m.setattr(web, "_write_manual_control", denied)
        page.eval_js("byId('saveEmotes').click()")
        page.wait_for("!byId('emoteError').hidden && byId('emoteError').textContent.includes('写入权限')")
        assert "private-file-location" not in page.eval_js("byId('emoteError').textContent")
        assert page.eval_js("byId('emoteDialog').open && !byId('saveEmotes').disabled")
        assert web.control_file.read_bytes() == raw
    page.eval_js("pollStatus()")
    page.wait_for("byId('emoteForm').elements.win.value === '5'")
    page.eval_js("byId('saveEmotes').click()")
    page.wait_for("!byId('emoteDialog').open")
    assert web.get_manual_control()["coop_emotes"] == {"opening": 2, "win": 5, "loss": 0}
