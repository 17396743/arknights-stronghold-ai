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
