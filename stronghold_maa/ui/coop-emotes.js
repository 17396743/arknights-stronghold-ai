(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const dialog = el("emoteDialog");
  const form = el("emoteForm");
  const open = el("openEmotes");
  const error = el("emoteError");
  const events = {opening: "开场", win: "战斗胜利", loss: "战斗失利"};
  let current, busy = false, available = false, hasDraft = false;

  for (const [event, title] of Object.entries(events)) {
    const group = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = title;
    group.append(legend);
    const grid = document.createElement("div");
    for (const slot of [1, 2, 3, 4, 5, 6, 0]) {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "radio";
      input.name = event;
      input.value = slot;
      input.setAttribute("aria-label", slot ? slot + " 号" : "关闭");
      const text = document.createElement("span");
      text.textContent = slot || "关闭";
      label.append(input, text);
      grid.append(label);
    }
    group.append(grid);
    el("emoteChoices").append(group);
  }

  function fill(slots) {
    for (const key in events) form.elements[key].value = String(slots?.[key] || 0);
  }

  function updateButtons() {
    open.disabled = busy;
    el("saveEmotes").disabled = busy || !available;
    el("cancelEmotes").disabled = busy;
    el("clearEmotes").disabled = busy || !available;
    for (const group of form.querySelectorAll("fieldset")) group.disabled = busy || !available;
  }

  function sync(mc) {
    if (busy) return;
    available = Boolean(mc?.coop_emotes && !mc.control_unavailable);
    if (available) {
      current = mc.coop_emotes;
      if (dialog.open && !hasDraft) {
        fill(current);
        hasDraft = true;
      }
      const active = Object.keys(events).filter(k => current[k]);
      open.classList.toggle("configured", active.length > 0);
      el("emoteCaption").textContent = "自动表情" + (active.length ? " · " + active.length + " 项" : "");
      el("emoteState").dataset.summary = active.length
        ? Object.keys(events).map((k, i) => ["开", "胜", "负"][i] + (current[k] || "–")).join("  ") : "联机 · 关闭";
      open.title = active.map(k => events[k] + " " + current[k] + " 号").join("、") || "联机自动表情已关闭";
    } else {
      open.classList.remove("configured");
      el("emoteCaption").textContent = "自动表情";
      el("emoteState").dataset.summary = "偏好不可用";
      open.title = mc?.control_error || "暂时无法读取操作偏好，请稍后再保存。";
    }
    open.setAttribute("aria-label", "自动表情，" + open.title);
    // The status poll can update the summary, never the open form's draft.
    if (!available || error.dataset.offline) {
      error.dataset.offline = available ? "" : "1";
      error.hidden = available;
      error.textContent = available ? "" : open.title;
    }
    updateButtons();
  }

  open.addEventListener("click", () => {
    hasDraft = available;
    if (available) {
      fill(current);
      error.hidden = true;
    } else {
      for (const input of form.querySelectorAll("input")) input.checked = false;
    }
    dialog.showModal();
  });
  el("clearEmotes").addEventListener("click", () => fill(null));
  el("cancelEmotes").addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", e => { if (busy) e.preventDefault(); });
  form.addEventListener("submit", async e => {
    e.preventDefault();
    if (busy || !available) return;
    const slots = Object.fromEntries(Object.keys(events).map(k => [k, Number(form.elements[k].value)]));
    busy = true;
    updateButtons();
    error.hidden = true;
    try {
      const data = await saveManualSettings({coop_emotes: slots});
      if (data.manual.control_unavailable || !data.manual.coop_emotes) {
        throw new Error(data.message || "未能保存自动表情");
      }
      busy = false;
      sync(data.manual);
      dialog.close();
      showToast(Object.values(current).some(Boolean) ? "已保存联机自动表情" : "联机自动表情已关闭");
    } catch (err) {
      error.textContent = err.message || "未能保存自动表情，请重试";
      error.hidden = false;
    } finally {
      busy = false;
      updateButtons();
    }
  });
  window.CoopEmotes = {sync};
})();
