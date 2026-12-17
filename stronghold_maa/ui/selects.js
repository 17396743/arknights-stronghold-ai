// ── 自定义暗色下拉框（.cselect）与分页/底栏切换控制 ──

function closeAllCustomSelects(exceptWrap = null) {
  document.querySelectorAll(".cselect.open").forEach(w => {
    if (w === exceptWrap) return;
    w.classList.remove("open", "drop-up");
    const trg = w.querySelector(".cselect-trigger");
    if (trg) trg.setAttribute("aria-expanded", "false");
    const card = w.closest(".card, .preset-bar, .preset-board-panel");
    if (card) card.classList.remove("has-open-select");
  });
}

function syncCustomSelect(sel) {
  if (!sel || !sel._cselect) return;
  const { wrap, trigger, labelEl, menu } = sel._cselect;
  const opts = [...sel.options];
  const curOpt = opts.find(o => o.value === sel.value) || opts[0];
  labelEl.textContent = curOpt ? curOpt.textContent : "";
  trigger.title = labelEl.textContent;
  trigger.disabled = sel.disabled;
  const labelNode = sel.labels && sel.labels[0];
  const rawLabel = labelNode
    ? (labelNode.querySelector("span") ? labelNode.querySelector("span").textContent : labelNode.textContent)
    : (sel.getAttribute("aria-label") || "");
  trigger.setAttribute("aria-label", `${String(rawLabel).trim()} ${labelEl.textContent}`.trim());

  menu.innerHTML = "";
  const appendOptItem = (o) => {
    const item = document.createElement("div");
    item.className = "cselect-item" + (o.value === sel.value ? " active" : "");
    item.dataset.value = o.value;
    item.setAttribute("role", "option");
    item.tabIndex = -1;
    item.setAttribute("aria-selected", String(o.value === sel.value));
    item.textContent = o.textContent;
    item.onclick = (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      if (o.disabled || sel.disabled) return;
      trigger.focus({ preventScroll: true });
      const changed = sel.value !== o.value;
      sel.value = o.value;
      syncCustomSelect(sel);
      closeAllCustomSelects();
      if (changed) {
        sel.dispatchEvent(new Event("input", { bubbles: true }));
        sel.dispatchEvent(new Event("change", { bubbles: true }));
      }
    };
    menu.appendChild(item);
  };

  [...sel.children].forEach(node => {
    if (node.tagName === "OPTGROUP") {
      const gHdr = document.createElement("div");
      gHdr.className = "cselect-group";
      gHdr.textContent = node.label || "";
      menu.appendChild(gHdr);
      [...node.children].forEach(ch => {
        if (ch.tagName === "OPTION") appendOptItem(ch);
      });
    } else if (node.tagName === "OPTION") {
      appendOptItem(node);
    }
  });
  wrap.classList.toggle("disabled", Boolean(sel.disabled));
}

function enhanceSelect(sel) {
  if (!sel || sel._cselect) return;
  const wrap = document.createElement("div");
  const isInline = (sel.style && sel.style.width === "auto") || sel.classList.contains("sel-inline");
  const isCompact = isInline || Boolean(sel.closest(".ed-field, .preset-bar, .preset-board-panel"));
  wrap.className = "cselect" + (isInline ? " cselect-inline" : "") + (isCompact ? " cselect-compact" : "");
  if (sel.id) wrap.dataset.for = sel.id;

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "cselect-trigger";
  const labelEl = document.createElement("span");
  labelEl.className = "cselect-label";
  const arrowEl = document.createElement("span");
  arrowEl.className = "cselect-arrow";
  arrowEl.setAttribute("aria-hidden", "true");
  arrowEl.textContent = "▾";
  trigger.appendChild(labelEl);
  trigger.appendChild(arrowEl);

  const menu = document.createElement("div");
  menu.className = "cselect-menu";

  sel.parentNode.insertBefore(wrap, sel);
  wrap.appendChild(sel);
  sel.classList.add("cselect-native");
  sel.tabIndex = -1;
  wrap.appendChild(trigger);
  wrap.appendChild(menu);

  sel._cselect = { wrap, trigger, labelEl, menu };
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  menu.setAttribute("role", "listbox");

  wrap.addEventListener("keydown", ev => {
    if (ev.key === "Tab") {
      closeAllCustomSelects();
      return;
    }
    if (ev.key === "Escape" && wrap.classList.contains("open")) {
      ev.preventDefault();
      ev.stopPropagation();
      closeAllCustomSelects();
      trigger.focus();
      return;
    }
    const current = ev.target.closest(".cselect-item");
    if (current && ["Enter", " "].includes(ev.key)) {
      ev.preventDefault();
      current.click();
      return;
    }
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(ev.key)) return;
    ev.preventDefault();
    ev.stopPropagation();
    if (!wrap.classList.contains("open")) trigger.click();
    const options = [...menu.querySelectorAll(".cselect-item")];
    if (!options.length) return;
    const i = options.indexOf(current || menu.querySelector(".active"));
    const next = ev.key === "Home"
      ? 0
      : (ev.key === "End" ? options.length - 1 : i + (ev.key === "ArrowUp" ? -1 : 1));
    options[Math.max(0, Math.min(next, options.length - 1))]?.focus();
  });

  trigger.onclick = (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    if (sel.disabled) return;
    const willOpen = !wrap.classList.contains("open");
    closeAllCustomSelects(wrap);
    if (willOpen) {
      syncCustomSelect(sel);
      const rect = trigger.getBoundingClientRect();
      const spaceBelow = window.innerHeight - rect.bottom;
      wrap.classList.toggle("drop-up", spaceBelow < 220 && rect.top > 240);
      wrap.classList.add("open");
      trigger.setAttribute("aria-expanded", "true");
      const above = wrap.classList.contains("drop-up");
      menu.style.maxHeight = Math.min(300, Math.max(100, (above ? rect.top : spaceBelow) - 12)) + "px";
      menu.style.left = "0px";
      const overflow = menu.getBoundingClientRect().right - document.documentElement.clientWidth + 12;
      if (overflow > 0) menu.style.left = -Math.min(overflow, Math.max(0, rect.left - 8)) + "px";
      const card = wrap.closest(".card, .preset-bar, .preset-board-panel");
      if (card) card.classList.add("has-open-select");
      const act = menu.querySelector(".cselect-item.active");
      if (act) menu.scrollTop = Math.max(0, act.offsetTop - menu.clientHeight / 2);
    } else {
      wrap.classList.remove("open", "drop-up");
      trigger.setAttribute("aria-expanded", "false");
      const card = wrap.closest(".card, .preset-bar, .preset-board-panel");
      if (card) card.classList.remove("has-open-select");
    }
  };

  sel.addEventListener("change", () => syncCustomSelect(sel));
  const obs = new MutationObserver(() => syncCustomSelect(sel));
  obs.observe(sel, { childList: true, subtree: true, characterData: true });
  syncCustomSelect(sel);
}

function enhanceAllSelects() {
  document.querySelectorAll("select:not([data-native-select])").forEach(enhanceSelect);
  if (!window._cselectDocBound) {
    window._cselectDocBound = true;
    document.addEventListener("click", (ev) => {
      if (!ev.target || !ev.target.closest || !ev.target.closest(".cselect")) {
        closeAllCustomSelects();
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        closeAllCustomSelects();
        if (activeMainTab === "preset" && presetBrushOp && typeof setPresetBrush === "function") {
          setPresetBrush(null);
        }
      }
    });
  }
}

// ── 主分页与底部 Dock 标签页切换 ──
function switchMainTab(tabKey, focusTab) {
  const next = tabKey === "preset" ? "preset" : "main";
  activeMainTab = next;
  if (typeof syncControls === "function") syncControls();
  window.scrollTo(0, 0);
  const map = [
    ["main", "tabMain", "panelMain"],
    ["preset", "tabPreset", "panelPreset"],
  ];
  map.forEach(([key, tid, pid]) => {
    const t = byId(tid);
    const p = byId(pid);
    if (!t || !p) return;
    const on = key === next;
    t.setAttribute("aria-selected", on ? "true" : "false");
    if (on) {
      t.setAttribute("focusgroupstart", "");
      p.removeAttribute("hidden");
    } else {
      t.removeAttribute("focusgroupstart");
      p.setAttribute("hidden", "until-found");
    }
  });
  if (next === "preset") {
    if (typeof renderPresetAll === "function") renderPresetAll();
  } else {
    requestAnimationFrame(() => {
      if (typeof renderShotOverlay === "function") renderShotOverlay(latestAiMemory);
    });
  }
  if (typeof updatePresetFloatTopBtn === "function") updatePresetFloatTopBtn();
  if (focusTab) {
    const targetId = next === "preset" ? "tabPreset" : "tabMain";
    const el = byId(targetId);
    if (el) el.focus();
  }
}

function switchDockTab(tabKey, focusTab) {
  const valid = ["logs", "manual", "shadow", "editor", "model"];
  const next = valid.includes(tabKey) ? tabKey : "logs";
  activeDockTab = next;
  requestAnimationFrame(() => {
    const dock = byId("utilityDock");
    if (dock && dock.getBoundingClientRect().bottom > window.innerHeight) {
      dock.scrollIntoView({ block: "start" });
    }
  });
  const items = [
    ["logs", "dtabLogs", "dpaneLogs"],
    ["manual", "dtabManual", "dpaneManual"],
    ["shadow", "dtabShadow", "dpaneShadow"],
    ["editor", "dtabEditor", "dpaneEditor"],
    ["model", "dtabModel", "dpaneModel"],
  ];
  items.forEach(([key, tid, pid]) => {
    const t = byId(tid);
    const p = byId(pid);
    if (!t || !p) return;
    const on = key === next;
    t.setAttribute("aria-selected", on ? "true" : "false");
    if (on) p.removeAttribute("hidden");
    else p.setAttribute("hidden", "until-found");
  });
  const clrBtn = byId("btnDockClearLogs");
  if (clrBtn) clrBtn.style.display = next === "logs" ? "" : "none";
  if (next === "editor" && typeof renderEdAllVisual === "function") {
    renderEdAllVisual();
  }
  if (focusTab) {
    const entry = items.find(x => x[0] === next);
    const el = entry ? byId(entry[1]) : null;
    if (el) el.focus();
  }
}

function initMainTabs() {
  const tablist = document.querySelector('.page-tabs[role="tablist"]');
  if (tablist) {
    tablist.addEventListener("keydown", (ev) => {
      const tabs = [...tablist.querySelectorAll('[role="tab"]')];
      const curIdx = tabs.indexOf(document.activeElement);
      if (curIdx < 0 || !tabs.length) return;
      let targetIdx = -1;
      if (ev.key === "ArrowRight") targetIdx = (curIdx + 1) % tabs.length;
      else if (ev.key === "ArrowLeft") targetIdx = (curIdx - 1 + tabs.length) % tabs.length;
      else if (ev.key === "Home") targetIdx = 0;
      else if (ev.key === "End") targetIdx = tabs.length - 1;
      if (targetIdx >= 0) {
        ev.preventDefault();
        const id = tabs[targetIdx].id;
        switchMainTab(id === "tabPreset" ? "preset" : "main", true);
      }
    });
  }
  const dlist = document.querySelector('.sub-dock-tabs[role="tablist"]');
  if (dlist) {
    dlist.addEventListener("keydown", (ev) => {
      const tabs = [...dlist.querySelectorAll('[role="tab"]')];
      const curIdx = tabs.indexOf(document.activeElement);
      if (curIdx < 0 || !tabs.length) return;
      let targetIdx = -1;
      if (ev.key === "ArrowRight") targetIdx = (curIdx + 1) % tabs.length;
      else if (ev.key === "ArrowLeft") targetIdx = (curIdx - 1 + tabs.length) % tabs.length;
      else if (ev.key === "Home") targetIdx = 0;
      else if (ev.key === "End") targetIdx = tabs.length - 1;
      if (targetIdx >= 0) {
        ev.preventDefault();
        const map = { dtabLogs: "logs", dtabManual: "manual", dtabShadow: "shadow", dtabEditor: "editor", dtabModel: "model" };
        switchDockTab(map[tabs[targetIdx].id] || "logs", true);
      }
    });
  }
  [["panelMain", "main"], ["panelPreset", "preset"]].forEach(([pid, key]) => {
    const el = byId(pid);
    if (el) el.addEventListener("beforematch", () => switchMainTab(key, false));
  });
  [["dpaneLogs", "logs"], ["dpaneManual", "manual"], ["dpaneShadow", "shadow"], ["dpaneEditor", "editor"], ["dpaneModel", "model"]].forEach(([pid, key]) => {
    const el = byId(pid);
    if (el) el.addEventListener("beforematch", () => switchDockTab(key, false));
  });
}
