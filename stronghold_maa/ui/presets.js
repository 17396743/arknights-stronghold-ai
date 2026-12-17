// ── 自定义预设阵容可视化摆阵工作台（棋盘拖放 / 候补暂存 / 盟约模拟 / 分类干员库） ──

function syncPresetStatusBadges() {
  const list = Array.isArray(presetsState.presets) ? presetsState.presets : [];
  const active = list.find(p => p.id === presetsState.active_id) || null;
  const isOn = Boolean(presetsState.enabled && active);
  activePresetLive = isOn ? active : null;

  const badge = byId("presetCountBadge");
  if (badge) {
    badge.textContent = String(list.length);
    badge.classList.toggle("is-live", isOn);
  }
  const topChip = byId("topPresetChip");
  const topTxt = byId("topPresetChipTxt");
  if (topChip && topTxt) {
    topChip.classList.toggle("active", isOn);
    topTxt.textContent = isOn ? `预设: ${active.name}` : "预设未启用";
  }
  const railBox = byId("railPresetBox");
  const railName = byId("railPresetName");
  const railMeta = byId("railPresetMeta");
  const railBtn = byId("btnRailPresetToggle");
  if (railBox && railName && railMeta && railBtn) {
    railBox.classList.toggle("is-enabled", isOn);
    if (isOn) {
      const mTxt = active.mode === "strict" ? "严格搜牌" : "智能辅助";
      const baseMeta = `${(active.units || []).length} 人落位 · ${(active.reserve_ops || []).length} 候补 · ${mTxt}`;
      railName.textContent = `预设已启用：${active.name}`;
      railMeta.textContent = (typeof isOnnxPureModelMode === "function" && isOnnxPureModelMode())
        ? `${baseMeta}（仅规则辅助生效）`
        : baseMeta;
      railBtn.textContent = "关闭";
      railBtn.className = "btn btn-xs btn-sync";
    } else if (active) {
      railName.textContent = `预设待机：${active.name}`;
      railMeta.textContent = `${(active.units || []).length} 人已保存（未启用）`;
      railBtn.textContent = "启用";
      railBtn.className = "btn btn-xs";
    } else {
      railName.textContent = "未启用预设阵容";
      railMeta.textContent = "AI 自主买牌与摆阵";
      railBtn.textContent = "去摆阵";
      railBtn.className = "btn btn-xs";
    }
  }

  const chkEn = byId("chkPresetEnabled");
  const lblEn = byId("lblPresetEnabled");
  const txtEn = byId("txtPresetEnabled");
  const draftIsActiveOn = Boolean(isOn && presetDraft.id && presetDraft.id === presetsState.active_id);
  if (chkEn) chkEn.checked = draftIsActiveOn;
  if (lblEn) lblEn.classList.toggle("is-on", draftIsActiveOn);
  if (txtEn) txtEn.textContent = draftIsActiveOn ? "已启用指导 AI" : "启用指导 AI";
  if (typeof renderAlphaArkInlineCard === "function") renderAlphaArkInlineCard();
}

async function toggleQuickPresetFromRail() {
  const list = Array.isArray(presetsState.presets) ? presetsState.presets : [];
  const active = list.find(p => p.id === presetsState.active_id) || list[0] || null;
  if (!active) {
    switchMainTab("preset", false);
    return;
  }
  const nextEnable = !Boolean(presetsState.enabled);
  await callActivatePreset(active.id, nextEnable);
}

function populatePresetSelector() {
  const sel = byId("selPresetList");
  if (!sel) return;
  const list = Array.isArray(presetsState.presets) ? presetsState.presets : [];
  sel.innerHTML = "";
  if (!presetDraft.id || !list.some(p => p.id === presetDraft.id)) {
    const draftOpt = document.createElement("option");
    draftOpt.value = "";
    draftOpt.textContent = "新建未保存草稿…";
    sel.appendChild(draftOpt);
  }
  list.forEach(p => {
    const opt = document.createElement("option");
    opt.value = p.id;
    const mark = (presetsState.enabled && presetsState.active_id === p.id) ? "● " : "";
    opt.textContent = `${mark}${p.name} (${(p.units || []).length}人)`;
    sel.appendChild(opt);
  });
  sel.value = presetDraft.id && list.some(p => p.id === presetDraft.id) ? presetDraft.id : "";
  syncCustomSelect(sel);
  const delBtn = byId("btnDeletePreset");
  if (delBtn) delBtn.disabled = !Boolean(presetDraft.id && list.some(p => p.id === presetDraft.id));
}

function loadPresetIntoDraft(p) {
  if (!p) {
    presetDraft = {
      id: "",
      name: "",
      map_id: String((byId("selMap") || {}).value || "m01") || "m01",
      mode: "assist",
      lock_positions: true,
      auto_sell_non_preset: false,
      buy_extra_copies: true,
      units: [],
      reserve_ops: [],
      notes: "",
    };
  } else {
    presetDraft = {
      id: String(p.id || ""),
      name: String(p.name || ""),
      map_id: String(p.map_id || "m01") || "m01",
      mode: String(p.mode || "assist"),
      lock_positions: p.lock_positions !== false,
      auto_sell_non_preset: Boolean(p.auto_sell_non_preset),
      buy_extra_copies: p.buy_extra_copies !== false,
      units: (Array.isArray(p.units) ? p.units : []).map(u => ({
        name: String(u.name || ""),
        col: Number(u.col) || 0,
        row: Number(u.row) || 0,
        facing: String(u.facing || "right"),
        priority: String(u.priority || "must"),
        elite_goal: Boolean(u.elite_goal),
      })),
      reserve_ops: [...(Array.isArray(p.reserve_ops) ? p.reserve_ops : [])],
      notes: String(p.notes || ""),
    };
  }
  presetSelectedCell = null;
  presetBrushOp = null;
  const setV = (id, v) => {
    const el = byId(id);
    if (el) { el.value = v; if (el.tagName === "SELECT") syncCustomSelect(el); }
  };
  setV("inpPresetName", presetDraft.name);
  setV("selPresetMode", presetDraft.mode);
  setV("selPresetMap", presetDraft.map_id || "m01");
  const setC = (id, v) => { const el = byId(id); if (el) el.checked = Boolean(v); };
  setC("chkPresetLockPos", presetDraft.lock_positions);
  setC("chkPresetAutoSell", presetDraft.auto_sell_non_preset);
  setC("chkPresetBuyExtra", presetDraft.buy_extra_copies);
  presetDraftLoaded = true;
  populatePresetSelector();
  syncPresetStatusBadges();
  renderPresetAll();
}

function applyPresetsState(st, keepDraft) {
  if (!st || typeof st !== "object") return;
  presetsState = {
    version: 1,
    active_id: String(st.active_id || ""),
    enabled: Boolean(st.enabled),
    presets: Array.isArray(st.presets) ? st.presets : [],
  };
  if (!keepDraft || !presetDraftLoaded) {
    const found = presetsState.presets.find(p => p.id === presetsState.active_id) || presetsState.presets[0] || null;
    loadPresetIntoDraft(found);
  } else {
    populatePresetSelector();
    syncPresetStatusBadges();
  }
  renderLiveBoardTwin(latestAiMemory);
}

function onSelectPresetChange() {
  const id = String((byId("selPresetList") || {}).value || "");
  const found = (presetsState.presets || []).find(p => p.id === id) || null;
  loadPresetIntoDraft(found);
}

function createNewPresetDraft() {
  loadPresetIntoDraft(null);
  const inp = byId("inpPresetName");
  if (inp) inp.focus();
  showToast("已新建空白预设草稿，请摆入干员后保存");
}

function duplicateCurrentPreset() {
  syncDraftMetaFromInputs();
  const baseName = presetDraft.name || "自定义阵容";
  presetDraft.id = "";
  presetDraft.name = `${baseName} 副本`.slice(0, 40);
  const inp = byId("inpPresetName");
  if (inp) inp.value = presetDraft.name;
  populatePresetSelector();
  syncPresetStatusBadges();
  showToast("已复制为新草稿，点击「保存预设」即可另存");
}

function syncDraftMetaFromInputs() {
  const nm = byId("inpPresetName");
  const md = byId("selPresetMode");
  const mp = byId("selPresetMap");
  if (nm) presetDraft.name = String(nm.value || "").trim();
  if (md) presetDraft.mode = String(md.value || "assist");
  if (mp) presetDraft.map_id = String(mp.value || "m01");
  const lk = byId("chkPresetLockPos");
  const as = byId("chkPresetAutoSell");
  const be = byId("chkPresetBuyExtra");
  if (lk) presetDraft.lock_positions = Boolean(lk.checked);
  if (as) presetDraft.auto_sell_non_preset = Boolean(as.checked);
  if (be) presetDraft.buy_extra_copies = Boolean(be.checked);
}

async function saveCurrentPreset(enableAndGo) {
  syncDraftMetaFromInputs();
  if (!presetDraft.name) {
    const defaultName = presetDraft.units.length
      ? `${presetDraft.units[0].name}等${presetDraft.units.length}人阵`
      : "自定义预设";
    presetDraft.name = defaultName;
    const nmEl = byId("inpPresetName");
    if (nmEl) nmEl.value = defaultName;
  }
  if (!presetDraft.units.length && !presetDraft.reserve_ops.length) {
    showToast("请先在虚拟网格中摆入至少 1 名干员（或添加候补买牌）");
    return;
  }
  const body = {
    preset: { ...presetDraft },
    activate: true,
  };
  if (enableAndGo) body.enable = true;
  try {
    const res = await fetch("/api/presets/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      showToast(`保存失败：${data.error || res.status}`);
      return;
    }
    if (data.preset) presetDraft.id = data.preset.id;
    applyPresetsState(data.state, false);
    const modeTip = (enableAndGo && typeof isOnnxPureModelMode === "function" && isOnnxPureModelMode())
      ? "（当前为 AI 原始决策模式，切至规则辅助或规则脚本后生效）"
      : "";
    showToast((data.message || "预设已保存") + modeTip);
    if (enableAndGo) {
      switchMainTab("main", false);
    }
  } catch (_e) {
    showToast("保存预设请求失败，请检查后台服务");
  }
}

async function callActivatePreset(activeId, enabled) {
  try {
    const res = await fetch("/api/presets/activate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ active_id: activeId, enabled: Boolean(enabled) }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      showToast(`切换失败：${data.error || res.status}`);
      return false;
    }
    applyPresetsState(data.state, true);
    const modeTip = (enabled && typeof isOnnxPureModelMode === "function" && isOnnxPureModelMode())
      ? "（当前为 AI 原始决策模式，不强制切换模式）"
      : "";
    showToast((data.message || "已更新预设启用状态") + modeTip);
    return true;
  } catch (_e) {
    showToast("更新预设状态请求失败");
    return false;
  }
}

async function onTogglePresetEnabled(checked) {
  if (!presetDraft.id || !(presetsState.presets || []).some(p => p.id === presetDraft.id)) {
    if (checked) {
      await saveCurrentPreset(false);
      if (presetDraft.id) await callActivatePreset(presetDraft.id, true);
    }
    return;
  }
  await callActivatePreset(presetDraft.id, checked);
}

async function deleteCurrentPreset() {
  if (!presetDraft.id) return;
  const nm = presetDraft.name || presetDraft.id;
  try {
    const res = await fetch("/api/presets/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: presetDraft.id }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      showToast(`删除失败：${data.error || res.status}`);
      return;
    }
    applyPresetsState(data.state, false);
    showToast(data.message || `已删除预设「${nm}」`);
  } catch (_e) {
    showToast("删除预设请求失败");
  }
}

function onPresetMapChange() {
  const mp = byId("selPresetMap");
  presetDraft.map_id = String((mp && mp.value) || "m01");
  renderPresetBoard();
  renderPresetSide();
}

function isOpLegalOnTile(opName, tileKind) {
  if (tileKind === "obstacle") return false;
  const op = opByName.get(opName);
  if (op && op.is_melee && tileKind === "high") return false;
  return true;
}

function setOpClickMode(mode) {
  opClickMode = mode === "brush" ? "brush" : "reserve";
  document.querySelectorAll("#presetPickModeSwitch .seg-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.pick === opClickMode);
  });
  renderPresetOpLibrary();
}

function onOpTileClick(opName) {
  if (opClickMode === "reserve") {
    const idx = presetDraft.reserve_ops.indexOf(opName);
    if (idx >= 0) {
      presetDraft.reserve_ops.splice(idx, 1);
      if (presetBrushOp === opName && presetBrushSource === "reserve") {
        presetBrushOp = null;
      }
      showToast(`已将「${opName}」移出右侧候补池`);
    } else {
      if (presetDraft.reserve_ops.length >= 16) {
        showToast("候补池最多暂存 16 名干员，请先拖上棋盘或移出一位");
        return;
      }
      presetDraft.reserve_ops.push(opName);
      presetBrushOp = opName;
      presetBrushSource = "reserve";
      showToast(`已收入右侧候补池：${opName}（${presetDraft.reserve_ops.length}/16，可直接回上方拖入棋盘）`);
    }
    renderPresetAll();
    updatePresetFloatTopBtn();
  } else {
    setPresetBrush(opName, "lib");
  }
}

function setPresetBrush(opName, source = "lib") {
  if (!opName || (presetBrushOp === opName && presetBrushSource === source)) {
    presetBrushOp = null;
    presetBrushSource = "lib";
  } else {
    presetBrushOp = opName;
    presetBrushSource = source === "reserve" ? "reserve" : "lib";
  }
  renderPresetBrushBanner();
  renderPresetBoard();
  renderPresetSide();
  renderPresetOpLibrary();
  updatePresetFloatTopBtn();
}

function updatePresetFloatTopBtn() {
  const btn = byId("presetFloatTopBtn");
  const cnt = byId("presetFloatCount");
  if (!btn) return;
  const rLen = Array.isArray(presetDraft.reserve_ops) ? presetDraft.reserve_ops.length : 0;
  const shouldShow = activeMainTab === "preset" && window.scrollY > 340 && (rLen > 0 || Boolean(presetBrushOp));
  btn.classList.toggle("show", shouldShow);
  if (cnt) cnt.textContent = rLen > 0 ? `候补 ${rLen}` : "画笔就绪";
}

function scrollBackToPresetBoard() {
  const el = byId("panelPreset");
  if (el) window.scrollTo({ top: 0, behavior: "smooth" });
}

function renderPresetBrushBanner() {
  const bar = byId("presetBrushBanner");
  const btn = byId("btnCancelBrush");
  if (!bar) return;
  if (presetBrushOp) {
    const op = opByName.get(presetBrushOp);
    const ruleTxt = op && op.is_melee ? "近战地面（仅可放 G/S 格，不可上高台 H）" : "远程/医疗（高台 H 与地面均可放）";
    const fromTxt = presetBrushSource === "reserve" ? "（来自右侧候补池，落子后自动移入棋盘）" : "";
    bar.classList.add("active");
    bar.querySelector("span").innerHTML = `待放置画笔：<b>${escHtml(presetBrushOp)}</b>（${op ? `${op.tier}阶 · ${escHtml(op.profession)} · ` : ""}${ruleTxt}）${fromTxt} — 点击高亮合法格位落子，按 <kbd>Esc</kbd> 取消`;
    if (btn) btn.style.display = "";
  } else {
    bar.classList.remove("active");
    bar.querySelector("span").innerHTML = "在下方分类库<strong>点选干员收入右侧候补池</strong>，回到此处直接<strong>从右侧拖进棋盘</strong>（或点击候补再点格位）；已摆干员可拖拽互换、拖回候补或右键移除。";
    if (btn) btn.style.display = "none";
  }
}

function placeFromReserveToCell(opName, col, row) {
  const mapObj = getMapMeta(presetDraft.map_id);
  const info = buildMapTerrainInfo(mapObj);
  const tile = info.cells.find(t => t.col === col && t.row === row);
  if (!tile || !isOpLegalOnTile(opName, tile.terrain_kind)) {
    const op = opByName.get(opName);
    showToast(tile && tile.terrain_kind === "high" && op && op.is_melee
      ? `近战干员「${opName}」不能放在高台格 (${col},${row})`
      : `格位 (${col},${row}) 为不可部署障碍格`);
    return false;
  }
  const existingIdx = presetDraft.units.findIndex(u => u.col === col && u.row === row);
  if (existingIdx < 0 && presetDraft.units.length >= 12) {
    showToast("棋盘最多摆 12 名干员（可拖到已有干员格位直接替换）");
    return false;
  }
  const displacedName = existingIdx >= 0 ? presetDraft.units[existingIdx].name : "";
  const newEntry = {
    name: opName,
    col,
    row,
    facing: existingIdx >= 0 ? (presetDraft.units[existingIdx].facing || "right") : "right",
    priority: existingIdx >= 0 ? (presetDraft.units[existingIdx].priority || "must") : "must",
    elite_goal: false,
  };
  if (existingIdx >= 0) presetDraft.units[existingIdx] = newEntry;
  else presetDraft.units.push(newEntry);

  const rIdx = presetDraft.reserve_ops.indexOf(opName);
  if (rIdx >= 0) presetDraft.reserve_ops.splice(rIdx, 1);

  let returnedNote = "";
  if (displacedName && displacedName !== opName) {
    if (!presetDraft.reserve_ops.includes(displacedName) && presetDraft.reserve_ops.length < 16) {
      presetDraft.reserve_ops.push(displacedName);
      returnedNote = `，「${displacedName}」已退回候补池`;
    }
  }
  presetSelectedCell = { col, row };
  renderPresetAll();
  updatePresetFloatTopBtn();
  showToast(`已将「${opName}」放入 (${col},${row})${returnedNote}`);
  return true;
}

function placeOpOnPresetCell(opName, col, row, opts = {}) {
  const mapObj = getMapMeta(presetDraft.map_id);
  const info = buildMapTerrainInfo(mapObj);
  const tile = info.cells.find(t => t.col === col && t.row === row);
  if (!tile || !isOpLegalOnTile(opName, tile.terrain_kind)) {
    const op = opByName.get(opName);
    showToast(tile && tile.terrain_kind === "high" && op && op.is_melee
      ? `近战干员「${opName}」不能放在高台格 (${col},${row})`
      : `格位 (${col},${row}) 为不可部署障碍格`);
    return false;
  }
  const existingIdx = presetDraft.units.findIndex(u => u.col === col && u.row === row);
  if (existingIdx < 0 && presetDraft.units.length >= 12) {
    showToast("棋盘预设最多放置 12 名干员，请先移出一位再放");
    return false;
  }
  const newEntry = {
    name: opName,
    col,
    row,
    facing: opts.facing || "right",
    priority: opts.priority || "must",
    elite_goal: Boolean(opts.elite_goal),
  };
  if (existingIdx >= 0) presetDraft.units[existingIdx] = newEntry;
  else presetDraft.units.push(newEntry);
  presetSelectedCell = { col, row };
  renderPresetAll();
  return true;
}

function removePresetCell(col, row) {
  const before = presetDraft.units.length;
  presetDraft.units = presetDraft.units.filter(u => !(u.col === col && u.row === row));
  if (presetDraft.units.length !== before) {
    if (presetSelectedCell && presetSelectedCell.col === col && presetSelectedCell.row === row) {
      presetSelectedCell = null;
    }
    renderPresetAll();
  }
}

function onPresetCellClick(col, row) {
  if (presetBrushOp) {
    const ok = presetBrushSource === "reserve"
      ? placeFromReserveToCell(presetBrushOp, col, row)
      : placeOpOnPresetCell(presetBrushOp, col, row);
    if (ok) {
      presetBrushOp = null;
      presetBrushSource = "lib";
      renderPresetBrushBanner();
      renderPresetBoard();
      renderPresetSide();
      renderPresetOpLibrary();
      updatePresetFloatTopBtn();
    }
    return;
  }
  const found = presetDraft.units.find(u => u.col === col && u.row === row);
  if (found) {
    presetSelectedCell = { col, row };
    renderPresetBoard();
    renderPresetSide();
  } else {
    presetSelectedCell = null;
    renderPresetBoard();
  }
}

function markBoardDragLegality(opName) {
  const grid = byId("presetBoardGrid");
  if (!grid || !opName) return;
  const mapObj = getMapMeta(presetDraft.map_id);
  const info = buildMapTerrainInfo(mapObj);
  const byXy = new Map(info.cells.map(t => [`${t.col},${t.row}`, t]));
  grid.querySelectorAll(".p-cell").forEach(cell => {
    const t = byXy.get(cell.dataset.xy || "");
    const ok = Boolean(t && isOpLegalOnTile(opName, t.terrain_kind));
    cell.classList.toggle("drop-legal", ok);
    cell.classList.toggle("drop-illegal", !ok);
  });
}

function clearBoardDragLegality() {
  const grid = byId("presetBoardGrid");
  if (grid) {
    grid.querySelectorAll(".p-cell").forEach(cell => {
      cell.classList.remove("drop-legal", "drop-illegal", "drag-over");
    });
  }
  document.querySelectorAll(".res-chip.is-dragging").forEach(el => el.classList.remove("is-dragging"));
  const rCard = byId("presetReserveCard");
  if (rCard) rCard.classList.remove("drop-target-active");
}

function onPresetDragEnd() {
  presetDragPayload = null;
  clearBoardDragLegality();
}

function onPresetCellDragStart(ev, col, row) {
  const found = presetDraft.units.find(u => u.col === col && u.row === row);
  if (!found) { ev.preventDefault(); return; }
  presetDragPayload = { source: "board", name: found.name, fromCol: col, fromRow: row };
  if (ev.dataTransfer) {
    ev.dataTransfer.effectAllowed = "move";
    ev.dataTransfer.setData("text/plain", found.name);
  }
  markBoardDragLegality(found.name);
}

function onReserveDragStart(ev, opName, el) {
  presetDragPayload = { source: "reserve", name: opName };
  if (ev.dataTransfer) {
    ev.dataTransfer.effectAllowed = "move";
    ev.dataTransfer.setData("text/plain", opName);
  }
  if (el) el.classList.add("is-dragging");
  markBoardDragLegality(opName);
}

function onOpTileDragStart(ev, opName) {
  presetDragPayload = { source: "lib", name: opName };
  if (ev.dataTransfer) {
    ev.dataTransfer.effectAllowed = "copy";
    ev.dataTransfer.setData("text/plain", opName);
  }
  markBoardDragLegality(opName);
}

function onReserveZoneDragOver(ev, el) {
  if (!presetDragPayload || (presetDragPayload.source !== "board" && presetDragPayload.source !== "lib")) return;
  ev.preventDefault();
  if (el && !el.classList.contains("drop-target-active")) el.classList.add("drop-target-active");
}

function onReserveZoneDragLeave(ev, el) {
  if (!el) return;
  if (ev && ev.relatedTarget && el.contains(ev.relatedTarget)) return;
  el.classList.remove("drop-target-active");
}

function onReserveZoneDrop(ev, el) {
  ev.preventDefault();
  if (el) el.classList.remove("drop-target-active");
  const pl = presetDragPayload;
  presetDragPayload = null;
  clearBoardDragLegality();
  if (!pl || !pl.name) return;
  if (pl.source === "board") {
    const already = presetDraft.reserve_ops.includes(pl.name);
    if (!already && presetDraft.reserve_ops.length >= 16) {
      showToast("右侧候补池已满（16/16），无法拖回");
      return;
    }
    presetDraft.units = presetDraft.units.filter(u => !(u.col === pl.fromCol && u.row === pl.fromRow));
    if (presetSelectedCell && presetSelectedCell.col === pl.fromCol && presetSelectedCell.row === pl.fromRow) {
      presetSelectedCell = null;
    }
    if (!already) presetDraft.reserve_ops.push(pl.name);
    renderPresetAll();
    updatePresetFloatTopBtn();
    showToast(`已将「${pl.name}」从棋盘拖回右侧候补池`);
  } else if (pl.source === "lib") {
    if (presetDraft.reserve_ops.includes(pl.name)) {
      showToast(`「${pl.name}」已在候补池中`);
      return;
    }
    if (presetDraft.reserve_ops.length >= 16) {
      showToast("右侧候补池最多 16 名干员");
      return;
    }
    presetDraft.reserve_ops.push(pl.name);
    renderPresetSide();
    renderPresetOpLibrary();
    updatePresetFloatTopBtn();
    showToast(`已加入候补池：${pl.name}`);
  }
}

function clearPresetReserve() {
  if (!presetDraft.reserve_ops.length) return;
  presetDraft.reserve_ops = [];
  if (presetBrushSource === "reserve") {
    presetBrushOp = null;
    presetBrushSource = "lib";
  }
  renderPresetAll();
  updatePresetFloatTopBtn();
  showToast("已清空右侧候补池");
}

function onPresetCellDragOver(ev, el) {
  ev.preventDefault();
  if (el && !el.classList.contains("drag-over")) el.classList.add("drag-over");
}

function onPresetCellDragLeave(el) {
  if (el) el.classList.remove("drag-over");
}

function onPresetCellDrop(ev, col, row, el) {
  ev.preventDefault();
  if (el) el.classList.remove("drag-over");
  const pl = presetDragPayload;
  presetDragPayload = null;
  clearBoardDragLegality();
  if (!pl || !pl.name) return;

  const mapObj = getMapMeta(presetDraft.map_id);
  const info = buildMapTerrainInfo(mapObj);
  const dstTile = info.cells.find(t => t.col === col && t.row === row);
  if (!dstTile || !isOpLegalOnTile(pl.name, dstTile.terrain_kind)) {
    const op = opByName.get(pl.name);
    showToast(dstTile && dstTile.terrain_kind === "high" && op && op.is_melee
      ? `近战干员「${pl.name}」不能放到高台 (${col},${row})`
      : `无法将「${pl.name}」放置到 (${col},${row})`);
    return;
  }

  if (pl.source === "board") {
    if (pl.fromCol === col && pl.fromRow === row) return;
    const srcU = presetDraft.units.find(u => u.col === pl.fromCol && u.row === pl.fromRow);
    if (!srcU) return;
    const dstU = presetDraft.units.find(u => u.col === col && u.row === row);
    if (dstU) {
      const srcTile = info.cells.find(t => t.col === pl.fromCol && t.row === pl.fromRow);
      if (!srcTile || !isOpLegalOnTile(dstU.name, srcTile.terrain_kind)) {
        showToast(`「${dstU.name}」无法互换到 (${pl.fromCol},${pl.fromRow})`);
        return;
      }
      dstU.col = pl.fromCol;
      dstU.row = pl.fromRow;
    }
    srcU.col = col;
    srcU.row = row;
    presetSelectedCell = { col, row };
    renderPresetAll();
  } else if (pl.source === "reserve") {
    if (placeFromReserveToCell(pl.name, col, row)) {
      if (presetBrushOp === pl.name && presetBrushSource === "reserve") {
        presetBrushOp = null;
        presetBrushSource = "lib";
        renderPresetBrushBanner();
      }
    }
  } else {
    placeOpOnPresetCell(pl.name, col, row);
  }
}

function updateSelectedPresetUnit(patch) {
  if (!presetSelectedCell) return;
  const u = presetDraft.units.find(x => x.col === presetSelectedCell.col && x.row === presetSelectedCell.row);
  if (!u) return;
  Object.assign(u, patch);
  renderPresetBoard();
  renderPresetSide();
}

function toggleReserveOp(opName, ev) {
  if (ev) { ev.stopPropagation(); ev.preventDefault(); }
  const idx = presetDraft.reserve_ops.indexOf(opName);
  if (idx >= 0) {
    presetDraft.reserve_ops.splice(idx, 1);
    if (presetBrushOp === opName && presetBrushSource === "reserve") {
      presetBrushOp = null;
      presetBrushSource = "lib";
      renderPresetBrushBanner();
      renderPresetBoard();
    }
  } else {
    if (presetDraft.reserve_ops.length >= 16) {
      showToast("候补买牌池最多 16 名干员");
      return;
    }
    presetDraft.reserve_ops.push(opName);
  }
  renderPresetSide();
  renderPresetOpLibrary();
  updatePresetFloatTopBtn();
}

function clearPresetBoard() {
  presetDraft.units = [];
  presetSelectedCell = null;
  renderPresetAll();
  showToast("已清空虚拟网格上的全部预设干员");
}

function importLiveBoardToPreset() {
  if (!latestAiMemory || !latestAiMemory.board || !Array.isArray(latestAiMemory.board.cells)) {
    showToast("当前暂无实机棋盘快照可导入");
    return;
  }
  const imported = [];
  latestAiMemory.board.cells.forEach(c => {
    const nm = String(c.name || c.live_unit || "").trim();
    if (!nm || !opByName.has(nm)) return;
    const col = Number(c.col) || 0;
    const row = Number(c.row) || 0;
    if (col < 0 || col > 6 || row < 0 || row > 3) return;
    if (imported.some(x => x.col === col && x.row === row)) return;
    imported.push({
      name: nm,
      col,
      row,
      facing: c.facing || c.live_facing || "right",
      priority: "must",
      elite_goal: Boolean(c.elite !== undefined && c.elite !== null ? c.elite : c.live_elite),
    });
  });
  if (!imported.length) {
    showToast("当前实机快照中暂无已记名的场上干员");
    return;
  }
  presetDraft.units = imported.slice(0, 12);
  if (latestAiMemory.match?.map_locked !== false && mapById.has(latestAiMemory.match?.map_id)) {
    presetDraft.map_id = latestAiMemory.match.map_id;
    const mp = byId("selPresetMap");
    if (mp) { mp.value = presetDraft.map_id; syncCustomSelect(mp); }
  }
  presetSelectedCell = { col: presetDraft.units[0].col, row: presetDraft.units[0].row };
  renderPresetAll();
  showToast(`已从实机导入 ${presetDraft.units.length} 名干员`);
}

function autoFixIllegalPresetCells() {
  const mapObj = getMapMeta(presetDraft.map_id);
  const info = buildMapTerrainInfo(mapObj);
  const byXy = new Map(info.cells.map(t => [`${t.col},${t.row}`, t]));
  const used = new Set();
  const toFix = [];
  presetDraft.units.forEach(u => {
    const t = byXy.get(`${u.col},${u.row}`);
    if (t && isOpLegalOnTile(u.name, t.terrain_kind)) used.add(`${u.col},${u.row}`);
    else toFix.push(u);
  });
  let moved = 0;
  toFix.forEach(u => {
    const cands = info.cells
      .filter(t => !used.has(`${t.col},${t.row}`) && isOpLegalOnTile(u.name, t.terrain_kind))
      .sort((a, b) => (Math.abs(a.col - u.col) + Math.abs(a.row - u.row)) - (Math.abs(b.col - u.col) + Math.abs(b.row - u.row)));
    if (cands.length) {
      u.col = cands[0].col;
      u.row = cands[0].row;
      used.add(`${u.col},${u.row}`);
      moved += 1;
    }
  });
  renderPresetAll();
  showToast(moved ? `已自动移正 ${moved} 名干员到最近合法格位` : "没有可移正的非法格位");
}

function renderPresetBoard() {
  const mapObj = getMapMeta(presetDraft.map_id);
  const info = renderGatesAndRoutes("presetLeftGates", "presetRightGates", "presetRouteSvg", mapObj);
  const unitByXy = new Map(presetDraft.units.map(u => [`${u.col},${u.row}`, u]));
  const grid = byId("presetBoardGrid");
  if (!grid) return;

  const selectedU = presetSelectedCell
    ? presetDraft.units.find(u => u.col === presetSelectedCell.col && u.row === presetSelectedCell.row) || null
    : null;
  const selRange = selectedU
    ? computeRotatedRange(selectedU.col, selectedU.row, (opByName.get(selectedU.name) || {}).range_offsets || [], selectedU.facing)
    : new Set();

  const parts = [];
  info.cells.forEach(t => {
    const key = `${t.col},${t.row}`;
    const u = unitByXy.get(key) || null;
    const isSel = Boolean(presetSelectedCell && presetSelectedCell.col === t.col && presetSelectedCell.row === t.row);
    const illegal = Boolean(u && !isOpLegalOnTile(u.name, t.terrain_kind));
    let cls = `p-cell t-${escHtml(t.terrain_kind)}`;
    if (u) cls += " has-unit";
    if (isSel) cls += " is-selected";
    if (illegal) cls += " is-illegal";
    if (selRange.has(key)) cls += " in-range";
    if (presetBrushOp) cls += isOpLegalOnTile(presetBrushOp, t.terrain_kind) ? " brush-ok" : " brush-no";

    const spBadge = t.special ? `<span class="mem-sp ${escHtml(t.special)}">${escHtml(SPECIAL_CN[t.special] || t.special)}</span>` : "";
    let body = "";
    let topFaceBadge = "";
    if (u) {
      const op = opByName.get(u.name);
      const arr = facingArrow(u.facing);
      topFaceBadge = `<span class="facing-pill" title="朝向 ${escHtml(arr || "→")}">${escHtml(arr || "→")}</span>`;
      const priCn = u.priority === "must" ? "必拿" : (u.priority === "high" ? "优先" : "补位");
      const dragAttr = `draggable="true" ondragstart="onPresetCellDragStart(event,${t.col},${t.row})" ondragend="onPresetDragEnd()"`;
      body = `<div class="unit-token preset-token pri-${escHtml(u.priority)}" ${dragAttr} title="${escHtml(u.name)} · ${priCn} · 朝向${arr}（可拖拽互换，右键移除）">` +
        `${renderAvatarHtml(u.name, "sm")}` +
        `<div class="unit-token-meta">` +
        `<div class="unit-token-name"><span>${escHtml(u.name)}</span>${u.elite_goal ? '<span class="star">★</span>' : ""}</div>` +
        `<div class="unit-token-sub">${op ? `${op.tier}阶·` : ""}${priCn}${illegal ? " · 非法" : ""}</div>` +
        `</div></div>`;
    } else if (presetBrushOp && isOpLegalOnTile(presetBrushOp, t.terrain_kind)) {
      body = '<div class="p-cell-place-hint">+ 放置</div>';
    }

    parts.push(
      `<div class="${cls}" data-xy="${key}" onclick="onPresetCellClick(${t.col},${t.row})" ` +
      `oncontextmenu="event.preventDefault();removePresetCell(${t.col},${t.row})" ` +
      `ondragover="onPresetCellDragOver(event,this)" ondragleave="onPresetCellDragLeave(this)" ` +
      `ondrop="onPresetCellDrop(event,${t.col},${t.row},this)">` +
      `<div class="cell-top"><span>${t.col},${t.row} <span class="terrain-tag">${escHtml(TERRAIN_TAG[t.terrain_kind] || "G")}</span></span><span class="cell-top-right">${spBadge}${topFaceBadge}</span></div>` +
      `<div class="mem-cell-body">${body}</div></div>`
    );
  });
  grid.innerHTML = parts.join("");
  renderPresetTileInspector(selectedU);
}

function renderPresetTileInspector(u) {
  const box = byId("presetTileInspector");
  if (!box) return;
  if (!u) {
    box.innerHTML = '<span class="muted-note">点击网格中已放置的干员可调整朝向（快捷键 <kbd>R</kbd> 旋转 / <kbd>Delete</kbd> 移除）、追精锐与买牌优先级。</span>';
    return;
  }
  const op = opByName.get(u.name);
  const covs = op ? [...(op.core_covenants || []), ...(op.additional_covenants || [])].join(" / ") : "";
  const fBtn = (dir, sym, title) =>
    `<button type="button" class="facing-btn${u.facing === dir ? " active" : ""}" title="朝${title}" onclick="updateSelectedPresetUnit({facing:'${dir}'})">${sym}</button>`;
  const pBtn = (key, lbl) =>
    `<button type="button" class="mini-pill${u.priority === key ? " active" : ""}" onclick="updateSelectedPresetUnit({priority:'${key}'})">${lbl}</button>`;
  box.innerHTML = `<div class="inspector-ident">
      ${renderAvatarHtml(u.name, "sm")}
      <div>
        <b>${escHtml(u.name)}</b> <span class="tnum inspector-coord">(${u.col},${u.row})</span>
        ${covs ? `<span class="inspector-covs">${escHtml(covs)}</span>` : ""}
      </div>
    </div>
    <div class="inspector-controls">
      <div class="inspector-group"><span class="inspector-lbl">朝向</span>
        <span class="facing-group">${fBtn("left", "←", "左")}${fBtn("up", "↑", "上")}${fBtn("down", "↓", "下")}${fBtn("right", "→", "右")}</span>
      </div>
      <div class="inspector-group"><span class="inspector-lbl">优先级</span>
        ${pBtn("must", "必拿")}${pBtn("high", "优先")}${pBtn("flex", "补位")}
      </div>
      <label class="inline-check">
        <input type="checkbox" ${u.elite_goal ? "checked" : ""} onchange="updateSelectedPresetUnit({elite_goal:this.checked})" /> 追精锐 ★
      </label>
      <button type="button" class="btn btn-xs btn-danger" onclick="removePresetCell(${u.col},${u.row})">移出</button>
    </div>`;
}

function renderPresetSide() {
  const mapObj = getMapMeta(presetDraft.map_id);
  const info = buildMapTerrainInfo(mapObj);
  const byXy = new Map(info.cells.map(t => [`${t.col},${t.row}`, t]));
  const warns = [];
  presetDraft.units.forEach(u => {
    const t = byXy.get(`${u.col},${u.row}`);
    if (!t || t.terrain_kind === "obstacle") warns.push(`「${u.name}」位于障碍格 (${u.col},${u.row})`);
    else if (!isOpLegalOnTile(u.name, t.terrain_kind)) warns.push(`近战「${u.name}」位于高台格 (${u.col},${u.row})`);
  });
  const wBox = byId("presetWarningsBox");
  const fixBtn = byId("btnAutoFixPreset");
  if (wBox) {
    wBox.classList.toggle("show", warns.length > 0);
    wBox.innerHTML = warns.length ? `<b>当前底图地形提示：</b>${warns.map(escHtml).join("；")}（实机将自动改放邻近合法格，或点上方「修正非法格」）。` : "";
  }
  if (fixBtn) fixBtn.style.display = warns.length ? "" : "none";

  const uniqueNames = [...new Set(presetDraft.units.map(u => u.name))];
  const counts = {};
  uniqueNames.forEach(nm => {
    const op = opByName.get(nm);
    if (!op) return;
    const covSet = new Set([...(op.core_covenants || []), ...(op.additional_covenants || [])]);
    covSet.forEach(c => { counts[c] = (counts[c] || 0) + 1; });
  });
  const coreSet = new Set(coreCovenants);
  const entries = Object.entries(counts).map(([name, cnt]) => {
    const ths = covThresholds[name] || [coreSet.has(name) ? 3 : 2];
    const th1 = ths[0] || 2;
    const th2 = ths[1] || null;
    let stage = 0;
    if (name === "独行") stage = cnt === 1 ? 1 : 0;
    else if (th2 && cnt >= th2) stage = 2;
    else if (cnt >= th1) stage = 1;
    return { name, cnt, th1, th2, stage, isCore: coreSet.has(name) };
  });
  entries.sort((a, b) => (b.stage - a.stage) || ((b.isCore ? 1 : 0) - (a.isCore ? 1 : 0)) || (b.cnt - a.cnt) || a.name.localeCompare(b.name, "zh-CN"));

  const actCnt = entries.filter(e => e.stage > 0).length;
  const synSum = byId("presetSynergySummary");
  if (synSum) synSum.textContent = `${actCnt} 个激活 · ${uniqueNames.length} 位不同干员`;
  const synBox = byId("presetSynergyBox");
  if (synBox) {
    if (!entries.length) {
      synBox.innerHTML = '<span class="muted-note">在左侧摆入干员后自动计算 1 档 / 2 档羁绊激活</span>';
    } else {
      synBox.innerHTML = entries.map(e => {
        const cls = e.stage === 2 ? "syn-pill st2" : (e.stage === 1 ? "syn-pill st1" : "syn-pill");
        const nextTh = (e.stage >= 1 && e.th2) ? e.th2 : e.th1;
        const stTag = e.stage > 0 ? `<span class="syn-tag">${e.stage}档</span>` : "";
        return `<span class="${cls} tnum">${escHtml(e.name)} ${e.cnt}/${nextTh}${stTag}</span>`;
      }).join("");
    }
  }

  const pCnt = byId("presetPlacedCount");
  if (pCnt) pCnt.textContent = `${presetDraft.units.length} / 12`;
  const pList = byId("presetPlacedList");
  if (pList) {
    if (!presetDraft.units.length) {
      pList.innerHTML = '<span class="muted-note">暂未摆入干员</span>';
    } else {
      const priOrder = { must: 3, high: 2, flex: 1 };
      const sorted = [...presetDraft.units].sort((a, b) => (priOrder[b.priority] - priOrder[a.priority]) || (a.row - b.row) || (a.col - b.col));
      pList.innerHTML = sorted.map(u => {
        const sel = presetSelectedCell && presetSelectedCell.col === u.col && presetSelectedCell.row === u.row;
        const priCn = u.priority === "must" ? "必拿" : (u.priority === "high" ? "优先" : "补位");
        return `<div class="placed-row${sel ? " selected" : ""}" onclick="presetSelectedCell={col:${u.col},row:${u.row}};renderPresetBoard();renderPresetSide()">
          <div class="placed-row-left">
            ${renderAvatarHtml(u.name, "sm")}
            <span class="placed-row-name">${escHtml(u.name)}${u.elite_goal ? '<span class="star">★</span>' : ""}</span>
            <span class="placed-row-coord">(${u.col},${u.row}) ${facingArrow(u.facing)}</span>
          </div>
          <div class="placed-row-right">
            <span class="pri-badge ${escHtml(u.priority)}">${priCn}</span>
            <button type="button" class="btn btn-xs btn-ghost" aria-label="移除${escHtml(u.name)}" onclick="event.stopPropagation();removePresetCell(${u.col},${u.row})">×</button>
          </div>
        </div>`;
      }).join("");
    }
  }

  const rCnt = byId("presetReserveCount");
  if (rCnt) rCnt.textContent = `${presetDraft.reserve_ops.length} / 16`;
  const clrBtn = byId("btnClearReserve");
  if (clrBtn) clrBtn.style.display = presetDraft.reserve_ops.length > 0 ? "" : "none";
  const rList = byId("presetReserveList");
  if (rList) {
    if (!presetDraft.reserve_ops.length) {
      rList.innerHTML = '<div class="reserve-empty">点击下方干员卡片即可快速收入候补池，选完后直接拖进左侧战斗网格</div>';
    } else {
      rList.innerHTML = presetDraft.reserve_ops.map(nm => {
        const op = opByName.get(nm);
        const tier = op ? op.tier : 1;
        const roleTxt = op ? (op.is_melee ? "地面" : (op.is_healer ? "医疗" : "高台")) : "";
        const isBrush = presetBrushOp === nm && presetBrushSource === "reserve";
        const safeJs = jsAttr(nm);
        return `<div class="res-chip${isBrush ? " is-brush" : ""}" data-op="${escHtml(nm)}" data-tier="${tier}" draggable="true" title="拖拽「${escHtml(nm)}」进左侧棋盘，或点击后点格位放置；右键移出" onclick='setPresetBrush(${safeJs},"reserve")' oncontextmenu='event.preventDefault();toggleReserveOp(${safeJs},event)' ondragstart='onReserveDragStart(event,${safeJs},this)' ondragend="onPresetDragEnd()">
          ${renderAvatarHtml(nm, "sm")}
          <div class="res-chip-meta">
            <span class="res-chip-name">${escHtml(nm)}</span>
            <span class="res-chip-sub tnum">${op ? `${op.tier}阶·${roleTxt}` : "候补"}</span>
          </div>
          <button type="button" class="res-chip-del" aria-label="移出候补${escHtml(nm)}" onclick='toggleReserveOp(${safeJs},event)'>×</button>
        </div>`;
      }).join("");
    }
  }
  updatePresetFloatTopBtn();
}

// ── 多维分类干员选择库 ──
function getOpCategoriesForDim(op, dim) {
  if (dim === "core") return (op.core_covenants && op.core_covenants.length) ? op.core_covenants : ["通用无核心"];
  if (dim === "profession") return [op.profession || "其他"];
  if (dim === "tier") return [`${op.tier} 阶`];
  if (dim === "extra") return (op.additional_covenants && op.additional_covenants.length) ? op.additional_covenants : ["无次要盟约"];
  return ["其他"];
}

function getOrderedDimKeys(dim) {
  if (dim === "core") return [...coreCovenants, "通用无核心"];
  if (dim === "profession") return [...PROF_ORDER];
  if (dim === "tier") return ["1 阶", "2 阶", "3 阶", "4 阶", "5 阶", "6 阶"];
  if (dim === "extra") {
    const coreSet = new Set(coreCovenants);
    const extras = allCovenants.filter(c => !coreSet.has(c));
    return [...extras, "无次要盟约"];
  }
  return [];
}

function filterBaseOperators() {
  const q = opSearchQuery.trim().toLowerCase();
  return allOperators.filter(op => {
    if (opRoleFilter === "melee" && !op.is_melee) return false;
    if (opRoleFilter === "ranged" && (op.is_melee || op.is_healer)) return false;
    if (opRoleFilter === "healer" && !op.is_healer) return false;
    if (opTierFilter !== "all" && String(op.tier) !== opTierFilter) return false;
    if (opPoolFilter === "std" && op.is_diy) return false;
    if (opPoolFilter === "diy" && !op.is_diy) return false;
    if (q) {
      const hay = `${op.name} ${op.profession} ${op.sub_profession || ""} ${(op.core_covenants || []).join(" ")} ${(op.additional_covenants || []).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function setOpGroupDim(dim) {
  opGroupDim = dim;
  opSubCat = "all";
  document.querySelectorAll("#presetGroupTabs .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.dim === dim));
  renderPresetOpLibrary();
}

function setOpSubCat(cat) {
  opSubCat = cat;
  renderPresetOpLibrary();
}

function setOpRoleFilter(role) {
  opRoleFilter = role;
  document.querySelectorAll("#presetRoleFilter .mini-pill").forEach(b => b.classList.toggle("active", b.dataset.role === role));
  renderPresetOpLibrary();
}

function setOpTierFilter(tier) {
  opTierFilter = tier;
  document.querySelectorAll("#presetTierFilter .mini-pill").forEach(b => b.classList.toggle("active", b.dataset.tier === tier));
  renderPresetOpLibrary();
}

function setOpPoolFilter(pool) {
  opPoolFilter = pool;
  document.querySelectorAll("#presetPoolFilter .mini-pill").forEach(b => b.classList.toggle("active", b.dataset.pool === pool));
  renderPresetOpLibrary();
}

function onPresetSearchInput() {
  opSearchQuery = String((byId("inpPresetSearch") || {}).value || "");
  renderPresetOpLibrary();
}

function renderPresetOpLibrary() {
  const subBar = byId("presetSubCatBar");
  const wrap = byId("presetOpGroups");
  const cntEl = byId("presetOpMatchCount");
  if (!subBar || !wrap) return;

  const filtered = filterBaseOperators();
  const grouped = new Map();
  const orderedKeys = getOrderedDimKeys(opGroupDim);
  orderedKeys.forEach(k => grouped.set(k, []));
  filtered.forEach(op => {
    getOpCategoriesForDim(op, opGroupDim).forEach(cat => {
      if (!grouped.has(cat)) grouped.set(cat, []);
      grouped.get(cat).push(op);
    });
  });

  const nonEmptyKeys = [...grouped.keys()].filter(k => (grouped.get(k) || []).length > 0);
  if (opSubCat !== "all" && !nonEmptyKeys.includes(opSubCat)) opSubCat = "all";

  const subBtns = [
    `<button type="button" class="cat-pill${opSubCat === "all" ? " active" : ""}" onclick='setOpSubCat("all")'>全部分组 <span class="cnt tnum">${filtered.length}</span></button>`
  ];
  nonEmptyKeys.forEach(k => {
    const list = grouped.get(k) || [];
    subBtns.push(`<button type="button" class="cat-pill${opSubCat === k ? " active" : ""}" onclick='setOpSubCat(${jsAttr(k)})'>${escHtml(k)} <span class="cnt tnum">${list.length}</span></button>`);
  });
  subBar.innerHTML = subBtns.join("");

  if (cntEl) {
    const shownCnt = opSubCat === "all" ? filtered.length : (grouped.get(opSubCat) || []).length;
    cntEl.textContent = `显示 ${shownCnt} / ${allOperators.length} 名 · ${nonEmptyKeys.length} 个分类`;
  }

  if (!filtered.length) {
    wrap.innerHTML = '<div class="coop-empty">没有符合当前筛选条件的干员，请放宽阶数/定位或清空搜索关键词。</div>';
    return;
  }

  const placedCounts = {};
  presetDraft.units.forEach(u => { placedCounts[u.name] = (placedCounts[u.name] || 0) + 1; });
  const resSet = new Set(presetDraft.reserve_ops);

  const renderKeys = opSubCat === "all" ? nonEmptyKeys : [opSubCat];
  wrap.innerHTML = renderKeys.map(k => {
    const list = (grouped.get(k) || []).slice().sort((a, b) => (a.tier - b.tier) || ((a.is_diy ? 1 : 0) - (b.is_diy ? 1 : 0)) || a.name.localeCompare(b.name, "zh-CN"));
    const stdCnt = list.filter(x => !x.is_diy).length;
    const diyCnt = list.length - stdCnt;
    const subNote = diyCnt > 0 ? `常规 ${stdCnt} · 自选5阶 ${diyCnt}` : `${list.length} 名`;
    const tiles = list.map(op => {
      const pCnt = placedCounts[op.name] || 0;
      const isBrush = presetBrushOp === op.name;
      const inRes = resSet.has(op.name);
      const roleTxt = op.is_melee ? "地面" : (op.is_healer ? "医疗" : "高台");
      const covList = [...(op.core_covenants || []), ...(op.additional_covenants || [])].filter(c => c !== k).slice(0, 2).join("/");
      const tip = `${op.name}（${op.tier}阶 · ${op.profession} · ${roleTxt}）\n${opClickMode === "reserve" ? "点击：加入/移出右侧候补池（可拖入棋盘）" : "点击：选为摆阵画笔"} · 也可直接拖拽${op.trait ? "\n" + op.trait : ""}`;
      return `<div class="op-tile${isBrush ? " is-brush" : ""}${pCnt ? " is-placed" : ""}${inRes ? " in-reserve" : ""}" data-tier="${op.tier}" draggable="true" title="${escHtml(tip)}" onclick='onOpTileClick(${jsAttr(op.name)})' ondragstart='onOpTileDragStart(event,${jsAttr(op.name)})' ondragend="onPresetDragEnd()">
        ${renderAvatarHtml(op.name, "lg")}
        <div class="op-tile-info">
          <div class="op-tile-name">
            <span class="ellipsis-text">${escHtml(op.name)}</span>
            ${op.is_diy ? '<span class="op-diy-tag">自选</span>' : ""}
            ${pCnt ? `<span class="op-state-tag tnum">已摆${pCnt > 1 ? "×" + pCnt : ""}</span>` : ""}
            ${inRes && !pCnt ? '<span class="op-res-tag">候补</span>' : ""}
          </div>
          <div class="op-tile-meta tnum">${op.tier}阶 · ${escHtml(op.profession)} · ${roleTxt}${covList ? " · " + escHtml(covList) : ""}</div>
        </div>
        <button type="button" class="op-res-btn${inRes ? " in-res" : ""}" title="${inRes ? "从右侧候补池移出" : "加入右侧候补池（可拖进棋盘）"}" aria-label="${inRes ? "移出候补" : "加入候补"}${escHtml(op.name)}" onclick='toggleReserveOp(${jsAttr(op.name)},event)'>${inRes ? "✓" : "+"}</button>
      </div>`;
    }).join("");
    return `<section class="op-group" data-group="${escHtml(k)}">
      <div class="op-group-hdr"><span>${escHtml(k)}</span><small class="tnum">${escHtml(subNote)}</small></div>
      <div class="op-grid">${tiles}</div>
    </section>`;
  }).join("");
}

function renderPresetAll() {
  renderPresetBrushBanner();
  renderPresetBoard();
  renderPresetSide();
  renderPresetOpLibrary();
}

window.addEventListener("scroll", updatePresetFloatTopBtn, { passive: true });

document.addEventListener("keydown", (ev) => {
  if (activeMainTab !== "preset" || !presetSelectedCell) return;
  const tag = (document.activeElement && document.activeElement.tagName) || "";
  if (/^(INPUT|TEXTAREA|SELECT)$/i.test(tag)) return;
  if (ev.key === "r" || ev.key === "R") {
    const u = presetDraft.units.find(x => x.col === presetSelectedCell.col && x.row === presetSelectedCell.row);
    if (u) {
      ev.preventDefault();
      updateSelectedPresetUnit({ facing: nextFacing(u.facing) });
    }
  } else if (ev.key === "Delete" || ev.key === "Backspace") {
    ev.preventDefault();
    removePresetCell(presetSelectedCell.col, presetSelectedCell.row);
  }
});
