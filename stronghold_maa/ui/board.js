// ── 实时战术沙盘（7×4 棋盘 / 蓝红门 / 路径）、补给槽位、实机原图与 AR 识别叠层 ──

function getMapMeta(mapId) {
  if (mapId && mapById.has(mapId)) return mapById.get(mapId);
  return allMaps[0] || null;
}

function buildMapTerrainInfo(mapObj) {
  const routeSet = new Set();
  const specialMap = new Map();
  const leftGates = [false, false, false, false];
  const rightGates = [false, false, false, false];
  const cells = [];

  if (mapObj && Array.isArray(mapObj.routes)) {
    mapObj.routes.forEach(rt => {
      (Array.isArray(rt.cells) ? rt.cells : []).forEach(pt => {
        if (Array.isArray(pt) && pt.length >= 2) {
          routeSet.add(`${pt[0]},${pt[1]}`);
        }
      });
    });
  }
  if (mapObj && mapObj.terrain && typeof mapObj.terrain === "object") {
    Object.entries(mapObj.terrain).forEach(([kind, pts]) => {
      (Array.isArray(pts) ? pts : []).forEach(pt => {
        if (Array.isArray(pt) && pt.length >= 2) {
          specialMap.set(`${pt[0]},${pt[1]}`, kind);
        }
      });
    });
  }

  const rows = (mapObj && Array.isArray(mapObj.cells)) ? mapObj.cells : [];
  for (let r = 0; r < 4; r++) {
    const line = String(rows[r] || "");
    if (line[1] === "D" || line[0] === "D") leftGates[r] = true;
    if (line[9] === "S" || line[10] === "S" || line[11] === "S") rightGates[r] = true;
    for (let c = 0; c < 7; c++) {
      const ch = line[c + 2] || "G";
      const key = `${c},${r}`;
      const sp = specialMap.get(key) || "";
      let kind = "route";
      if (ch === "X") kind = "obstacle";
      else if (ch === "H") kind = "high";
      else if (ch === "G" || ch === "T") {
        kind = routeSet.has(key) ? "route" : "sealed";
      }
      cells.push({ col: c, row: r, ch, terrain_kind: kind, special: sp });
    }
  }
  return { cells, leftGates, rightGates, routeSet, specialMap };
}

function renderGatesAndRoutes(leftId, rightId, svgId, mapObj) {
  const info = buildMapTerrainInfo(mapObj);
  const leftEl = byId(leftId);
  const rightEl = byId(rightId);
  if (leftEl) {
    leftEl.innerHTML = info.leftGates.map((isD, r) =>
      `<div class="gate-slot${isD ? " is-defense" : ""}" title="${isD ? `蓝门防御点 (-1,${r})` : `左边界 R${r}`}">${isD ? '<i data-icon="shield">' + icon("shield") + "</i>蓝门" : `R${r}`}</div>`
    ).join("");
  }
  if (rightEl) {
    rightEl.innerHTML = info.rightGates.map((isS, r) =>
      `<div class="gate-slot${isS ? " is-spawn" : ""}" title="${isS ? `红门出怪口 (7,${r})` : `右边界 R${r}`}">${isS ? '<i data-icon="spawn">' + icon("spawn") + "</i>红门" : `R${r}`}</div>`
    ).join("");
  }
  const svg = byId(svgId);
  if (svg) {
    const routes = (mapObj && Array.isArray(mapObj.routes)) ? mapObj.routes : [];
    const mapX = (c) => {
      if (c <= -1) return 22;
      if (c >= 7) return 878;
      return 52 + (c + 0.5) * (796 / 7);
    };
    const mapY = (r) => (Math.max(0, Math.min(3, r)) + 0.5) * 100;
    const paths = [];
    const arrows = new Set();
    routes.forEach((rt, idx) => {
      const pts = (Array.isArray(rt.cells) ? rt.cells : [])
        .filter(p => Array.isArray(p) && p.length >= 2)
        .map(p => `${mapX(Number(p[0])).toFixed(1)},${mapY(Number(p[1])).toFixed(1)}`);
      if (pts.length >= 2) {
        const d = "M " + pts.join(" L ");
        for (let i = 1; i < pts.length; i++) {
          const [x, y] = pts[i - 1].split(",").map(Number);
          const [u, v] = pts[i].split(",").map(Number);
          if (x === u && y === v) continue;
          const rotation = Math.atan2(v - y, u - x) * 180 / Math.PI;
          const transform = "translate(" + (x + u) / 2 + " " + (y + v) / 2 + ") rotate(" + rotation + ")";
          arrows.add('<path d="M-6 -6 3 0 -6 6Z" fill="#ffc387" transform="' + transform + '"/>');
        }
        paths.push(`<path class="route-path-glow" d="${d}" />`);
        paths.push(`<path class="route-path-line${idx % 2 === 1 ? " alt" : ""}" d="${d}" />`);
      }
    });
    svg.innerHTML = paths.join("") + [...arrows].join("");
  }
  return info;
}

function renderLiveBoardTwin(mem) {
  const selMapVal = String((byId("selMap") || {}).value || "").trim();
  const liveMap = mem?.match?.map_locked === false ? "" : mem?.match?.map_id;
  const preview = lastTaskStatus !== "running" && selMapVal && liveMap !== selMapVal;
  const mapId = (preview && selMapVal) || liveMap || selMapVal || activePresetLive?.map_id || "m01";
  if (preview) mem = null;
  const pending = mem?.match?.map_locked === false || (!mem && lastTaskStatus === "running" && !selMapVal);
  const mapObj = pending ? null : getMapMeta(mapId);

  const labelEl = byId("stageMapLabel");
  if (labelEl) {
    labelEl.textContent = pending ? "等待识别地图" : (mapObj ? `${mapObj.id.toUpperCase()}  ${mapObj.name}` : "地图预览");
  }
  const stateEl = byId("mapState");
  if (stateEl) {
    stateEl.textContent = pending ? "未锁定" : (!mem ? "地图预览" : (mem.match?.map_locked ? "已锁定" : "待识别"));
    stateEl.classList.toggle("is-locked", Boolean(!pending && mem && mem.match?.map_locked));
    stateEl.classList.toggle("is-pending", Boolean(pending));
  }

  const hp = mem?.ocr?.hp;
  const hpEl = byId("mapHealth");
  if (hpEl) {
    hpEl.textContent = (hp == null || mem?.ocr?.unrecognized_check) ? "" : `生命 ${hp}`;
  }

  const info = renderGatesAndRoutes("twinLeftGates", "twinRightGates", "twinRouteSvg", mapObj);
  const baseByXy = new Map();
  info.cells.forEach(tc => baseByXy.set(`${tc.col},${tc.row}`, tc));

  const liveByXy = new Map();
  if (mem && mem.board && Array.isArray(mem.board.cells)) {
    mem.board.cells.forEach(c => {
      liveByXy.set(`${Number(c.col) || 0},${Number(c.row) || 0}`, c);
    });
  }

  const activePreset = activePresetLive || (lastTaskStatus === "running" && mem?.preset?.enabled ? mem.preset : null);
  const presetByXy = new Map();
  if (activePreset && Array.isArray(activePreset.units)) {
    activePreset.units.forEach(u => presetByXy.set(`${Number(u.col) || 0},${Number(u.row) || 0}`, u));
  }

  const boardGrid = byId("memBoardGrid");
  if (!boardGrid) return;

  const htmlParts = [];
  let exactMatched = 0;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 7; c++) {
      const key = `${c},${r}`;
      const base = baseByXy.get(key) || { terrain_kind: "route", special: "" };
      const lc = liveByXy.get(key) || {};
      const tk = pending ? "unknown" : (lc.terrain_kind || base.terrain_kind || "route");
      const sp = pending ? "" : (lc.special || base.special || "");
      const spBadge = sp ? `<span class="mem-sp ${escHtml(sp)}">${escHtml(SPECIAL_CN[sp] || sp)}</span>` : "";

      const unitName = lc.name || lc.live_unit || "";
      const isLive = Boolean(lc.live_occupied || unitName);
      const isElite = (lc.elite !== undefined && lc.elite !== null) ? Boolean(lc.elite) : Boolean(lc.live_elite);
      const facing = lc.facing || lc.live_facing || "right";
      const equips = Array.isArray(lc.equips) ? lc.equips : [];
      const pTarget = pending ? null : (presetByXy.get(key) || null);
      const plannedUnit = pending ? "" : lc.planned_unit;
      const isExactPreset = Boolean(pTarget && isLive && unitName === pTarget.name);
      if (isExactPreset) exactMatched += 1;

      let body = "";
      let topFaceBadge = "";
      if (isLive) {
        const arr = facingArrow(facing);
        topFaceBadge = `<span class="facing-pill" title="朝向 ${escHtml(arr || "→")}">${escHtml(arr || "→")}</span>`;
        const av = unitName ? renderAvatarHtml(unitName, "sm") : `<span class="op-av-fallback sm">?</span>`;
        const star = isElite ? `<span class="star">★</span>` : "";
        const okDot = isExactPreset ? `<span class="preset-ok-dot" title="已按预设精确就位">✓</span>` : "";
        const meta = unitName ? `${lc.live_role || (opByName.get(unitName) || {}).profession || ""}${lc.live_tier || (opByName.get(unitName) || {}).tier || ""}` : "未记名";
        body += `<div class="unit-token${unitName ? "" : " anon"}" title="${escHtml(unitName || "占位")}${isElite ? "★" : ""} ${arr}">` +
          `${av}<div class="unit-token-meta">` +
          `<div class="unit-token-name"><span class="mem-unit-live">${escHtml(unitName || "占位")}</span>${star}${okDot}</div>` +
          `<div class="unit-token-sub">${escHtml(meta)}</div>` +
          `</div></div>`;
        if (equips.length) {
          body += `<div class="mem-unit-eq" title="${escHtml(equips.join(" + "))}">${escHtml(equips.join(" · "))}</div>`;
        }
      }
      if (pTarget && !isExactPreset) {
        const pLbl = `预设 ${pTarget.name}${pTarget.elite_goal ? "★" : ""} ${facingArrow(pTarget.facing)}`;
        body += `<div class="preset-ghost" title="${escHtml(pLbl)}">${escHtml(pLbl)}</div>`;
      } else if (plannedUnit && (!isLive || plannedUnit !== unitName)) {
        const pLbl = `${isLive ? "拟:" : "→"}${lc.planned_unit}${lc.planned_elite ? "★" : ""}${facingArrow(lc.planned_facing)}`;
        body += `<div class="mem-unit-plan" title="${escHtml(pLbl)}">${escHtml(pLbl)}</div>`;
      }

      const hoverName = unitName || (pTarget ? pTarget.name : (plannedUnit || ""));
      const hoverFacing = unitName ? facing : (pTarget ? pTarget.facing : (lc.planned_facing || "right"));
      const cls = `mem-cell t-${escHtml(tk)}${isLive ? " has-live" : ""}${plannedUnit ? " has-plan" : ""}${aimEquipMode ? " aim-ready" : ""}`;
      const hoverAttrs = hoverName
        ? ` onmouseenter='highlightBoardRange("memBoardGrid",${c},${r},${jsAttr(hoverName)},${jsAttr(hoverFacing)})' onmouseleave='clearBoardRange("memBoardGrid")'`
        : "";
      htmlParts.push(
        `<div class="${cls}" data-xy="${key}" onclick="onLiveBoardCellClick(${c},${r})"${hoverAttrs}>` +
        `<div class="mem-cell-top"><span>${c},${r} <span class="terrain-tag">${escHtml(TERRAIN_TAG[tk] || "?")}</span></span><span class="cell-top-right">${spBadge}${topFaceBadge}</span></div>` +
        `<div class="mem-cell-body">${body}</div>` +
        `</div>`
      );
    }
  }
  const markup = htmlParts.join("");
  if (boardGrid._markup !== markup) {
    boardGrid.innerHTML = markup;
    boardGrid._markup = markup;
  }

  const prog = byId("twinPresetProgress");
  if (prog) {
    if (pending) {
      prog.textContent = lastTaskStatus === "running" && lastTaskMode === "auto"
        ? "正在自动复核，未锁定时仅使用所有地图通用的空格"
        : "请展开商店，或在「本局地图」手动确认";
      prog.style.color = "var(--amber)";
    } else if (activePreset && Array.isArray(activePreset.units) && activePreset.units.length) {
      const tot = activePreset.units.length;
      const owned = activePreset.owned !== undefined ? activePreset.owned : exactMatched;
      prog.textContent = `预设「${activePreset.name}」：已持有 ${owned}/${tot} · 精确就位 ${exactMatched}/${tot}`;
      prog.style.color = "var(--accent)";
    } else {
      prog.textContent = aimEquipMode ? "点格穿装已开启：直接点击任意干员格位" : "悬停干员预览攻击范围 · 点击格位纠错";
      prog.style.color = aimEquipMode ? "var(--accent)" : "";
    }
  }
}

function onLiveBoardCellClick(col, row) {
  if (aimEquipMode) {
    let nx = null;
    let ny = null;
    const cells = (latestAiMemory && latestAiMemory.board && Array.isArray(latestAiMemory.board.cells))
      ? latestAiMemory.board.cells : [];
    const found = cells.find(c => Number(c.col) === col && Number(c.row) === row);
    if (found && finiteOrNull(found.norm_x) !== null && finiteOrNull(found.norm_y) !== null) {
      nx = clamp01(found.norm_x);
      ny = clamp01(found.norm_y);
    } else {
      const exp = Boolean(latestAiMemory && latestAiMemory.ocr && latestAiMemory.ocr.shop_expanded);
      [nx, ny] = estimateCellNormPoint(col, row, exp);
    }
    const eqSlot = parseInt((byId("selEquipSlot") || {}).value || "4", 10);
    sendManualCmd("manual_equip", { eq_slot: eqSlot, norm_x: nx, norm_y: ny });
    return;
  }
  pickBoardCellForEditor(col, row);
  switchDockTab("editor", false);
}

// ── 商店 / 装备 / 整备区槽位渲染 ──
function emptySlot(slot) {
  return '<div class="slot-card empty" title="空位 #' + slot + '">#' + slot + "</div>";
}

function renderEmptySlotsPlaceholders() {
  for (const [id, count] of [["memShopGrid", 6], ["memEquipGrid", 5], ["memBenchGrid", 10]]) {
    const grid = byId(id);
    if (grid && !grid.children.length) {
      grid.innerHTML = Array.from({ length: count }, (_, i) => emptySlot(i)).join("");
    }
  }
}

// 增量快照可能只包含有卡的槽位，按槽号补齐，不让空帧残留上一次识别。
function fixedSlots(items, count, render) {
  const slots = new Map((Array.isArray(items) ? items : []).map((item, i) => [Number(item.slot ?? i), item]));
  return Array.from({ length: count }, (_, i) => (slots.has(i) ? render({ ...slots.get(i), slot: i }) : emptySlot(i))).join("");
}

function renderSupplies(mem) {
  const ocr = mem.ocr || {};
  const activePreset = activePresetLive || (lastTaskStatus === "running" && mem.preset?.enabled ? mem.preset : null);
  const presetTargetNames = new Set();
  if (activePreset) {
    (activePreset.units || []).forEach(u => presetTargetNames.add(u.name));
    (activePreset.reserve_ops || []).forEach(n => presetTargetNames.add(n));
  }

  const shopGrid = byId("memShopGrid");
  if (shopGrid && ocr.unrecognized_check) {
    shopGrid.innerHTML = '<span class="mem-pill">未识别到商店</span>';
  } else if (shopGrid) {
    shopGrid.innerHTML = fixedSlots(mem.shop, 6, sc => {
      const name = sc.name || sc.synced_name || sc.ocr_name || "";
      const isConfirmed = sc.inspect_status === "confirmed";
      const isPresetHit = Boolean(!sc.bought && name && presetTargetNames.has(name));
      if (!name && !sc.uncertain) return emptySlot(sc.slot);
      let cls = "slot-card";
      if (sc.bought) cls += " bought";
      else if (sc.avoid_blocked) cls += " avoid";
      else if (sc.uncertain) cls += " warn";
      else if (isConfirmed) cls += " confirmed occ";
      else if (name) cls += " occ";
      if (isPresetHit) cls += " is-preset-hit";
      const rawPrice = sc.cost !== null && sc.cost !== undefined
        ? sc.cost
        : (sc.synced_price !== null && sc.synced_price !== undefined ? sc.synced_price : sc.ocr_price);
      const priceTxt = rawPrice !== null && rawPrice !== undefined ? `${rawPrice}金` : "-";
      const covTxt = Array.isArray(sc.covenants) ? sc.covenants.join("/") : "";
      const kindVal = sc.kind || sc.synced_kind;
      const sub = sc.bought ? "已买/空" : (name ? `${kindVal === "equipment" ? "装备" : "干员"}${sc.synced_tier ? sc.synced_tier + "阶" : ""} · ${priceTxt}` : "空");
      const confTxt = sc.confidence ? `${Math.round(sc.confidence * 100)}%` : "";
      const tag2 = sc.avoid_blocked ? "避开" : (sc.uncertain ? `待查 ${confTxt}` : (isConfirmed ? `✓ ${covTxt || "已确认"}` : (covTxt || confTxt)));
      const hitBadge = isPresetHit ? `<span class="slot-preset-tag">预设</span>` : "";
      return `<div class="${cls}"><div class="slot-card-top"><span class="tnum">#${sc.slot}</span>${hitBadge}</div><b title="${escHtml(name || "空")}">${escHtml(name || "空")}</b><div class="tnum">${escHtml(sub)}</div><div class="slot-card-sub">${escHtml(tag2)}</div></div>`;
    });
  }

  const eqGrid = byId("memEquipGrid");
  if (eqGrid) {
    const eqRoleCn = { dps: "输出装", tank: "坦装", special: "神器", any: "通用" };
    eqGrid.innerHTML = fixedSlots(mem.equip_slots, 5, eq => {
      const isOpErr = eq.inspected_kind === "operator";
      const eqName = eq.inspected_name || eq.name || "";
      const isOccluded = Boolean(eq.occluded) && !eqName && !eq.visual_occupied;
      if (!isOpErr && !isOccluded && !eqName && !eq.visual_occupied) return emptySlot(eq.slot);
      let cls = "slot-card";
      if (isOpErr) cls += " avoid";
      else if (isOccluded) cls += " warn";
      else if (eq.inspect_status === "confirmed") cls += " confirmed occ";
      else if (eqName) cls += " occ";
      else if (eq.visual_occupied) cls += " anon";
      const title = eqName || (isOccluded ? "遮挡" : (eq.visual_occupied ? "待查" : "空"));
      const eqRole = eq.equip_role || eq.role;
      const sub = isOpErr ? "误判干员" : (isOccluded ? "整备遮挡" : (eqName ? (eqRoleCn[eqRole] || "通用") : (eq.visual_occupied ? "已占位" : "-")));
      return `<div class="${cls}"><span class="tnum">#${eq.slot}</span><b title="${escHtml(title)}">${escHtml(title)}</b><div>${escHtml(sub)}</div></div>`;
    });
  }

  const benchGrid = byId("memBenchGrid");
  if (benchGrid) {
    benchGrid.innerHTML = fixedSlots(mem.bench_slots, 10, b => {
      const bName = b.name || b.tracked_name || "";
      const bOcc = Boolean(b.occupied || b.visual_occupied || bName);
      const isPresetHit = Boolean(bName && presetTargetNames.has(bName));
      if (b.occluded) {
        return `<div class="slot-card uncertain"><span class="tnum">#${b.slot}</span><b>${escHtml(bName || "遮挡")}</b><div>${bName ? "上次记忆" : "待复查"}</div></div>`;
      }
      if (!bOcc) return emptySlot(b.slot);
      let cls = "slot-card";
      if (bName) cls += " occ";
      else if (bOcc) cls += " anon";
      if (isPresetHit) cls += " is-preset-hit";
      const eqList = Array.isArray(b.equips) ? b.equips.filter(Boolean) : [];
      const title = bName ? `${bName}${b.elite ? "★" : ""}` : (bOcc ? "有人" : "空");
      const tip = eqList.length ? `${title} · 装备: ${eqList.join("、")}` : title;
      const baseSub = bName ? `${b.role || ""}${b.tier ? b.tier + "阶" : ""}` : (bOcc ? "未记名" : "-");
      const sub = eqList.length ? `${baseSub}·${eqList.length}装` : baseSub;
      return `<div class="${cls}"><span class="tnum">#${b.slot}</span><b title="${escHtml(tip)}">${escHtml(title)}</b><div title="${escHtml(tip)}">${escHtml(sub)}</div></div>`;
    });
  }
}

// ── 战术沙盘 / 实机原图视图切换与 AR 识别叠层 ──
function setLiveViewMode(mode) {
  liveViewMode = mode === "shot" ? "shot" : "twin";
  const vp = byId("stageViewport");
  const bTwin = byId("btnViewTwin");
  const bShot = byId("btnViewShot");
  const autoWrap = byId("shotAutoStreamWrap");
  const hint = byId("shotHint");
  const isShot = liveViewMode === "shot";
  if (vp) vp.classList.toggle("mode-shot", isShot);
  if (bTwin) {
    bTwin.classList.toggle("active", !isShot);
    bTwin.setAttribute("aria-pressed", String(!isShot));
  }
  if (bShot) {
    bShot.classList.toggle("active", isShot);
    bShot.setAttribute("aria-pressed", String(isShot));
  }
  if (autoWrap) autoWrap.style.display = isShot ? "" : "none";
  if (isShot) {
    if (latestAvailableShotTs && latestAvailableShotTs !== lastShotTs) {
      fetchScreenshotFrame(latestAvailableShotTs, "", true);
    } else {
      requestAnimationFrame(() => renderShotOverlay(latestAiMemory));
    }
    if (hint && !lastShotTs) hint.textContent = "等待抓取实机帧";
  } else {
    if (hint) hint.textContent = "沙盘模式 · 零图片回传";
  }
}

function onShotStreamToggle() {
  const chk = byId("chkShotAutoStream");
  if (chk && chk.checked && liveViewMode === "shot" && latestAvailableShotTs && latestAvailableShotTs !== lastShotTs) {
    fetchScreenshotFrame(latestAvailableShotTs, "", true);
  }
}

function fetchScreenshotFrame(nextTs, nextTime, preferJpeg) {
  if (!nextTs || nextTs === loadingShotTs) return;
  const img = byId("shotImg");
  if (!img) return;
  loadingShotTs = nextTs;
  const url = preferJpeg
    ? `/api/screenshot?fmt=jpeg&q=78&t=${nextTs}`
    : `/api/screenshot?t=${nextTs}`;
  img.onload = () => {
    lastShotTs = nextTs;
    if (loadingShotTs === nextTs) loadingShotTs = 0;
    const ph = byId("shotPlaceholder");
    if (ph) ph.style.display = "none";
    img.style.display = "";
    const hint = byId("shotHint");
    if (hint) {
      if (liveViewMode === "shot") {
        const liveTag = lastTaskStatus === "running" ? " · 轻量JPEG流" : "";
        hint.textContent = (nextTime ? `更新于 ${nextTime}` : "已更新") + liveTag;
      } else {
        hint.textContent = "沙盘模式 · 零图片回传";
      }
    }
    requestAnimationFrame(() => renderShotOverlay(latestAiMemory));
  };
  img.onerror = () => {
    if (loadingShotTs === nextTs) loadingShotTs = 0;
  };
  img.style.display = "";
  img.src = url;
}

function toggleShotOverlay() {
  showShotOverlay = !showShotOverlay;
  const btn = byId("btnToggleOverlay");
  if (btn) {
    btn.textContent = showShotOverlay ? "识别叠层: 开" : "识别叠层: 关";
    btn.className = showShotOverlay ? "btn btn-xs btn-sync" : "btn btn-xs";
  }
  renderShotOverlay(latestAiMemory);
}

function toggleMemoryPanel() {
  memPanelCollapsed = !memPanelCollapsed;
  const body = byId("memBody");
  const btn = byId("btnToggleMem");
  if (body) body.style.display = memPanelCollapsed ? "none" : "";
  if (btn) {
    btn.style.transform = memPanelCollapsed ? "rotate(180deg)" : "";
    btn.setAttribute("aria-expanded", String(!memPanelCollapsed));
  }
}

function getRenderedImageBox() {
  const box = byId("shotBox");
  const img = byId("shotImg") || (box ? box.querySelector("img") : null);
  if (!box || !img || img.style.display === "none" || !img.naturalWidth || !img.naturalHeight) {
    return null;
  }
  const boxRect = box.getBoundingClientRect();
  const rect = img.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const natRatio = img.naturalWidth / img.naturalHeight;
  const boxRatio = rect.width / rect.height;
  let renderW = rect.width;
  let renderH = rect.height;
  let offX = 0;
  let offY = 0;
  if (boxRatio > natRatio) {
    renderW = rect.height * natRatio;
    offX = (rect.width - renderW) / 2;
  } else {
    renderH = rect.width / natRatio;
    offY = (rect.height - renderH) / 2;
  }
  return {
    box,
    img,
    boxRect,
    baseX: (rect.left - boxRect.left) + offX,
    baseY: (rect.top - boxRect.top) + offY,
    renderW,
    renderH,
  };
}

function renderShotOverlay(mem) {
  const ov = byId("shotOverlay");
  if (!ov) return;
  if (!showShotOverlay || !mem || !Array.isArray(mem.board && mem.board.cells)) {
    ov.innerHTML = "";
    return;
  }
  const geom = getRenderedImageBox();
  if (!geom) {
    ov.innerHTML = "";
    return;
  }
  const { baseX, baseY, renderW, renderH } = geom;
  const ocr = mem.ocr || {};
  const parts = [];

  const pushRect = (rect, cls) => {
    if (!rect) return;
    const left = baseX + rect[0] * renderW;
    const top = baseY + rect[1] * renderH;
    const width = rect[2] * renderW;
    const height = rect[3] * renderH;
    if (![left, top, width, height].every(Number.isFinite)) return;
    parts.push(`<div class="ar-rect ${cls}" style="left:${left.toFixed(1)}px;top:${top.toFixed(1)}px;width:${width.toFixed(1)}px;height:${height.toFixed(1)}px"></div>`);
  };

  (Array.isArray(mem.board && mem.board.cells) ? mem.board.cells : []).forEach(c => {
    const unitName = c.name || c.live_unit || "";
    const isLive = Boolean(c.live_occupied || unitName);
    const isElite = (c.elite !== undefined && c.elite !== null) ? Boolean(c.elite) : Boolean(c.live_elite);
    const facing = c.facing || c.live_facing || "";
    const rect = safeNormRect(c, 0.06, 0.08);
    const rawNx = finiteOrNull(c.norm_x);
    const rawNy = finiteOrNull(c.norm_y);
    const nx = rawNx !== null ? clamp01(rawNx) : (rect ? rect[0] + rect[2] * 0.5 : 0.5);
    const ny = rawNy !== null ? clamp01(rawNy) : (rect ? rect[1] + rect[3] * 0.5 : 0.5);
    const px = baseX + nx * renderW;
    const py = baseY + ny * renderH;
    if (isLive) {
      const stCls = c.inspect_status === "confirmed" ? "confirmed" : (c.uncertain ? "uncertain" : "");
      if (rect) pushRect(rect, stCls);
      const lbl = `${unitName || `(${c.col},${c.row})占位`}${isElite ? "★" : ""}${facingArrow(facing)}`;
      parts.push(`<div class="ar-tag ar-board-live${stCls ? " " + stCls : ""}" style="left:${px.toFixed(1)}px;top:${py.toFixed(1)}px">${escHtml(lbl)}</div>`);
    } else if (c.planned_unit) {
      parts.push(`<div class="ar-tag ar-board-plan" style="left:${px.toFixed(1)}px;top:${py.toFixed(1)}px">→${escHtml(c.planned_unit)}${facingArrow(c.planned_facing)}</div>`);
    }
    if (isLive && c.planned_unit && c.planned_unit !== unitName) {
      parts.push(`<div class="ar-tag ar-board-plan" style="left:${px.toFixed(1)}px;top:${(py + 15).toFixed(1)}px">拟:${escHtml(c.planned_unit)}${facingArrow(c.planned_facing)}</div>`);
    }
  });

  const eqRoleMap = { dps: "攻", tank: "防", special: "神器", any: "装" };
  (Array.isArray(mem.equip_slots) ? mem.equip_slots : []).forEach(eq => {
    const eqName = eq.inspected_name || eq.name || "";
    const hasVis = Boolean(eq.visual_occupied || eqName);
    const rect = safeNormRect(eq, 0.05, 0.07);
    if (eq.occluded && !hasVis) {
      if (rect) pushRect(rect, "occluded");
      return;
    }
    if (!hasVis) return;
    const stCls = eq.inspect_status === "confirmed" ? "confirmed" : (eq.uncertain ? "uncertain" : "");
    if (rect) pushRect(rect, stCls);
    const rawEqNx = finiteOrNull(eq.norm_x);
    const rawEqNy = finiteOrNull(eq.norm_y);
    const nx = rawEqNx !== null ? clamp01(rawEqNx) : (rect ? rect[0] + rect[2] * 0.5 : 0.5);
    const ny = rawEqNy !== null ? clamp01(rawEqNy) : (rect ? rect[1] + rect[3] * 0.5 : 0.5);
    const px = baseX + nx * renderW;
    const py = baseY + ny * renderH;
    const isOpErr = eq.inspected_kind === "operator";
    const eqRole = eq.equip_role || eq.role;
    const text = isOpErr ? `#${eq.slot} 误:${eqName || "干员"}` : `#${eq.slot} ${eqName || eqRoleMap[eqRole] || "装"}`;
    parts.push(`<div class="ar-tag ${isOpErr ? "ar-equip-err" : "ar-equip"}${stCls ? " " + stCls : ""}" style="left:${px.toFixed(1)}px;top:${py.toFixed(1)}px">${escHtml(text)}</div>`);
  });

  if (ocr.shop_expanded) {
    (Array.isArray(mem.bench_slots) ? mem.bench_slots : []).forEach(b => {
      const bName = b.name || b.tracked_name || "";
      const hasVis = Boolean(b.occupied || b.visual_occupied || bName);
      const rect = safeNormRect(b, 0.05, 0.08);
      if (b.occluded) {
        if (rect) pushRect(rect, "occluded");
        return;
      }
      if (!hasVis) return;
      const stCls = b.inspect_status === "confirmed" ? "confirmed" : (b.uncertain ? "uncertain" : "");
      if (rect) pushRect(rect, stCls);
      const rawBNx = finiteOrNull(b.norm_x);
      const rawBNy = finiteOrNull(b.norm_y);
      const nx = rawBNx !== null ? clamp01(rawBNx) : (rect ? rect[0] + rect[2] * 0.5 : 0.5);
      const ny = rawBNy !== null ? clamp01(rawBNy) : (rect ? rect[1] + rect[3] * 0.5 : 0.5);
      const px = baseX + nx * renderW;
      const py = baseY + ny * renderH;
      const text = `#${b.slot} ${bName || "有人"}${b.elite ? "★" : ""}`;
      parts.push(`<div class="ar-tag ar-bench${stCls ? " " + stCls : ""}" style="left:${px.toFixed(1)}px;top:${py.toFixed(1)}px">${escHtml(text)}</div>`);
    });
  }

  if (ocr.shop_expanded || ocr.in_promo_pick) {
    (Array.isArray(mem.shop) ? mem.shop : []).forEach(sc => {
      const name = sc.name || sc.synced_name || sc.ocr_name || "";
      if (sc.bought || (!name && !sc.uncertain)) return;
      const rect = safeNormRect(sc, 0.109, 0.232);
      if (!rect) return;
      const [nx, ny, nw] = rect;
      const stCls = sc.avoid_blocked ? "avoid" : (sc.uncertain ? "uncertain" : (sc.inspect_status === "confirmed" ? "confirmed" : ""));
      pushRect(rect, stCls);
      const px = baseX + (nx + nw * 0.5) * renderW;
      const py = baseY + ny * renderH;
      const rawPrice = sc.cost !== null && sc.cost !== undefined
        ? sc.cost
        : (sc.synced_price !== null && sc.synced_price !== undefined ? sc.synced_price : sc.ocr_price);
      const price = rawPrice !== null && rawPrice !== undefined ? `${rawPrice}金` : "";
      const prefix = sc.avoid_blocked ? "禁 " : (sc.inspect_status === "confirmed" ? "✓ " : (sc.uncertain ? "? " : ""));
      const lbl = `${prefix}#${sc.slot} ${name || "待查"}${price ? " " + price : ""}`;
      parts.push(`<div class="ar-tag ar-shop${stCls ? " " + stCls : ""}" style="left:${px.toFixed(1)}px;top:${py.toFixed(1)}px;transform:translate(-50%,0)">${escHtml(lbl)}</div>`);
    });
  }

  ov.innerHTML = parts.join("");
}

function renderLiveCounters(ocr, metrics = {}) {
  const m = ocr?.unrecognized_check ? {} : metrics;
  const value = key => ocr?.[key] ?? (m[key] !== "-" ? m[key] : null);
  const round = ocr?.is_question_round ? "?" : value("round");
  const rEl = byId("kpiRound");
  const mEl = byId("kpiMoney");
  if (rEl) rEl.textContent = round == null ? "-" : `R${round}`;
  if (mEl) mEl.textContent = `${value("money") ?? "-"} 金 / ${value("level") ?? "-"} 本`;
}

function renderAiMemory(mem) {
  if (!mem || !mem.board) return;
  latestAiMemory = mem;
  const tag = byId("memUpdatedTag");
  if (tag) tag.textContent = `${mem.updated_at || "-"} · ${mem.phase || "待机"}`;

  const match = mem.match || {};
  const ocr = mem.ocr || {};
  const board = mem.board || {};
  const shadow = mem.shadow || {};

  renderLiveCounters(ocr);

  // 1) 顶部摘要胶囊
  const summary = byId("memSummaryBar");
  if (summary && ocr.unrecognized_check) {
    summary.innerHTML = '<div class="mem-pill warn">画面自检 · 未识别到局内数据</div><div class="mem-pill">棋盘和影子账本仅供参考</div>';
  } else if (summary) {
    const pills = [];
    if (match.map_locked) {
      pills.push(`<div class="mem-pill ok">地图 <b>${escHtml(match.map_id || "?")} ${escHtml(match.map_name || "未知")}</b>（已锁）</div>`);
    } else {
      pills.push('<div class="mem-pill warn">地图 <b>待识别</b> · 可在「本局地图」手动确认</div>');
    }
    pills.push(`<div class="mem-pill hi">策略 <b>${escHtml(match.strategy_name || match.strategy_id || "待识别")}</b></div>`);
    if (match.decision_mode === "model" || match.decision_mode === "assisted") {
      const dmLabel = match.decision_mode === "assisted" ? "规则辅助" : "AI 原始决策";
      pills.push(`<div class="mem-pill ${match.decision_mode === "assisted" ? "warn" : "hi"}">模式 <b>${escHtml(dmLabel)}</b></div>`);
    }
    const posLabel = ({
      boss_push: "首领前压", blue_turtle: "蓝门铁桶", balanced: "均衡防线", front_push: "前压集火",
    })[match.posture] || match.posture || "待决策";
    pills.push(`<div class="mem-pill ${match.posture === "boss_push" ? "warn" : ""}">阵型 <b>${escHtml(posLabel)}</b></div>`);
    const rndLabel = ocr.is_question_round ? "R? (终局)" : (ocr.round !== undefined && ocr.round !== null ? `R${ocr.round}` : "-");
    const hpLabel = ocr.hp !== undefined && ocr.hp !== null ? `${ocr.hp}` : "-";
    pills.push(`<div class="mem-pill ok tnum">生命 <b>${escHtml(hpLabel)}</b> · 回合 <b>${escHtml(rndLabel)}</b> · <b>${escHtml(ocr.money ?? "-")}金/${escHtml(ocr.level ?? "-")}本</b></div>`);

    const layerObj = (match.layers && Object.keys(match.layers).length)
      ? match.layers
      : (ocr.covenant_layers && Object.keys(ocr.covenant_layers).length ? ocr.covenant_layers : null);
    const layerTxt = layerObj ? Object.entries(layerObj).map(([k, v]) => `${k}:${v}`).join(" / ") : "暂无";
    pills.push(`<div class="mem-pill hi tnum">盟约层数 <b>${escHtml(layerTxt)}</b></div>`);

    const banCoreArr = Array.isArray(match.banned_core) ? match.banned_core : [];
    const avoidArr = Array.isArray(match.avoid_covenants) ? match.avoid_covenants : [];
    if (banCoreArr.length || avoidArr.length) {
      pills.push(`<div class="mem-pill ${avoidArr.length ? "bad" : ""}">Ban <b>${escHtml(banCoreArr.join("、") || "无")}</b> · 避开 <b>${escHtml(avoidArr.join("、") || "无")}</b></div>`);
    }

    const remEff = ocr.remaining_deploy_eff !== undefined ? ocr.remaining_deploy_eff : ocr.remaining_deploy;
    const upgSync = ocr.upgrade_cost_synced !== undefined ? ocr.upgrade_cost_synced : ocr.upgrade_cost;
    const ocrTags = [
      ocr.is_rest_phase ? (ocr.is_ready ? "休整已就绪" : "休整期") : "战斗/非休整",
      ocr.shop_expanded ? "商店展开" : "商店收起",
      ocr.in_promo_pick ? "晋升3选1" : null,
      ocr.frozen ? "已冻结" : null,
      ocr.hand_full ? "满手牌" : null,
      remEff !== null && remEff !== undefined ? `可放 ${remEff}` : null,
      upgSync !== null && upgSync !== undefined ? `升费 ${upgSync}${ocr.upgrade_blocked ? "(锁)" : ""}` : null,
    ].filter(Boolean).join(" · ");
    pills.push(`<div class="mem-pill tnum">状态 <b>${escHtml(ocrTags || "-")}</b></div>`);

    if (mem.preset && mem.preset.enabled) {
      pills.push(`<div class="mem-pill hi tnum">预设 <b>${escHtml(mem.preset.name)} ${mem.preset.owned || 0}/${mem.preset.total || 0}</b></div>`);
    }
    if (match.last_reward && match.last_reward.picked) {
      pills.push(`<div class="mem-pill ok">最近选奖 <b>${escHtml(match.last_reward.picked)}</b></div>`);
    }
    summary.innerHTML = pills.join("");
  }

  // 2) 7×4 实时战术沙盘
  renderLiveBoardTwin(mem);

  // 3) 影子账本（收纳在底部 Dock「局内详情」）
  const capEl = byId("memShadowCap");
  const shBoard = Array.isArray(shadow.board) ? shadow.board : [];
  const shBench = Array.isArray(shadow.bench) ? shadow.bench : [];
  const shBag = Array.isArray(shadow.equip_bag) ? shadow.equip_bag : [];
  if (capEl) capEl.textContent = `实机已记 ${board.live_count || 0} 人 · 影子阵容 ${shBoard.length}/${shadow.deploy_cap || 8}`;
  const shBox = byId("memShadowBox");
  if (shBox) {
    const blocks = [];
    const liveCnt = Number(board.live_count || 0);
    if (liveCnt !== shBoard.length && (liveCnt > 0 || shBoard.length > 0)) {
      blocks.push(`<div class="mem-mismatch">实机棋盘记忆（${liveCnt} 人，含已记名 ${board.named_count || 0}）与影子账本（${shBoard.length} 人）存在人数差，常见于局中重启接管或购卡同步间隙。</div>`);
    }
    const shCovs = Array.isArray(shadow.covenants) ? shadow.covenants : [];
    const covHtml = shCovs.length
      ? shCovs.map(c => `<span class="mem-chip tnum${c.stage > 0 ? " active" : ""}">${escHtml(c.name)} ${c.count}/${c.threshold}${c.stage > 0 ? ` · ${c.stage}档` : ""}${c.layers > 0 ? ` · ${c.layers}层` : ""}</span>`).join("")
      : '<span class="muted-note">暂无激活或叠层盟约</span>';
    blocks.push(`<div class="mem-shadow-sec"><div>激活盟约与叠层</div><div class="mem-chip-list">${covHtml}</div></div>`);

    const boardHtml = shBoard.length
      ? shBoard.map(u => {
          const eqArr = Array.isArray(u.equips) ? u.equips : [];
          return `<span class="mem-chip${u.elite ? " elite" : ""}">${escHtml(u.name)}${u.elite ? "★" : ""} (${escHtml(u.role)}${u.tier})${eqArr.length ? " [" + escHtml(eqArr.join("+")) + "]" : ""}</span>`;
        }).join("")
      : '<span class="muted-note">影子场上暂无干员</span>';
    blocks.push(`<div class="mem-shadow-sec"><div>影子主力 (${shBoard.length}/${shadow.deploy_cap || 8})</div><div class="mem-chip-list">${boardHtml}</div></div>`);

    const benchHtml = shBench.length
      ? shBench.map(u => `<span class="mem-chip${u.elite ? " elite" : ""}">${escHtml(u.name)}${u.elite ? "★" : ""}</span>`).join("")
      : '<span class="muted-note">空</span>';
    blocks.push(`<div class="mem-shadow-sec"><div>影子替补 (${shBench.length}/10)</div><div class="mem-chip-list">${benchHtml}</div></div>`);

    const bagHtml = shBag.length
      ? shBag.map(e => `<span class="mem-chip">${escHtml(e.name)}${e.elite ? "★" : ""}</span>`).join("")
      : '<span class="muted-note">空</span>';
    blocks.push(`<div class="mem-shadow-sec"><div>影子未穿装备包 (${shBag.length}/5)</div><div class="mem-chip-list">${bagHtml}</div></div>`);
    shBox.innerHTML = blocks.join("");
  }

  renderSupplies(mem);
  renderShotOverlay(mem);

  const editorEl = byId("memEditorCard");
  const activeEl = document.activeElement;
  const hasFocusInEditor = Boolean(
    editorEl && activeEl && editorEl.contains(activeEl) && /^(INPUT|SELECT|TEXTAREA)$/i.test(activeEl.tagName || "")
  );
  if (!memEditorLoadedOnce && !memEditorDirty && !hasFocusInEditor) {
    loadMemoryToEditor(false);
  }
}

function clearAiMemoryView(clearEditorAlso) {
  latestAiMemory = null;
  if (typeof renderDecision === "function") renderDecision(null, {});
  lastMemSig = "";
  const kR = byId("kpiRound"); if (kR) kR.textContent = "-";
  const kM = byId("kpiMoney"); if (kM) kM.textContent = "- 金 / - 本";
  const kS = byId("kpiSteps"); if (kS) kS.textContent = "0";
  const tag = byId("memUpdatedTag"); if (tag) tag.textContent = "等待本局扫描";
  const sum = byId("memSummaryBar");
  if (sum) sum.innerHTML = '<div class="mem-pill">状态 <b>已清空旧记忆，等待新一局实机识别…</b></div>';
  const shCap = byId("memShadowCap"); if (shCap) shCap.textContent = "人口上限 8";
  const shBox = byId("memShadowBox");
  if (shBox) shBox.innerHTML = '<span class="muted-note">暂无影子账本快照</span>';
  const ov = byId("shotOverlay");
  if (ov) ov.innerHTML = "";
  const predBox = byId("memPredictResult");
  if (predBox) { predBox.style.display = "none"; predBox.innerHTML = ""; }
  ["memShopGrid", "memEquipGrid", "memBenchGrid"].forEach(gid => {
    const gEl = byId(gid);
    if (gEl) gEl.innerHTML = "";
  });
  renderEmptySlotsPlaceholders();
  renderLiveBoardTwin(null);
  if (clearEditorAlso || !memEditorDirty) {
    ["edRound", "edMoney", "edLevel", "edHp", "edDeployCap", "edUpgradeCost", "edRefreshCost", "edFreeRefreshes", "edLayers", "edBenchInput", "edEquipInput", "edBoardName", "edBoardEquips"].forEach(id => {
      const el = byId(id);
      if (el) el.value = "";
    });
    ["edStrategyId", "edMapId"].forEach(id => {
      const el = byId(id);
      if (el) { el.value = ""; syncCustomSelect(el); }
    });
    const frz = byId("edFrozen"); if (frz) frz.checked = false;
    const elb = byId("edBoardElite"); if (elb) elb.checked = false;
    edBoardItems = [];
    edBenchSlots = Array.from({ length: 10 }, () => null);
    edEquipSlots = Array.from({ length: 5 }, () => null);
    for (let s = 0; s < 6; s++) {
      const nEl = byId(`edShop${s}Name`); if (nEl) nEl.value = "";
      const cEl = byId(`edShop${s}Cost`); if (cEl) cEl.value = "";
      const bEl = byId(`edShop${s}Bought`); if (bEl) bEl.checked = false;
    }
    edBoardTouched = false;
    edBenchTouched = false;
    edEquipTouched = false;
    edShopTouched = false;
    edFrozenTouched = false;
    edFrozenBaseline = null;
    edLayersTouched = false;
    edLayersBaseline = "";
    memEditorLoadedOnce = false;
    setMemEditorDirty(false);
    renderEdAllVisual();
  }
}
