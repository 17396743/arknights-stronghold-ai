// ── 控制台主引导：图标库、运行模式、元数据、设备扫描、启停、手动接管、日志与状态轮询 ──

const symbols = {
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  layers: "m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  settings: "M3 6h9m4 0h5M3 18h3m4 0h11M14 4a2 2 0 1 0 .1 0M8 16a2 2 0 1 0 .1 0",
  screen: "M3 4h18v13H3zM8 21h8m-4-4v4",
  right: "m9 5 7 7-7 7",
  up: "m5 15 7-7 7 7",
  close: "M6 6l12 12M6 18 18 6",
  scan: "M3 8V4h5m8 0h5v4m0 8v4h-5M8 20H3v-4m2-4h14",
  eye: "M2 12Q12-3 22 12 12 27 2 12M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
  step: "M5 4v16l12-8zM20 5v14",
  bolt: "M14 2 4 14h7l-1 8 10-13h-7z",
  play: "M6 4v16l14-8z",
  stop: "M5 5h14v14H5z",
  round: "M3 10a9 9 0 1 1 1 7M3 4v6h6M12 7v5l4 2",
  coin: "M3 12a9 9 0 1 0 18 0 9 9 0 0 0-18 0M12 8l4 4-4 4-4-4z",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  brain: "M5 5h14v14H5zM9 9h6v6H9zM9 5V2m6 3V2m4 7h3m-3 6h3m-7 4v3m-6-3v3m-4-7H2m3-6H2",
  map: "M3 5l6-2 6 3 6-2v15l-6 2-6-3-6 2zM9 3v15m6-12v15",
  camera: "M3 7h4l2-3h6l2 3h4v13H3zM8 13a4 4 0 1 0 8 0 4 4 0 1 0-8 0",
  pin: "M12 22Q5 14 5 9a7 7 0 1 1 14 0q0 5-7 13M9 9a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
  shop: "M2 4h3l3 12h11l3-9H6M9 20h1m7 0h1",
  box: "m3 7 9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5m-9 5v10M8 4l9 5",
  group: "M3 20v-2a5 5 0 0 1 5-5h3a5 5 0 0 1 5 5v2M6 7a3.5 3.5 0 1 0 7 0 3.5 3.5 0 1 0-7 0M17 4q6 3 0 6m0 4q5 1 4 6",
  shield: "M12 2 3 6v6q1 6 9 10 8-4 9-10V6zM8 12l3 3 5-6",
  spawn: "M12 3 2 20h20zM12 10v3m0 3v.3",
  sliders: "M4 21v-7m0-4V3m8 18v-9m0-4V3m8 18v-5m0-4V3M2 14h4m4-6h4m4 8h4",
  refresh: "M21 12a9 9 0 1 1-2.64-6.36L21 8m0-5v5h-5",
  info: "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20m0 9v5m0-8h.01",
};

function icon(name) {
  return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' + (symbols[name] || symbols.info) + '"/></svg>';
}

function hydrateIcons() {
  document.querySelectorAll("[data-icon]").forEach(el => {
    el.innerHTML = icon(el.dataset.icon);
  });
}

const modes = {
  check: ["开始自检", "仅截图识别，不操作游戏"],
  dry: ["开始演练", "模拟决策，不操作游戏"],
  single: ["启动单回合", "自动买牌和部署，由你确认就绪"],
  auto: ["启动托管", "自动买牌、部署和就绪，异常时自动恢复"],
};

function selectMode(mode) {
  if (!Object.hasOwn(modes, mode)) return;
  currentMode = mode;
  syncControls();
  document.querySelectorAll(".mode-opt").forEach(el => {
    el.classList.toggle("active", el.dataset.mode === mode);
  });
}

function syncControls() {
  const running = lastTaskStatus === "running";
  const stopping = lastTaskStatus === "stopping";
  const unavailable = document.body.classList.contains("alphaark-only") && !alphaArkMeta.available;
  const startBtn = byId("btnStart");
  const stopBtn = byId("btnStop");
  const topStop = byId("topStop");
  if (startBtn) startBtn.disabled = !connected || !metadataReady || running || stopping || Boolean(pendingTask) || unavailable;
  if (stopBtn) stopBtn.disabled = !running || pendingTask === "stop";
  if (topStop) {
    topStop.hidden = !running || activeMainTab === "main";
    topStop.disabled = stopBtn ? stopBtn.disabled : true;
  }
  const startLabel = byId("startLabel");
  if (startLabel) {
    startLabel.textContent = pendingTask === "start" ? "正在启动" : (running ? "任务运行中" : modes[currentMode][0]);
  }
  const modeHint = byId("modeHint");
  if (modeHint) {
    const autoRawHint = currentMode === "auto" && isOnnxPureModelMode()
      ? "按 ONNX 原始决策操作，保留合法性校验与安全暂停"
      : modes[currentMode][1];
    modeHint.textContent = !connected
      ? "等待本地服务连接"
      : !metadataReady
        ? "正在读取配置"
        : unavailable
          ? "引擎不可用，请检查压缩包是否完整解压"
          : running
            ? manualBadgeState(lastTaskStatus, lastTaskMode, { paused: manualPaused })[0]
            : (currentMode === "auto" && document.body.classList.contains("use-alphaark")
              ? "按模型指令操作，无法确认时暂停"
              : autoRawHint);
  }
  const qPause = byId("btnQuickPause");
  if (qPause) qPause.style.display = running && ["auto", "single"].includes(lastTaskMode) ? "" : "none";
  document.querySelectorAll(".mode-opt").forEach(el => {
    el.disabled = running || stopping || Boolean(pendingTask);
    const active = el.dataset.mode === (running ? lastTaskMode : currentMode);
    el.classList.toggle("active", active);
    el.setAttribute("aria-pressed", String(active));
  });
}

async function submitTask(kind, payload) {
  const start = kind === "start";
  const targetBtn = byId(start ? "btnStart" : "btnStop");
  if (pendingTask || !targetBtn || targetBtn.disabled) return;
  pendingTask = kind;
  statusEpoch++;
  syncControls();
  try {
    const res = await fetch(start ? targetBtn.dataset.endpoint : "/api/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(15000),
      body: start ? JSON.stringify(payload) : undefined,
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.message || data.error || "操作失败");
    if (start && payload.reset_memory) clearAiMemoryView(true);
    lastTaskStatus = start ? "running" : "stopping";
    if (start) lastTaskMode = payload.mode;
    showToast(data.message || (start ? "任务已启动" : "正在停止"));
  } catch (e) {
    if (e.name === "TimeoutError") {
      connected = false;
      showToast("任务请求超时，正在重新确认状态");
    } else {
      showToast("任务请求失败 · " + e.message);
    }
  } finally {
    pendingTask = "";
    statusEpoch++;
    syncControls();
    pollStatus();
  }
}

async function startTask() {
  let target;
  try {
    target = selectedDevice();
  } catch (e) {
    showToast(e.message);
    return;
  }
  const brainCfg = selectedBrainConfig();
  const alphaArkErr = validateAlphaArkStart(brainCfg);
  if (alphaArkErr) {
    showToast(alphaArkErr);
    return;
  }
  const payload = {
    mode: currentMode,
    ...target,
    ...brainCfg,
    strategy_id: byId("selStrategy").value,
    lock_strategy: isStrategyLockActive(),
    map_id: byId("selMap").value,
    avoid_covenants: [...avoidSet],
    prefer_hotkeys: byId("chkHotkeys").checked,
    auto_next: byId("chkAutoNext") ? byId("chkAutoNext").checked : true,
    reset_memory: byId("chkResetMemoryOnStart") ? byId("chkResetMemoryOnStart").checked : true,
    ui_scale: parseFloat(byId("selScale").value || "1.0"),
    info_source: (byId("selInfoSource") && byId("selInfoSource").value) || "auto",
  };
  await submitTask("start", payload);
}

async function stopTask() {
  await submitTask("stop");
}

async function captureFrame() {
  const btn = byId("btnCapture");
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  try {
    const res = await fetch("/api/capture-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...selectedDevice(),
        play_mode: brainZone === "coop" ? "coop" : "solo",
      }),
    });
    const data = await res.json();
    showToast(data.message || "正在抓取实机画面…");
    if (res.ok && data.ok) {
      if (memPanelCollapsed) toggleMemoryPanel();
      setLiveViewMode("shot");
    }
    pollStatus();
  } catch (e) {
    showToast("抓屏请求失败 · " + e.message);
  } finally {
    btn.disabled = false;
  }
}

async function resetMemoryNow() {
  try {
    const res = await fetch("/api/reset-memory", { method: "POST" });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      showToast(`重置记忆失败：${data.message || res.status}`);
      return;
    }
    clearAiMemoryView(true);
    showToast("已清空上次 AI 记忆与手动覆盖（预设阵容不受影响）");
    pollStatus();
  } catch (_e) {
    showToast("重置记忆请求失败，请检查本地控制台服务");
  }
}

async function clearLogs() {
  try {
    const result = await fetch("/api/clear-logs", { method: "POST" });
    if (!result.ok) throw new Error();
    statusEpoch++;
    byId("terminal").replaceChildren();
    pollStatus();
  } catch (_e) {
    showToast("清屏失败，请检查本地服务");
  }
}

async function cleanCache() {
  const btn = byId("btnCleanCache");
  if (btn) btn.disabled = true;
  try {
    const res = await fetch("/api/clean-cache", { method: "POST" });
    const data = await res.json();
    const rem = Number(data.remaining_mb || 0);
    const txt = byId("cacheSizeTxt");
    if (txt) txt.textContent = `${rem.toFixed(1)}\u00a0MB`;
    showToast(data.message || "缓存清理完成（预设阵容已保留）");
    pollStatus();
  } catch (_e) {
    showToast("清理缓存请求失败");
  } finally {
    if (btn) btn.disabled = false;
  }
}

// ── 元数据加载与热切地图 ──
async function loadMeta() {
  const res = await fetch("/api/meta");
  if (!res.ok) throw new Error(String(res.status));
  const data = await res.json();

  allStrategies = Array.isArray(data.strategies) ? data.strategies : [];
  rulePrefMap = data.rule_preferences || {};
  allMaps = Array.isArray(data.maps) ? data.maps : [];
  mapById = new Map(allMaps.map(m => [m.id, m]));
  mapCameras = data.map_cameras || {};
  covThresholds = data.cov_thresholds || {};
  coreCovenants = Array.isArray(data.core_covenants) && data.core_covenants.length
    ? data.core_covenants
    : ["炎", "维多利亚", "莱塔尼亚", "卡西米尔", "乌萨斯", "萨尔贡", "谢拉格", "阿戈尔", "叙拉古", "伊比利亚"];
  allCovenants = Array.isArray(data.all_covenants) && data.all_covenants.length
    ? data.all_covenants
    : [...DEFAULT_ALL_COVENANTS];
  allOperators = Array.isArray(data.operators) ? data.operators : [];
  opByName = new Map(allOperators.map(o => [o.name, o]));
  allEquipments = Array.isArray(data.equipments) ? data.equipments : [];
  equipByName = new Map(allEquipments.map(e => [e.name, e]));

  const edOpCnt = byId("edOpCntTag");
  if (edOpCnt) edOpCnt.textContent = String(allOperators.length);
  const edEqCnt = byId("edEqCntTag");
  if (edEqCnt) edEqCnt.textContent = String(allEquipments.length);

  if (!metaAvoidInitialized && Array.isArray(data.default_avoid)) {
    avoidSet = new Set(data.default_avoid);
    metaAvoidInitialized = true;
  }

  const selMap = byId("selMap");
  if (selMap) {
    const oldMap = selMap.value;
    selMap.innerHTML = '<option value="">自动识别</option>';
    allMaps.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.id} ${m.name}`;
      selMap.appendChild(opt);
    });
    if (oldMap) selMap.value = oldMap;
    syncCustomSelect(selMap);
  }

  const selPresetMap = byId("selPresetMap");
  if (selPresetMap) {
    const oldPm = selPresetMap.value || presetDraft.map_id || "m01";
    selPresetMap.innerHTML = "";
    allMaps.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.id} ${m.name}`;
      selPresetMap.appendChild(opt);
    });
    if (mapById.has(oldPm)) selPresetMap.value = oldPm;
    syncCustomSelect(selPresetMap);
  }

  const edStrat = byId("edStrategyId");
  if (edStrat) {
    const oldEdS = edStrat.value;
    edStrat.innerHTML = '<option value="">保持当前/不修改</option>';
    allStrategies.forEach(s => {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.name;
      edStrat.appendChild(opt);
    });
    if (oldEdS) edStrat.value = oldEdS;
    syncCustomSelect(edStrat);
  }

  const edMap = byId("edMapId");
  if (edMap) {
    const oldEdM = edMap.value;
    edMap.innerHTML = '<option value="">保持当前/不修改</option>';
    allMaps.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.id} ${m.name}`;
      edMap.appendChild(opt);
    });
    if (oldEdM) edMap.value = oldEdM;
    syncCustomSelect(edMap);
  }

  renderAvoidChips(coreCovenants);

  const selRuleFocus = byId("selRuleFocus");
  if (selRuleFocus) {
    const oldFocus = selRuleFocus.value;
    selRuleFocus.innerHTML = '<option value="">通才全自动</option>';
    coreCovenants.forEach(name => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = `专精 · ${name}`;
      selRuleFocus.appendChild(opt);
    });
    if (oldFocus) selRuleFocus.value = oldFocus;
    syncCustomSelect(selRuleFocus);
  }

  availableModels = data.models || [];
  coopModels = data.coop_models || availableModels;
  if (data.default_coop_fallbacks && typeof data.default_coop_fallbacks === "object") {
    defaultCoopFallbacks = { ...DEFAULT_COOP_FALLBACKS, ...data.default_coop_fallbacks };
  }
  const aa = (data.alphaark && typeof data.alphaark === "object") ? data.alphaark : {};
  document.body.classList.toggle("alphaark-only", Boolean(aa.exclusive));
  alphaArkMeta = {
    id: String(aa.id || ALPHAARK_MODEL_ID),
    display_name: String(aa.display_name || ALPHAARK_DISPLAY_NAME),
    available: Boolean(aa.available),
    error: String(aa.error || ""),
    bloodwolf_available: Boolean(aa.bloodwolf_available),
    bloodwolf_error: String(aa.bloodwolf_error || ""),
    portable_default: Boolean(aa.portable_default),
    economy_version: String(aa.economy_version || "v0.3.2"),
    placement_version: String(aa.placement_version || "v0.2.0"),
    preferred_strategy_id: String(aa.preferred_strategy_id || "band_bonus"),
    preferred_strategy_label: String(aa.preferred_strategy_label || "二重奏(复奏)"),
  };

  const selModel = byId("selModel");
  const oldModel = selModel ? selModel.value : "";
  if (brainZone === "coop" && isValidCoopModelId(oldModel)) {
    lastCoopModelId = oldModel;
  } else if (isValidSoloModelId(oldModel)) {
    lastSoloModelId = oldModel;
  }
  const selBrainEl = byId("selBrain");
  if (
    !initialModelSelectionApplied &&
    !userExplicitModelSelection &&
    !oldModel &&
    !lastSoloModelId &&
    !lastCoopModelId &&
    brainZone === "solo" &&
    (!selBrainEl || selBrainEl.value === "onnx") &&
    alphaArkMeta.available &&
    alphaArkMeta.portable_default &&
    isValidSoloModelId(ALPHAARK_MODEL_ID)
  ) {
    lastSoloModelId = ALPHAARK_MODEL_ID;
  }
  initialModelSelectionApplied = true;
  setBrainZone(brainZone, brainZone === "coop" ? lastCoopModelId : lastSoloModelId, { fromSync: true, skipSave: true });
  renderCoopModels();

  if (data.presets_state) {
    applyPresetsState(data.presets_state, presetDraftLoaded);
  } else {
    renderPresetAll();
  }
  renderEmptySlotsPlaceholders();
  renderLiveBoardTwin(latestAiMemory);
  if (latestAiMemory) renderSupplies(latestAiMemory);
  renderEdAllVisual();
}

async function loadConfiguration() {
  try {
    await loadMeta();
    metadataReady = true;
    if (pendingStatusConfig && typeof syncCoopConfigFromStatus === "function") {
      const pending = pendingStatusConfig;
      pendingStatusConfig = null;
      syncCoopConfigFromStatus(pending.cfg, pending.isRunning);
    }
  } catch (_e) {
    showToast("读取配置失败，正在重试");
    setTimeout(loadConfiguration, 4000);
  }
  syncControls();
}

function selectedDevice() {
  const device = byId("selDevice").value;
  if (device === "ldplayer9") {
    const choice = byId("deviceList").querySelector('.adb-instance[aria-pressed="true"]');
    if (!choice?.value) throw Error("请在「设备连接」中扫描并选择雷电 9 实例");
    return { device, adb_address: choice.value, ld_touch: byId("selLdTouch").value };
  }
  return device === "adb-generic" ? { device, adb_address: byId("adbAddress").value.trim() } : { device };
}

async function scanDevices() {
  const sequence = ++scanSequence;
  const device = byId("selDevice").value;
  const generic = device === "adb-generic";
  const ld = device === "ldplayer9";
  byId("genericAdbField").hidden = !generic;
  byId("ldTouchField").hidden = !ld;
  if (!ld) {
    lastLdAddress = "";
    byId("selLdTouch").value = "auto";
    syncCustomSelect(byId("selLdTouch"));
  }
  const address = byId("adbAddress");
  address.oninput = null;
  const box = byId("deviceList");
  const sum = byId("deviceSummaryTxt");

  function summary(text, ok) {
    byId("deviceDetails").textContent = sum.textContent = text;
    sum.style.color = ok ? "var(--ok)" : "var(--amber)";
  }

  box.textContent = "正在扫描设备…";
  summary("扫描中…", false);
  try {
    const res = await fetch(generic || ld ? "/api/devices?device=" + device : "/api/devices");
    const d = await res.json();
    if (sequence !== scanSequence) return;
    if (!res.ok || d.ok === false) throw Error("scan failed");
    const adbs = d.adb || [];
    const wins = d.win32 || [];
    const total = adbs.length + wins.length;
    summary(total ? `已发现 ${total} 台` : "未检测到", total > 0);
    if (generic || ld) {
      box.replaceChildren();
      if (!adbs.length) box.textContent = d.message || (ld ? "未发现雷电 9 实例" : "未发现在线的本机模拟器");
      if (ld && !lastLdAddress && adbs.length === 1) lastLdAddress = adbs[0].detail;

      function syncChoice() {
        const selected = ld ? lastLdAddress : address.value.trim();
        for (const button of box.querySelectorAll(".adb-instance")) {
          button.setAttribute("aria-pressed", String(button.value === selected));
        }
        if (ld && adbs.length) {
          const found = adbs.some(x => x.detail === selected);
          const prompt = selected ? "原实例离线，请重选" : "请选择雷电实例";
          summary(found ? "雷电 9 · " + selected : prompt, found);
        }
      }

      for (const x of adbs) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "btn btn-xs adb-instance";
        button.textContent = x.name + " · " + x.detail;
        button.value = x.detail;
        button.onclick = () => {
          if (ld) lastLdAddress = x.detail;
          else address.value = x.detail;
          syncChoice();
        };
        box.appendChild(button);
      }
      if (generic) address.oninput = syncChoice;
      syncChoice();
    } else {
      const lines = [];
      adbs.forEach(x => lines.push(`<div class="device-item"><span class="device-badge">ADB</span>${escHtml(x.name)} (${escHtml(x.detail)})</div>`));
      wins.forEach(x => lines.push(`<div class="device-item"><span class="device-badge">PC</span>${escHtml(x.name)}</div>`));
      box.innerHTML = lines.length
        ? lines.join("")
        : '<span class="device-empty-warn">未检测到运行中的模拟器或《明日方舟》PC 窗口</span>';
    }
  } catch (_e) {
    if (sequence !== scanSequence) return;
    box.innerHTML = '<span class="device-empty-err">扫描设备失败，请确认后台服务仍在运行</span>';
    summary("扫描失败", false);
  }
}

async function onSelMapChange() {
  const selMap = byId("selMap");
  const mid = String((selMap && selMap.value) || "").trim();
  const edMap = byId("edMapId");
  if (edMap && !memEditorDirty) {
    edMap.value = mid;
    syncCustomSelect(edMap);
  }
  renderLiveBoardTwin(latestAiMemory);
  if (lastTaskStatus === "running") {
    try {
      const body = mid ? { match: { map_id: mid } } : { unlock: ["map_id"] };
      const res = await fetch("/api/ai-memory", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (res.ok && data.ok) {
        if (data.ai_memory) {
          lastMemSig = data.ai_memory.ts !== undefined && data.ai_memory.ts !== null
            ? String(data.ai_memory.ts)
            : JSON.stringify(data.ai_memory);
          renderAiMemory(data.ai_memory);
        }
        const mapObj = allMaps.find(m => m.id === mid);
        const mapTxt = mapObj ? `${mapObj.id} ${mapObj.name}` : mid;
        showToast(mid ? `已实时同步本局地图：${mapTxt}` : "已解锁地图覆盖，恢复自动识图");
        pollStatus();
      } else {
        showToast(`地图同步失败：${data.error || res.status}`);
      }
    } catch (_e) {
      showToast("地图实时同步请求失败");
    }
  } else if (mid) {
    const mapObj = allMaps.find(m => m.id === mid);
    showToast(`下次启动使用地图 ${mapObj ? `${mapObj.id} ${mapObj.name}` : mid}`);
  }
}

// ── 设置弹窗、人工接管与日志流 ──
function openSettingsPanel(id) {
  byId("settingsDialog").showModal();
  if (id) {
    const sec = byId(id);
    if (sec) {
      sec.open = true;
      const sum = sec.querySelector("summary");
      if (sum) sum.focus();
    }
  }
}

function openEquipPanel() {
  switchDockTab("manual");
  const btn = byId("btnAimEquip");
  if (btn) btn.focus({ preventScroll: true });
}

function manualBadgeState(status, mode, mc) {
  if (status === "stopping") return ["停止中…", "var(--amber)"];
  if (status !== "running") return ["待命中", "var(--ink-dim)"];
  if (mode === "check") return ["画面自检中", "var(--ink-dim)"];
  if (mode === "dry") return ["演练预览中", "var(--ink-dim)"];
  if (mc.paused) return ["人工接管暂停中", "var(--amber)"];
  if (mc.pause_before_ready) return ["摆完暂停等纠正", "var(--accent)"];
  if (mode === "single") return ["单回合辅助中", "var(--ok)"];
  if (mode === "auto") return [mc.force_continue ? "强制继续托管中" : "自动托管中", "var(--ok)"];
  return ["运行中", "var(--ink-dim)"];
}

function applyManualState(mc) {
  if (!mc) return;
  manualPaused = Boolean(mc.paused);
  const btn = byId("btnPauseToggle");
  const qBtn = byId("btnQuickPause");
  const badge = byId("manualBadge");
  if (btn) {
    btn.textContent = manualPaused ? "纠正完毕 · 交还 AI" : "暂停接管（我来手操）";
    btn.className = manualPaused ? "btn btn-ok" : "btn btn-warn";
  }
  if (qBtn) {
    qBtn.textContent = manualPaused ? "交还 AI" : "暂停接管";
    qBtn.className = manualPaused ? "btn btn-xs btn-ok" : "btn btn-xs btn-warn";
  }
  if (badge) {
    const [label, color] = manualBadgeState(lastTaskStatus, lastTaskMode, mc);
    badge.textContent = label;
    badge.style.color = color;
  }
  const setC = (id, val) => { const el = byId(id); if (el) el.checked = val; };
  setC("chkPauseBeforeReady", Boolean(mc.pause_before_ready));
  setC("chkForceContinue", Boolean(mc.force_continue));
  setC("chkAutoEquip", mc.auto_equip !== false);
  setC("chkAutoPickReward", mc.auto_pick_reward !== false);
  setC("chkAutoPickStrategy", mc.auto_pick_strategy !== false);
  setC("chkClickInspect", mc.click_inspect_uncertain !== false);
  setC("chkBoardVerifyHighRisk", mc.board_verify_mode === "high_risk");
  const inp = byId("inpEquipPriority");
  if (inp && document.activeElement !== inp && !equipPrioritySynced) {
    inp.value = (mc.equip_priority_ops || []).join(", ");
    equipPrioritySynced = true;
  }
}

async function updateManualSetting(patch) {
  try {
    const res = await fetch("/api/manual/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    const data = await res.json();
    applyManualState(data.manual);
    showToast(data.message || "已更新手动纠正配置");
  } catch (_e) {
    showToast("更新手动纠正配置失败");
  }
}

function toggleManualPause() {
  updateManualSetting({ paused: !manualPaused });
}

function saveEquipPriority() {
  const inp = byId("inpEquipPriority");
  equipPrioritySynced = false;
  updateManualSetting({ equip_priority_ops: inp ? inp.value : "" });
}

async function sendManualCmd(cmd, extra = {}) {
  try {
    const res = await fetch("/api/manual/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cmd, ...extra }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || data.message || "指令被拒绝");
    showToast(data.message || "已下发手动纠正指令");
    pollStatus();
  } catch (e) {
    showToast("下发指令失败 · " + e.message);
  }
}

function toggleAimEquip() {
  aimEquipMode = !aimEquipMode;
  const box = byId("shotBox");
  const btn = byId("btnAimEquip");
  if (box) box.classList.toggle("aim-mode", aimEquipMode);
  if (btn) {
    btn.textContent = aimEquipMode ? "点格穿装中（点干员即拖装）" : "开启点格穿装";
    btn.className = aimEquipMode ? "btn btn-xs btn-sync" : "btn btn-xs";
  }
  renderLiveBoardTwin(latestAiMemory);
  if (aimEquipMode) {
    const vp = byId("stageViewport");
    if (vp) vp.scrollIntoView({ block: "center" });
  }
  showToast(aimEquipMode ? "已开启点格穿装：直接点击沙盘或原图中的干员格位即可拖装" : "已关闭点格穿装");
}

function onShotBoxClick(ev) {
  if (!aimEquipMode) return;
  const geom = getRenderedImageBox();
  if (!geom) {
    showToast("暂无实机画面，请先点击「抓一帧」或切回战术沙盘点格穿装");
    return;
  }
  const { box, baseX, baseY, boxRect, renderW, renderH } = geom;
  const nx = (ev.clientX - boxRect.left - baseX) / renderW;
  const ny = (ev.clientY - boxRect.top - baseY) / renderH;
  if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;

  const dot = document.createElement("div");
  dot.className = "aim-dot";
  dot.style.left = `${ev.clientX - boxRect.left}px`;
  dot.style.top = `${ev.clientY - boxRect.top}px`;
  box.appendChild(dot);
  setTimeout(() => dot.remove(), 800);

  const eqSlot = parseInt((byId("selEquipSlot") || {}).value || "4", 10);
  sendManualCmd("manual_equip", { eq_slot: eqSlot, norm_x: nx, norm_y: ny });
}

function appendLogs(logs) {
  if (!logs || !logs.length) return;
  const term = byId("terminal");
  if (!term) return;
  const nearBottom = term.scrollHeight - term.scrollTop - term.clientHeight < 60;
  const frag = document.createDocumentFragment();
  logs.forEach(item => {
    const div = document.createElement("div");
    div.className = `log-line lvl-${item.level || "info"}`;
    const t = document.createElement("span");
    t.className = "log-time";
    t.textContent = `[${item.time}]`;
    div.appendChild(t);
    div.appendChild(document.createTextNode(item.text));
    frag.appendChild(div);
  });
  term.appendChild(frag);
  while (term.childElementCount > 800) term.removeChild(term.firstElementChild);
  if (nearBottom) term.scrollTop = term.scrollHeight;
}

function renderDecision(mem, metrics) {
  const preview = mem?.preview;
  const info = byId("previewInfo");
  if (info) {
    info.hidden = !preview;
    if (preview) {
      const funds = preview.money_after_refresh ?? preview.money;
      const placement = preview.placement_note ? preview.placement_note + "  ·  " : "";
      info.textContent = "演练预览 · " + placement + ((preview.actions || []).join(" → ") || "未执行动作")
        + "  ·  预计余 " + funds + " 金  ·  " + preview.reason + "  ·  未操作游戏";
    }
  }
  const d = preview ? preview.decision : mem?.decision;
  const valid = d?.label && !mem?.ocr?.unrecognized_check && (!mem.ocr?.round || d.round === Number(mem.ocr.round));
  const note = valid ? d.label + " · " + d.reason : "暂无本回合决策记录";
  const noteEl = byId("decisionNote");
  if (noteEl) noteEl.textContent = note;
  const display = byId("kpiAction");
  if (display) {
    display.textContent = valid ? (preview ? "模拟 · " : "") + d.label : (metrics.last_action || "等待启动");
    display.title = valid ? note : display.textContent;
  }
}

// ── 轻量状态轮询（默认沙盘模式仅同步 KB 级 JSON） ──
async function pollStatus() {
  if (pollingInFlight || pendingTask) return;
  const epoch = statusEpoch;
  pollingInFlight = true;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const res = await fetch("/api/status?since=" + lastSeq, { signal: controller.signal, cache: "no-store" });
    if (!res.ok) throw new Error(String(res.status));
    const d = await res.json();
    if (epoch !== statusEpoch) return;
    const restarted = (logSession && d.log_session && d.log_session !== logSession)
      || (Number.isFinite(d.last_seq) && d.last_seq < lastSeq);
    logSession = d.log_session || null;
    if (restarted) {
      lastSeq = 0;
      if (d.last_seq && (!d.logs?.length || d.logs[0].seq > 1)) {
        const replay = await fetch("/api/status?since=0", { signal: controller.signal, cache: "no-store" });
        if (!replay.ok) throw new Error(String(replay.status));
        Object.assign(d, await replay.json());
        logSession = d.log_session || null;
      }
    }
    if (epoch !== statusEpoch) return;
    connected = true;
    if (restarted) byId("terminal").replaceChildren();
    const freshLogs = (d.logs || []).filter(item => (item.seq || 0) > lastSeq);
    lastSeq = d.last_seq ?? freshLogs.at(-1)?.seq ?? lastSeq;
    appendLogs(freshLogs);

    lastTaskStatus = String(d.status || "idle");
    lastTaskMode = String(d.config?.mode || "");
    const running = d.status === "running";
    const stopping = d.status === "stopping";
    if (d.config && typeof syncCoopConfigFromStatus === "function") {
      syncCoopConfigFromStatus(d.config, running || stopping);
    }
    const dot = byId("statusDot");
    if (dot) dot.className = "dot" + (running ? " running" : (stopping ? " stopping" : ""));
    const stTxt = byId("statusText");
    if (stTxt) stTxt.textContent = running ? "运行中" : (stopping ? "停止中…" : "待命中");
    const cacheEl = byId("cacheSizeTxt");
    if (cacheEl && d.cache_mb !== undefined && d.cache_mb !== null) {
      cacheEl.textContent = `${Number(d.cache_mb).toFixed(1)}\u00a0MB`;
    }

    if (d.active_preset !== undefined) {
      const changed = JSON.stringify(activePresetLive) !== JSON.stringify(d.active_preset);
      activePresetLive = d.active_preset || null;
      if (d.preset_summary) {
        presetsState.enabled = Boolean(d.preset_summary.enabled);
        presetsState.active_id = d.preset_summary.active_id || "";
      }
      if (changed) {
        if (activePresetLive) {
          const others = presetsState.presets.filter(p => p.id !== activePresetLive.id);
          presetsState.presets = [...others, activePresetLive];
        }
        syncPresetStatusBadges();
        renderLiveBoardTwin(latestAiMemory);
        if (latestAiMemory) renderSupplies(latestAiMemory);
      }
    }

    const m = d.metrics || {};
    const stepsEl = byId("kpiSteps");
    if (stepsEl) stepsEl.textContent = String(m.steps || 0);

    if (d.manual) applyManualState(d.manual);

    if (d.ai_memory && !d.ai_memory.empty) {
      const sig = (d.ai_memory.ts !== undefined && d.ai_memory.ts !== null)
        ? String(d.ai_memory.ts)
        : JSON.stringify([d.ai_memory.updated_at, d.ai_memory.phase, d.ai_memory.ocr, d.ai_memory.board, d.ai_memory.shop]);
      if (sig !== lastMemSig) {
        lastMemSig = sig;
        renderAiMemory(d.ai_memory);
      }
    } else if (latestAiMemory !== null) {
      clearAiMemoryView(false);
    }

    renderLiveCounters(d.ai_memory?.ocr, m);
    renderDecision(d.ai_memory, m);
    syncControls();
    if (d.screenshot_ts) {
      latestAvailableShotTs = d.screenshot_ts;
      const autoStream = Boolean((byId("chkShotAutoStream") || {}).checked !== false);
      if (lastShotTs === 0) {
        fetchScreenshotFrame(d.screenshot_ts, d.screenshot_time || "", false);
      } else if (liveViewMode === "shot" && autoStream && d.screenshot_ts !== lastShotTs) {
        fetchScreenshotFrame(d.screenshot_ts, d.screenshot_time || "", true);
      }
    }
  } catch (e) {
    if (epoch === statusEpoch) {
      connected = false;
      const dot = byId("statusDot");
      const stTxt = byId("statusText");
      if (dot) dot.className = "dot offline";
      if (stTxt) stTxt.textContent = "服务断开";
      syncControls();
      console.warn("更新作战台状态失败", e);
    }
  } finally {
    clearTimeout(timeout);
    pollingInFlight = false;
    if (epoch !== statusEpoch) pollStatus();
  }
}

// ── 全局事件与启动引导 ──
window.addEventListener("resize", () => {
  renderShotOverlay(latestAiMemory);
  const roiDlg = byId("roiEditorDialog");
  if (roiDlg && roiDlg.open) _updateRoiStageAspect();
});

const quickOpInput = byId("quickOperator");
if (quickOpInput) {
  quickOpInput.addEventListener("input", ev => {
    const query = ev.target.value.trim().toLowerCase();
    const results = byId("quickMatches");
    if (!results) return;
    results.replaceChildren();
    if (!query) return;
    const matches = allOperators.filter(op =>
      [op.name, ...(op.core_covenants || [])].some(x => x.toLowerCase().includes(query))
    ).slice(0, 8);
    if (!matches.length) results.textContent = "未找到干员";
    for (const op of matches) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "btn btn-sm";
      button.textContent = "+ " + op.name;
      button.onclick = () => {
        if (!presetDraft.reserve_ops.includes(op.name)) toggleReserveOp(op.name);
        if (!presetDraft.reserve_ops.includes(op.name)) return;
        if (presetBrushOp !== op.name || presetBrushSource !== "reserve") setPresetBrush(op.name, "reserve");
        quickOpInput.value = "";
        results.replaceChildren();
      };
      results.appendChild(button);
    }
  });
}

hydrateIcons();
enhanceAllSelects();
initMainTabs();
initMemEditor();
if (typeof loadCoopUiPrefs === "function") loadCoopUiPrefs();
syncDecisionModeUI();
renderEmptySlotsPlaceholders();
selectMode("check");
loadConfiguration();
scanDevices();
pollStatus();
setInterval(() => {
  if (!document.hidden) pollStatus();
}, 800);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) pollStatus();
});
