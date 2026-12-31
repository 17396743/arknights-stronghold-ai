// ── 控制台主引导：图标库、运行模式、元数据、设备扫描、启停、手动接管、日志与状态轮询 ──

const symbols = {
  medal: "M5 3h5l2 5 2-5h5l-4 7M5 3l4 7m3-1a6 6 0 1 0 0 12 6 6 0 1 0 0-12m0 4v4m-2-2h4",
  terminal: "m4 6 6 6-6 6m9 0h7",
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
  overlay: "M3 5h18v12H3zM7 20h10M9 9h6v4H9z",
  radar: "M12 12m-8 0a8 8 0 1 0 16 0a8 8 0 1 0-16 0M12 12m-3 0a3 3 0 1 0 6 0a3 3 0 1 0-6 0M12 2v3",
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
  advisor: ["开始手操监听", "旁路实时预测与 Top-3 建议，零触控"],
};

function selectMode(mode) {
  if (!Object.hasOwn(modes, mode)) return;
  currentMode = mode;
  syncControls();
  document.querySelectorAll(".mode-opt").forEach(el => {
    el.classList.toggle("active", el.dataset.mode === mode);
  });
}

// 开局前保存表单，托管中把变更交给当前任务。轮询及旧窗口不能覆盖刚提交的值。
let matchLoop = null;
let savingLoop = false;

function displayMatchLoop(cfg) {
  matchLoop = cfg?.loop_id ? cfg : null;
  if (typeof cfg?.auto_next !== "boolean") return;
  byId("chkAutoNext").checked = cfg.auto_next;
  const farm = byId("chkFarmBadges");
  if (farm) farm.checked = cfg.farm_badges === true;
}

async function changeMatchLoop(key, checked) {
  const previous = matchLoop;
  if (!previous || savingLoop || pendingTask || lastTaskMode !== "auto") return;
  savingLoop = true;
  statusEpoch++;
  syncControls();
  try {
    const res = await fetch("/api/match-loop", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({loop_id: previous.loop_id, [key]: checked}),
      signal: AbortSignal.timeout(8000),
    });
    const data = await res.json();
    if (!res.ok || !data.ok || data.config?.loop_id !== previous.loop_id) {
      throw new Error(data.message || data.error || "任务已变化");
    }
    displayMatchLoop(data.config);
    if (key === "farm_badges" && checked) byId("chkAutoPickStrategy").checked = true;
    launchSaved = "";
    showToast(data.message);
  } catch (error) {
    displayMatchLoop(previous);
    showToast("正在核对连打设置 · " + error.message);
  } finally {
    savingLoop = false;
    syncControls();
    pollStatus();
  }
}

function onAutoNextChange() {
  const checked = byId("chkAutoNext").checked;
  if (lastTaskStatus === "running") return changeMatchLoop("auto_next", checked);
  if (!checked) byId("chkFarmBadges").checked = false;
  syncControls();
}

async function onFarmBadgesChange() {
  const farm = byId("chkFarmBadges");
  if (!farm) return;
  if (lastTaskStatus === "running") return changeMatchLoop("farm_badges", farm.checked);
  if (farm.checked) {
    byId("chkAutoNext").checked = true;
    if (!byId("chkAutoPickStrategy").checked) {
      await updateManualSetting({auto_pick_strategy: true});
      if (!byId("chkAutoPickStrategy").checked) {
        farm.checked = false;
        showToast("请先打开自动识图选策");
      }
    }
  }
  syncControls();
}

// A modal makes the background inert. Keep the same controls, pending state and handlers.
const controlDialogs = [byId("settingsDialog"), byId("utilityDock")];
for (const dialog of controlDialogs) dialog.addEventListener("toggle", syncControls);

function placeTaskControls(running) {
  const dialog = running && controlDialogs.find(d => d.open);
  const anchor = !dialog ? byId("openProgramUpdates")
    : dialog.id === "settingsDialog" ? byId("settingsBuildInfo")
    : dialog.querySelector(".sub-dock-bar .icon-btn");
  const controls = byId("taskControls");
  if (controls.nextElementSibling !== anchor) anchor.before(controls);
  return Boolean(dialog);
}

function syncControls() {
  const running = lastTaskStatus === "running";
  const stopping = lastTaskStatus === "stopping";
  renderTaskModel();
  window.ReadyReview?.refreshScope();
  const modelIssue = launchModelIssue();
  const modelWarning = byId("modelSelectionIssue");
  if (modelWarning && modelWarning.textContent !== modelIssue) {
    modelWarning.textContent = modelIssue;
    modelWarning.hidden = !modelIssue;
  }
  const unavailable = document.body.classList.contains("alphaark-only") && !alphaArkMeta.available;
  const startBtn = byId("btnStart");
  const stopBtn = byId("btnStop");
  const topStop = byId("topStop");
  const inDialog = placeTaskControls(running);
  const channelIssue = startIssue();
  if (startBtn) {
    startBtn.disabled = !connected || !metadataReady || running || stopping || Boolean(pendingTask)
      || unavailable || Boolean(channelIssue);
    startBtn.title = running || stopping ? "" : channelIssue;
  }
  if (stopBtn) stopBtn.disabled = !running || pendingTask === "stop";
  if (topStop) {
    const expanded = matchMedia("(max-width: 860px)").matches && byId("toggleSetup").getAttribute("aria-expanded") === "true";
    topStop.hidden = !running || (!inDialog && activeMainTab === "main" && !expanded);
    topStop.disabled = stopBtn ? stopBtn.disabled : true;
  }
  const startLabel = byId("startLabel");
  if (startLabel) {
    startLabel.textContent = pendingTask === "start" ? "正在启动" : (running ? "任务运行中" : modes[currentMode][0]);
  }
  const modeHint = byId("modeHint");
  const forceContinue = byId("chkForceContinue")?.checked;
  const [manualLabel, color] = manualBadgeState(lastTaskStatus, lastTaskMode, {
    paused: manualPaused,
    pause_confirmed: manualPauseConfirmed,
    control_unavailable: manualControlUnavailable,
    pause_before_ready: byId("chkPauseBeforeReady")?.checked,
    force_continue: forceContinue,
  });
  const state = byId("taskControlState");
  if (inDialog && state.textContent !== manualLabel) state.textContent = manualLabel;
  const badge = byId("manualBadge");
  if (badge) {
    badge.textContent = manualLabel;
    badge.style.color = color;
  }
  if (modeHint) {
    const autoModel = isOnnxPureModelMode() || document.body.classList.contains("use-alphaark");
    const idleHint = currentMode === "auto" && byId("chkPauseBeforeReady").checked
      ? "每回合摆完暂停，等你确认就绪"
      : currentMode === "auto" && autoModel
        ? (forceContinue ? "遇障自动复核，跳过存疑操作，不自动暂停" : "按模型指令操作，无法确认时暂停")
        : modes[currentMode][1];
    modeHint.textContent = !connected
      ? "等待本地服务连接"
      : !metadataReady
        ? "正在读取配置"
        : unavailable
          ? "引擎不可用，请检查压缩包是否完整解压"
          : running ? manualLabel : channelIssue || idleHint;
  }
  const repeat = byId("chkAutoNext");
  const mode = running ? lastTaskMode : currentMode;
  repeat.disabled = stopping || savingLoop || Boolean(pendingTask)
    || (running && (!connected || !metadataReady || mode !== "auto" || !matchLoop));
  const farm = byId("chkFarmBadges");
  const model = running ? matchLoop?.model_path : currentOpeningModel();
  const paired = Boolean(fixedOpenings[model]);
  if (farm) {
    const locked = running ? Boolean(matchLoop?.lock_strategy) : !stopping && isStrategyLockActive();
    if (locked || paired) farm.checked = false;
    farm.disabled = repeat.disabled || locked || paired || mode !== "auto";
    const farmHint = byId("badgeFarmHint");
    if (farmHint) {
      farmHint.textContent = paired ? "专属搭配不轮换策略" : locked ? "请先取消手选锁定" :
        mode !== "auto" ? "自动托管时生效" :
        farm.checked && !byId("chkAutoPickStrategy").checked ? "自动选策已关闭" :
        running && !farm.checked ? "已关闭" : "彩标跳过，金标继续";
    }
  }
  const repeatHint = byId("repeatHint");
  const coop = (running ? activeTaskConfig?.play_mode : brainZone) === "coop";
  repeatHint.textContent = mode !== "auto" ? "自动托管时生效" :
    savingLoop ? "正在更新…" : !repeat.checked ? "结算后停止" : (farm && farm.checked) ? "刷满彩标后换策略" :
    coop ? "自动搜寻队友" : paired ? "每局重新核对搭配" : "优先沿用上局策略";
  repeatHint.title = repeat.title = (coop
    ? "开启后从联合模拟大厅自动搜寻队友，沿用当前难度和搜寻方式。"
    : paired ? "每局重新核对主盟约和指挥官，临时换模只影响当局。"
    : "自动选策优先沿用上局实选。手选和锁定策略优先。")
    + "关闭时同时关闭刷角标，打完本局停在战报页。";
  byId("setupSummary").textContent = (coop ? "联机" : "单人") + " · "
    + ([...document.querySelectorAll(".mode-opt")].find(el => el.dataset.mode === mode)?.querySelector("b")?.textContent || "选择模式");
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
    if (start) {
      lastTaskMode = payload.mode;
      syncCoopConfigFromStatus(payload, true);
      matchLoop = null;
    }
    syncPacketTask({ status: lastTaskStatus, config: payload });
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

function startIssue() {
  if (manualWritesPending || pauseSaving) return "正在保存操作偏好…";
  if (manualControlUnavailable) return manualControlIssue || "暂时无法读取操作偏好";
  if (byId("selDevice").value === "ldplayer9" && lastLdAddress && !onlineLdAddresses.has(lastLdAddress)) {
    return "请核对雷电实例 " + lastLdAddress + " 是否在线，或重新选择雷电实例";
  }
  const issue = currentMode !== "check" && launchModelIssue();
  return issue || (typeof packetStartIssue === "function" ? packetStartIssue() : "");
}

async function startTask() {
  const issue = startIssue();
  if (issue) {
    showToast(issue);
    return;
  }
  let target;
  try {
    target = selectedDevice();
  } catch (e) {
    showToast(e.message);
    return;
  }
  const brainCfg = selectedBrainConfig();
  if (brainCfg.external_provider === "api" && !externalProfile) {
    openExternalDialog();
    showToast("请测试并启用 API 后再启动任务");
    return;
  }
  if (currentMode !== "check" && document.body.classList.contains("models-on-demand")
      && brainCfg.brain === "onnx" && !brainCfg.model_path) {
    switchDockTab("model");
    showToast("请先安装并选用模型，或在单人模式下选择规则脚本");
    return;
  }
  const farmEl = byId("chkFarmBadges");
  const farmBadges = currentMode === "auto" && Boolean(farmEl && farmEl.checked);
  if (farmBadges && !byId("chkAutoPickStrategy").checked) {
    showToast("请先打开自动识图选策，或关闭自动刷角标");
    return;
  }
  const alphaArkErr = validateAlphaArkStart(brainCfg);
  if (alphaArkErr) {
    showToast(alphaArkErr);
    return;
  }
  const pktSourceEl = byId("inpPacketSource");
  const payload = {
    mode: currentMode,
    perception_mode: typeof currentPerceptionMode === "string" ? currentPerceptionMode : "ocr",
    packet_engine: (typeof selectedPacketEngine !== "undefined" && currentPerceptionMode === "packet_fast")
      ? selectedPacketEngine : "native",
    packet_source: typeof resolveEffectivePacketSource === "function"
      ? resolveEffectivePacketSource() : (pktSourceEl ? String(pktSourceEl.value || "").trim() : ""),
    ...target,
    ...brainCfg,
    strategy_id: byId("selStrategy").value,
    lock_strategy: isStrategyLockActive(),
    allow_model_handoff: byId("chkModelHandoff").checked && !isStrategyLockActive(),
    model_priority: byId("handoffWrap").hidden ? [] : modelPriority.filter(Boolean),
    map_id: byId("selMap").value,
    avoid_covenants: [...avoidSet],
    prefer_hotkeys: byId("chkHotkeys").checked,
    auto_next: byId("chkAutoNext") ? byId("chkAutoNext").checked : true,
    farm_badges: farmBadges,
    reset_memory: byId("chkResetMemoryOnStart") ? byId("chkResetMemoryOnStart").checked : true,
    ui_scale: parseFloat(byId("selScale").value || "1.0"),
  };
  saveLaunchChoices();
  await submitTask("start", payload);
}

async function stopTask() {
  await submitTask("stop");
}

// 运行中沿用任务的连接。切换下次启动的设备不能影响本局抓帧。
function captureTarget() {
  const cfg = activeTaskConfig;
  if (!cfg?.device) return { ...selectedDevice(), play_mode: brainZone };
  const { device, adb_address, ld_touch, win32_input, play_mode } = cfg;
  return { device, adb_address, ld_touch, win32_input, play_mode };
}

async function requestCapture(signal) {
  const before = latestAvailableShotTs;
  const res = await fetch("/api/capture-frame", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(captureTarget()),
    signal,
  });
  const data = await res.json();
  if (!res.ok || !data.ok) throw Error(data.message || data.error || "请确认模拟器或游戏窗口已连接");
  pollStatus();
  return { message: data.message, previous: Math.max(before, Number(data.previous_screenshot_ts) || 0) };
}

async function captureFrame() {
  const btn = byId("btnCapture");
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  try {
    const {message} = await requestCapture(AbortSignal.timeout(8000));
    showToast(message || "正在抓取实机画面…");
    capturePending = true;
    if (!screenshotVisible()) switchDockTab("shot");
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
    statusEpoch++;
    clearAiMemoryView(true);
    showToast("已清空上次 AI 记忆与手动覆盖（预设阵容不受影响）");
    pollStatus();
  } catch (_e) {
    showToast("重置记忆请求失败，请检查本地控制台服务");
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
// 桌面每次启动使用不同的本机端口。使用工作台自己的配置文件保存开局选项，
// 只将旧浏览器缓存作为首次升级的补充，不在页面加载时启动任务或下发控制命令。
let launchLoaded = false;
let launchSaved = "";
let launchPending = null;
let launchSaving = false;
let launchWarned = false;

function launchSnapshot() {
  const engine = byId("selBrain");
  const device = byId("selDevice").value;
  const selected = byId("selModel").value;
  const bond = byId("selTargetBond");
  const generalBond = bond?.dataset.routeScope === "general" ? bond.value : (bond?.dataset.generalBond || "");
  return {
    mode: currentMode, brainZone,
    soloBrain: engine.value, directApi: externalProvider === "api",
    economyWeight: byId("selEconomy").value, placementWeight: byId("selPlacement").value,
    lastModelId: selected || lastModelId,
    manualLockStrategy, preferredManualStrategy, coopCustomFallbacks,
    allowModelHandoff: byId("chkModelHandoff").checked, modelPriority,
    perceptionMode: currentPerceptionMode, packetEngine: selectedPacketEngine,
    packetLiveSource: normalizePacketLivePreset(selectedPacketLiveSource),
    mapId: byId("selMap").value, ruleFocus: byId("selRuleFocus").value,
    generalBond,
    targetBond: fixedOpenings[selected] ? generalBond : (bond?.value || ""),
    decisionMode: byId("selDecisionMode").value, avoid: [...avoidSet],
    hotkeys: byId("chkHotkeys").checked, resetMemory: byId("chkResetMemoryOnStart").checked,
    autoNext: byId("chkAutoNext").checked, farmBadges: Boolean(byId("chkFarmBadges")?.checked),
    scale: byId("selScale").value, device,
    ...(device === "ldplayer9" ? { ldTouch: byId("selLdTouch").value, ldAddress: lastLdAddress || "" } : {}),
    ...(device === "auto" || device === "win32" ? { win32Input: selectedWin32Input } : {}),
    ...(usesAdbAddress(device) ? { adbAddress: byId("adbAddress").value.trim() } : {}),
  };
}

function launchRestore(p) {
  if (launchLoaded || !p || typeof p !== "object" || !Object.keys(p).length) return;
  const choose = (id, value) => {
    const el = byId(id);
    if (!el || !Array.from(el.options).some(o => o.value === value && !o.disabled)) return;
    el.value = value;
    syncCustomSelect(el);
  };
  loadCoopUiPrefs(p);
  if (p.directApi === true) {
    externalProvider = "api";
    externalRequestData("describe").then(data => {
      externalProfile = data.api;
      showExternalSummary();
    }).catch(() => showExternalSummary());
  }
  if (typeof p.soloBrain === "string") byId("selBrain").dataset.solo = p.soloBrain;
  choose("selBrain", p.soloBrain);
  choose("selDecisionMode", p.decisionMode);
  choose("selRuleFocus", p.ruleFocus);
  choose("selScale", p.scale);
  choose("selMap", p.mapId);
  if (Array.isArray(p.avoid)) {
    avoidSet = new Set(p.avoid.filter(name => coreCovenants.includes(name)));
    renderAvoidChips(coreCovenants);
  }
  for (const [key, id] of [["hotkeys", "chkHotkeys"], ["resetMemory", "chkResetMemoryOnStart"],
                            ["autoNext", "chkAutoNext"], ["farmBadges", "chkFarmBadges"]]) {
    // 刷新页面时，对局状态可能先于启动偏好返回。只恢复本局没有接管的开关。
    if (matchLoop && (key === "autoNext" || key === "farmBadges")) continue;
    const el = byId(id);
    if (el && typeof p[key] === "boolean") el.checked = p[key];
  }
  if (p.device) {
    choose("selDevice", p.device);
    if (p.device === "ldplayer9") {
      choose("selLdTouch", p.ldTouch);
      lastLdAddress = p.ldAddress || "";
    }
    if (typeof p.win32Input === "string") selectWin32Input(p.win32Input, { skipSave: true });
    if (usesAdbAddress(p.device)) byId("adbAddress").value = p.adbAddress || "";
    scanDevices();
  } else if (typeof p.win32Input === "string") {
    selectWin32Input(p.win32Input, { skipSave: true });
  }
  if (p.perceptionMode) {
    loadPerceptionPrefs(p);
    if (p.perceptionMode === "ocr") setPerceptionMode("ocr", { skipSave: true, silent: true });
  }
  if (p.mode) selectMode(p.mode);
}

async function saveLaunchChoices() {
  if (!launchLoaded || !metadataReady) return;
  launchPending = JSON.stringify(launchSnapshot());
  if (launchSaving) return;
  launchSaving = true;
  try {
    while (launchPending) {
      const body = launchPending;
      launchPending = null;
      if (launchSaved === body) continue;
      const res = await fetch("/api/launch-settings", {
        method: "POST", headers: {"Content-Type": "application/json"}, body, keepalive: true,
      });
      if (!res.ok || !(await res.json()).ok) throw Error("save");
      launchSaved = body;
      launchWarned = false;
    }
  } catch (_) {
    if (!launchWarned) showToast("本次设置未能保存，下次调整时会重试");
    launchWarned = true;
  } finally {
    launchSaving = false;
  }
}

function watchLaunchChoices() {
  if (launchLoaded) return;
  launchLoaded = true;
  const fields = new Set(["selBrain", "selModel", "selRuleFocus", "selDecisionMode", "selStrategy",
    "selMap", "selTargetBond", "selDevice", "selLdTouch", "selScale", "adbAddress", "chkLockStrategy", "chkAutoNext",
    "chkFarmBadges", "chkHotkeys", "chkResetMemoryOnStart", "chkModelHandoff"]);
  document.addEventListener("change", e => {
    if (lastTaskStatus === "running" && ["chkAutoNext", "chkFarmBadges"].includes(e.target.id)) return;
    if (fields.has(e.target.id)) setTimeout(saveLaunchChoices, 0);
  }, true);
  document.addEventListener("click", e => {
    if (e.target.closest?.(".mode-opt, .brain-zone-btn, .perception-btn, .packet-preset-btn, #avoidChips, #coopFallbackChips")) {
      setTimeout(saveLaunchChoices, 0);
    }
  }, true);
}

async function loadMeta() {
  const res = await fetch("/api/meta");
  if (!res.ok) throw new Error(String(res.status));
  const data = await res.json();

  updateBuildInfo(data);
  allStrategies = Array.isArray(data.strategies) ? data.strategies : [];
  rulePrefMap = data.rule_preferences || {};
  allMaps = Array.isArray(data.maps) ? data.maps : [];
  mapById = new Map(allMaps.map(m => [m.id, m]));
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

  if (typeof renderEdStrategyOptions === "function") {
    renderEdStrategyOptions();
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
  coreBondCatalog = Array.isArray(data.core_bonds) ? data.core_bonds : [];
  fixedOpenings = data.fixed_openings || {};
  document.body.classList.toggle("models-on-demand", Boolean(data.models_on_demand));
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
    stable_available: Boolean(aa.stable_available),
    stable_error: String(aa.stable_error || ""),
    bloodwolf_available: Boolean(aa.bloodwolf_available),
    bloodwolf_error: String(aa.bloodwolf_error || ""),
    unified_metav3_available: Boolean(aa.unified_metav3_available),
    unified_metav3_error: String(aa.unified_metav3_error || ""),
    [RAIN_ID + "_available"]: Boolean(aa[RAIN_ID + "_available"]),
    [RAIN_ID + "_error"]: String(aa[RAIN_ID + "_error"] || ""),
    unified_metav3_carry_available: Boolean(aa.unified_metav3_carry_available),
    unified_metav3_carry_error: String(aa.unified_metav3_carry_error || ""),
    alphaark_carry_v2_available: Boolean(aa.alphaark_carry_v2_available),
    alphaark_carry_v2_error: String(aa.alphaark_carry_v2_error || ""),
    alphaark_carry_v23_available: Boolean(aa.alphaark_carry_v23_available),
    alphaark_carry_v23_error: String(aa.alphaark_carry_v23_error || ""),
    portable_default: Boolean(aa.portable_default),
    preferred_strategy_id: String(aa.preferred_strategy_id || "band_bonus"),
    preferred_strategy_label: String(aa.preferred_strategy_label || "二重奏(复奏)"),
  };

  // Model-specific health is independent of the archived base engine.
  for (const key of [...CARRY_V4.keys(), ...COMMUNITY_NATIVE_META.keys()]) {
    alphaArkMeta[key + "_available"] = Boolean(aa[key + "_available"]);
    alphaArkMeta[key + "_error"] = String(aa[key + "_error"] || "");
  }

  const selModel = byId("selModel");
  // The model list is now available to validate legacy local preferences.
  bindWeightIndex(data);
  if (!initialModelSelectionApplied && !userExplicitModelSelection) loadCoopUiPrefs();
  launchRestore(data.launch_preferences);
  const oldModel = selModel ? selModel.value : "";
  if (isValidModelId(oldModel)) lastModelId = oldModel;
  const selBrainEl = byId("selBrain");
  if (
    !initialModelSelectionApplied &&
    !userExplicitModelSelection &&
    !oldModel &&
    !lastModelId &&
    (!selBrainEl || selBrainEl.value === "onnx") &&
    alphaArkMeta.available &&
    alphaArkMeta.portable_default &&
    isValidModelId(ALPHAARK_MODEL_ID)
  ) {
    lastModelId = ALPHAARK_MODEL_ID;
  }
  // An explicitly retired pick can move to the new default. A missing
  // custom install must stay visible as missing, so the user can repair it.
  if (!initialModelSelectionApplied && !isValidModelId(lastModelId)
      && data.retired_models?.includes(lastModelId)) {
    lastModelId = "";
    restoredWeights = null;
  }
  if (!initialModelSelectionApplied && !lastModelId && isValidModelId(data.default_model_id)) {
    lastModelId = data.default_model_id;
  }
  initialModelSelectionApplied = true;
  setBrainZone(brainZone, lastModelId, { skipSave: true });
  if (typeof syncOpeningRouteUI === "function") syncOpeningRouteUI();
  if (!launchLoaded && data.launch_preferences) {
    for (const [id, key] of [["selTargetBond", "targetBond"]]) {
      const el = byId(id), value = data.launch_preferences[key];
      if (id === "selTargetBond" && el && el.dataset.routeScope !== "general") {
        const model = currentOpeningModel();
        const fixed = fixedOpenings[model];
        // Before separate preferences, only V23 saved its forced faction as targetBond.
        const legacy = fixed && !(model === SIRACUSA_V23_ID && value === fixed.bond_id) ? value : "";
        const remembered = data.launch_preferences.generalBond ?? legacy;
        el.dataset.generalBond = coreBondCatalog.some(b => b.id === remembered) ? remembered : "";
        if (fixed) continue;
      }
      if (el && value && Array.from(el.options).some(opt => opt.value === value)) {
        el.value = value;
        syncCustomSelect(el);
      }
    }
    syncOpeningRouteUI();
    renderSelectedModelInfo();
  }
  renderCoopModels();

  if (data.presets_state) {
    applyPresetsState(data.presets_state, presetDraftLoaded);
  } else {
    renderPresetAll();
  }
  renderEmptySlotsPlaceholders();

  if (latestAiMemory && byId("utilityDock").open && activeDockTab === "shadow") renderSupplies(latestAiMemory);
  if (typeof renderEdAllVisual === "function") renderEdAllVisual();
}

async function loadConfiguration() {
  try {
    await loadMeta();
    metadataReady = true;
    watchLaunchChoices();
  } catch (_e) {
    showToast("读取配置失败，正在重试");
    setTimeout(loadConfiguration, 4000);
  }
  syncControls();
}

const WIN32_INPUT_HINTS = {
  seize: "前台独占（FramePool + Seize）：支持 D/S/X 快捷键，运行时会接管鼠标。",
  anchored_touch: "后台触控（PrintWindow + AnchoredTouch）：不抢鼠标，窗口被遮挡时短暂置顶；自动改用纯坐标点击与拖拽。",
  window_pos: "后台实验（PrintWindow + WindowPos）：不占鼠标，点击时游戏窗口会短暂微移；自动改用纯坐标点击与拖拽。",
};
let selectedWin32Input = "seize";
let mcpCopyResetTimer = null;

function legacyCopyText(text) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
  ta.remove();
  return ok;
}

async function refreshMcpStatus() {
  try {
    const res = await fetch("/api/mcp/status", { signal: AbortSignal.timeout(3000) });
    if (!res.ok) return;
    const data = await res.json();
    byId("extConnected").textContent = data.connected ? "客户端已连接" : "尚未收到客户端调用";
    if (externalProvider === "api") {
      showExternalSummary();
      return;
    }
    const badge = byId("mcpStatusBadge");
    if (badge) {
      const stMap = {
        idle: "待启动",
        waiting_agent: "等待 Agent 连接",
        connected: "Agent 已在线",
        waiting_decision: `等待决策 · 余 ${Number(data.remaining_sec || 0).toFixed(0)}s`,
      };
      badge.textContent = stMap[data.state] || "待启动";
    }
    const tag = byId("mcpGuideCountTag");
    if (tag && data.guides) {
      const imp = Number(data.guides.imported_docs || 0);
      const tot = Number(data.guides.total_docs || 0);
      const lastAct = data.last_action ? ` · 上步：${data.last_action}` : "";
      tag.textContent = `图鉴与 BM25 索引共 ${tot} 条（自定义攻略 ${imp} 条）${lastAct}`;
    }
  } catch (_) {}
}

async function copyMcpAgentPrompt() {
  const statusEl = byId("mcpCopyStatus");
  const fallbackEl = byId("mcpPromptFallback");
  try {
    const res = await fetch("/api/mcp/prompt", { signal: AbortSignal.timeout(5000) });
    const data = await res.json();
    if (!res.ok || !data.ok || !data.prompt) throw new Error(data.error || "生成提示词失败");
    let copied = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(data.prompt);
        copied = true;
      } catch (_) {
        copied = legacyCopyText(data.prompt);
      }
    } else {
      copied = legacyCopyText(data.prompt);
    }
    if (copied) {
      if (fallbackEl) fallbackEl.hidden = true;
      if (statusEl) {
        statusEl.textContent = "已复制 Agent 提示词";
        clearTimeout(mcpCopyResetTimer);
        mcpCopyResetTimer = setTimeout(() => { statusEl.textContent = ""; }, 2600);
      }
      showToast("已复制 MCP 接入提示词，直接发给 Claude / Codex / Antigravity 即可");
    } else {
      if (fallbackEl) {
        fallbackEl.value = data.prompt;
        fallbackEl.hidden = false;
        fallbackEl.focus();
        fallbackEl.select();
      }
      if (statusEl) statusEl.textContent = "剪贴板受限，请按 Ctrl+C 复制下方文本框";
      showToast("请在下方文本框按 Ctrl+C 手动复制提示词");
    }
    refreshMcpStatus();
  } catch (e) {
    if (statusEl) statusEl.textContent = "获取提示词失败";
    showToast("复制 MCP 提示词失败 · " + e.message);
  }
}

async function refreshVisionAiStatus() {
  try {
    const res = await fetch("/api/vision-ai/status", { signal: AbortSignal.timeout(4000) });
    if (!res.ok) return;
    const d = await res.json();
    const setPill = (id, label, ready, extra = "") => {
      const el = byId(id);
      if (!el) return;
      el.textContent = `${label}: ${ready ? "已就绪" : "未安装"}${extra}`;
      el.className = "info-pill " + (ready ? "is-ok" : "is-amber");
    };
    setPill("vaiShopBadge", "商店卡面", Boolean(d.shop_faces?.ready));
    setPill("vaiFieldBadge", "棋盘小人", Boolean(d.field?.ready));
    setPill("vaiEquipBadge", "装备栏", Boolean(d.equipment?.ready), d.equipment?.gold_ready ? "·含金装" : "");
    const ocrReady = Boolean(d.ocr_ai?.digits_ready || d.ocr_ai?.ppocr_v6_small);
    const ocrHint = d.ocr_ai?.ppocr_v6_small ? "PP-OCRv6" : (d.ocr_ai?.ocr_rec_mb ? `${d.ocr_ai.ocr_rec_mb}MB` : "");
    setPill("vaiOcrBadge", "轻量 OCR", ocrReady, ocrHint ? ` (${ocrHint})` : "");

    const job = d.job || {};
    const statusEl = byId("vaiInstallStatus");
    const btnAll = byId("btnInstallVisionAi");
    const btnOcr = byId("btnInstallOcrV6");
    if (btnAll) btnAll.disabled = Boolean(job.running);
    if (btnOcr) btnOcr.disabled = Boolean(job.running);
    if (statusEl) {
      statusEl.textContent = job.running
        ? (job.message || "正在后台下载与校验...")
        : (job.error ? `失败：${job.error}` : (job.message || ""));
    }
    if (job.running) setTimeout(refreshVisionAiStatus, 1200);
  } catch (_) {}
}

async function installVisionAiPack(pack) {
  const statusEl = byId("vaiInstallStatus");
  try {
    if (statusEl) statusEl.textContent = "正在提交安装任务...";
    const res = await fetch("/api/vision-ai/install", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pack: pack || "all" }),
    });
    const d = await res.json();
    if (!res.ok || !d.ok) throw new Error(d.error || "安装请求失败");
    showToast(d.message || "已开始后台下载视觉模型");
    refreshVisionAiStatus();
  } catch (e) {
    if (statusEl) statusEl.textContent = "安装失败：" + e.message;
    showToast("视觉 AI 模型安装失败 · " + e.message);
  }
}

async function analyzeWorkbenchSlim() {
  const box = byId("slimMetricsBox");
  const st = byId("slimActionStatus");
  if (st) st.textContent = "正在扫描磁盘真实占用...";
  try {
    const res = await fetch("/api/slim/analyze", { signal: AbortSignal.timeout(20000) });
    const d = await res.json();
    if (!res.ok || !d.ok) throw new Error(d.error || "体检失败");
    if (box) {
      box.innerHTML =
        `<div>当前总占盘：<b>${d.total_mb} MB</b>（PySide6 <b>${d.pyside6_mb} MB</b> · 模型重复副本浪费 <b>${d.duplicate_waste_mb} MB</b> · Qt 调试包 <b>${d.qt_debug_pak_mb} MB</b> · 截图缓存 <b>${d.debug_cache_mb} MB</b>）</div>` +
        `<div style="margin-top:4px">无损瘦身后预估：<b>${d.projected_after_safe_slim_mb} MB</b>；改用 Edge 轻量外壳（免 PySide6）可压至约 <b>${d.projected_lite_no_pyside_mb} MB</b>。</div>`;
    }
    if (st) st.textContent = `体检完成（发现 ${d.duplicate_groups} 组重复模型文件）`;
  } catch (e) {
    if (st) st.textContent = "体检失败：" + e.message;
  }
}

async function runModelHardlinkDedup() {
  return runModelLinkAction("dedup");
}

async function runModelLinkAction(action) {
  const restore = action === "restore";
  const op = restore ? "还原独立副本" : "合并硬链接";
  const hint = restore
    ? "还原模型文件的独立副本会增加磁盘占用。继续吗？"
    : "去重后，同一硬链接的文件会共享修改。手动编辑权重前请先还原独立副本。继续吗？";
  if (!window.confirm(hint)) return;
  const st = byId("slimActionStatus");
  if (st) st.textContent = "正在" + op + "…";
  try {
    const res = await fetch("/api/slim/dedup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, dry_run: false }),
    });
    const d = await res.json();
    if (!res.ok || !d.ok) throw new Error(d.error || op + "失败");
    let msg = restore ? "已还原 " + d.restored_files + " 份独立模型副本"
      : "已合并 " + d.linked_files + " 个重复副本，释放 " + d.saved_mb + " MB";
    if (d.skipped_errors?.length) msg += "，部分文件未处理，详见日志";
    showToast(msg);
    await analyzeWorkbenchSlim();
    if (st) st.textContent = msg;
  } catch (e) {
    if (st) st.textContent = op + "失败 · " + e.message;
    showToast(op + "失败 · " + e.message);
  }
}

async function runCleanQtDebug() {
  if (!window.confirm("确定删除随程序提供的 Qt DevTools 调试包吗？")) return;
  const st = byId("slimActionStatus");
  if (st) st.textContent = "正在清理无用 Qt 调试包...";
  try {
    const res = await fetch("/api/slim/clean-debug", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dry_run: false }),
    });
    const d = await res.json();
    if (!res.ok || !d.ok) throw new Error(d.error || "清理失败");
    const msg = (d.removed && d.removed.length)
      ? `已清理 ${d.removed.length} 个调试包，释放 ${d.saved_mb} MB`
      : "未检测到冗余 Qt 调试包";
    if (st) st.textContent = msg;
    showToast(msg);
    analyzeWorkbenchSlim();
  } catch (e) {
    if (st) st.textContent = "清理失败：" + e.message;
    showToast("清理 Qt 调试包失败 · " + e.message);
  }
}

async function onMcpGuideFilePicked(ev) {
  const input = ev?.target;
  const file = input?.files?.[0];
  if (!file) return;
  try {
    const content = await file.text();
    const res = await fetch("/api/mcp/guides/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, content }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || "导入失败");
    showToast(`已导入 ${data.imported_count} 条攻略，当前索引共 ${data.total_docs} 条`);
    refreshMcpStatus();
  } catch (e) {
    showToast("攻略导入失败 · " + e.message);
  } finally {
    input.value = "";
  }
}

function selectWin32Input(mode, opts = {}) {
  const val = Object.hasOwn(WIN32_INPUT_HINTS, mode) ? mode : "seize";
  selectedWin32Input = val;
  document.querySelectorAll('#win32InputSwitch [data-win32-input]').forEach(btn => {
    const active = btn.dataset.win32Input === val;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", String(active));
  });
  const help = byId("win32InputHelp");
  if (help) help.textContent = WIN32_INPUT_HINTS[val];
  if (!opts.skipSave) setTimeout(saveLaunchChoices, 0);
}

function usesAdbAddress(device) {
  return device === "adb-native" || device === "adb-generic";
}

function selectedDevice() {
  const device = byId("selDevice").value;
  if (device === "ldplayer9") {
    if (!lastLdAddress || !onlineLdAddresses.has(lastLdAddress)) {
      throw Error("请在「设备连接」中扫描并选择雷电实例");
    }
    return { device, adb_address: lastLdAddress, ld_touch: byId("selLdTouch").value };
  }
  if (device === "auto" || device === "win32") {
    return { device, win32_input: selectedWin32Input };
  }
  return usesAdbAddress(device) ? { device, adb_address: byId("adbAddress").value.trim() } : { device };
}

async function scanDevices() {
  const sequence = ++scanSequence;
  const device = byId("selDevice").value;
  onlineLdAddresses.clear();
  const generic = usesAdbAddress(device);
  byId("adbHelp").textContent = device === "adb-native"
    ? "截图和触控都走原生 ADB。请开启本地 ADB 调试，多开时点选实例或填写端口。"
    : "请在模拟器中开启本地 ADB 调试。多开时点选下方实例，或填写端口号。";
  const ld = device === "ldplayer9";
  byId("genericAdbField").hidden = !generic;
  byId("ldTouchField").hidden = !ld;
  const win32Field = byId("win32InputField");
  if (win32Field) win32Field.hidden = !(device === "win32" || device === "auto");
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
  syncControls();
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
      if (!adbs.length) box.textContent = d.message || (ld ? "未发现雷电实例" : "未发现在线的本机模拟器");
      const autoSelect = ld && !lastLdAddress && adbs.length === 1;
      if (ld) onlineLdAddresses = new Set(adbs.map(x => x.detail));
      if (autoSelect) lastLdAddress = adbs[0].detail;

      function syncChoice() {
        const selected = ld ? lastLdAddress : address.value.trim();
        for (const button of box.querySelectorAll(".adb-instance")) {
          button.setAttribute("aria-pressed", String(button.value === selected));
        }
        if (ld && (adbs.length || selected)) {
          const found = adbs.find(x => x.detail === selected);
          const prompt = selected ? "原实例离线，请重选 · " + selected : "请选择雷电实例";
          const label = found?.ldVersion === 14 ? "雷电 14" : "雷电 9";
          summary(found ? label + " · " + selected : prompt, !!found);
          if (!found && selected) sum.style.color = "var(--danger)";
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
          syncControls();
          saveLaunchChoices();
        };
        box.appendChild(button);
      }
      if (generic) address.oninput = syncChoice;
      syncChoice();
      if (autoSelect) saveLaunchChoices();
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
  } finally {
    if (sequence === scanSequence) syncControls();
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
  refreshVisionAiStatus();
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
  switchDockTab("shot");
  byId("btnAimEquip").focus({ preventScroll: true });
}

function manualBadgeState(status, mode, mc) {
  if (status === "stopping") return ["停止中…", "var(--amber)"];
  if (status !== "running") return ["待命中", "var(--ink-dim)"];
  if (mode === "check") return ["画面自检中", "var(--ink-dim)"];
  if (mode === "dry") return ["演练预览中", "var(--ink-dim)"];
  if (mc.paused) return [mc.pause_confirmed === false ? "已请求暂停" : "人工接管暂停中", "var(--amber)"];
  if (mc.control_unavailable) return ["正在重读控制设置", "var(--amber)"];
  if (mc.pause_before_ready) return ["摆完暂停等纠正", "var(--accent)"];
  if (mode === "single") return ["单回合辅助中", "var(--ok)"];
  if (mode === "auto") return [mc.force_continue ? "强制继续托管中" : "自动托管中", "var(--ok)"];
  if (mode === "advisor") return ["手操监听建议中", "var(--ok)"];
  return ["运行中", "var(--ink-dim)"];
}

function applyPauseState(mc) {
  manualPaused = Boolean(mc.paused);
  // 旧版没有执行器回执，保留原有的显示方式。
  manualPauseConfirmed = manualPaused && mc.pause_confirmed !== false;
  const release = manualPauseConfirmed ? "交还 AI" : "取消暂停";
  const btn = byId("btnPauseToggle");
  const qBtn = byId("btnQuickPause");
  if (btn) {
    btn.textContent = manualPaused ? release : "暂停接管（我来手操）";
    btn.className = manualPaused ? "btn btn-ok" : "btn btn-warn";
  }
  if (qBtn) {
    qBtn.textContent = manualPaused ? release : "暂停接管";
    qBtn.className = manualPaused ? "btn btn-xs btn-ok" : "btn btn-xs btn-warn";
  }
}

function applyManualPreferences(mc) {
  manualControlUnavailable = Boolean(mc.control_unavailable);
  manualControlIssue = mc.control_error || "";
  const setC = (id, val) => { const el = byId(id); if (el) el.checked = val; };
  setC("chkPauseBeforeReady", Boolean(mc.pause_before_ready));
  setC("chkForceContinue", mc.force_continue !== false);
  syncAutoModeHint();
  setC("chkAutoEquip", mc.auto_equip !== false);
  setC("chkAutoCommanderSkill", mc.auto_commander_skill !== false);
  setC("chkBlockRiskyFallbacks", mc.block_risky_fallbacks !== false);
  setC("chkAutoSellMuelsyse", mc.auto_sell_muelsyse === true);
  setC("chkAutoPickReward", mc.auto_pick_reward !== false);
  setC("chkAutoPickStrategy", mc.auto_pick_strategy !== false);
  setC("chkClickInspect", mc.click_inspect_uncertain !== false);
  setC("chkBattleSimRerank", mc.battle_sim_rerank !== false);
  setC("chkDeferPlacement", mc.defer_placement_after_econ !== false);
  window.ReadyReview?.sync(mc);
  window.CoopEmotes?.sync(mc);
  const simLevel = byId("selBattleSimLevel");
  if (simLevel) {
    const level = mc.battle_sim_level || "auto";
    const disabled = mc.battle_sim_rerank === false;
    if (simLevel.value !== level || simLevel.disabled !== disabled) {
      simLevel.value = level;
      simLevel.disabled = disabled;
      syncCustomSelect(simLevel);
    }
  }
  syncPlacementPreference(mc.battle_sim_preference, mc.battle_sim_rerank !== false);
  setC("chkBoardVerifyHighRisk", mc.board_verify_mode === "high_risk");
  const inp = byId("inpEquipPriority");
  if (inp && document.activeElement !== inp && !equipPrioritySynced) {
    inp.value = (mc.equip_priority_ops || []).join(", ");
    equipPrioritySynced = true;
  }
}

async function postManualSettings(patch) {
  const res = await fetch("/api/manual/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
    signal: AbortSignal.timeout(8000),
  });
  const data = await res.json();
  if (!res.ok || !data.ok || !data.manual) {
    throw new Error(data.message || data.error || "更新操作偏好失败");
  }
  statusEpoch++;
  return data;
}

// 普通偏好依次写入。队列排空后才回显服务器快照，避免旧回执覆盖后续勾选。
function saveManualSettings(patch) {
  manualWritesPending++;
  syncControls();
  const write = manualWriteQueue.then(async () => {
    try {
      const data = await postManualSettings(patch);
      if (manualWritesPending === 1) applyManualPreferences(data.manual);
      return data;
    } finally {
      manualWritesPending--;
      syncControls();
    }
  });
  manualWriteQueue = write.catch(() => {});
  return write;
}

async function updateManualSetting(patch) {
  try {
    const data = await saveManualSettings(patch);
    showToast(data.message || "已更新操作偏好");
  } catch (error) {
    showToast(error.message || "更新操作偏好失败");
    pollStatus();
  }
}

async function toggleManualPause() {
  const quick = byId("btnQuickPause");
  const full = byId("btnPauseToggle");
  if (pauseSaving || quick.disabled || full.disabled) return;
  // 暂停与取消不等其他设置。两类回执只更新各自负责的字段。
  pauseSaving = true;
  quick.disabled = full.disabled = true;
  syncControls();
  try {
    const data = await postManualSettings({ paused: !manualPaused });
    applyPauseState(data.manual);
    showToast(data.message || "已更新暂停设置");
  } catch (error) {
    showToast(error.message || "暂停设置更新失败");
    pollStatus();
  } finally {
    pauseSaving = false;
    quick.disabled = full.disabled = false;
    syncControls();
  }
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

function setAimEquip(value) {
  aimEquipMode = Boolean(value);
  byId("shotBox").classList.toggle("aim-mode", aimEquipMode);
  const btn = byId("btnAimEquip");
  btn.textContent = aimEquipMode ? "关闭点图穿装" : "开启点图穿装";
  btn.setAttribute("aria-pressed", String(aimEquipMode));
  btn.className = aimEquipMode ? "btn btn-xs btn-sync" : "btn btn-xs";
}

function toggleAimEquip() {
  if (!aimEquipMode && !getRenderedImageBox()) return showToast("请先抓取实机画面");
  if (!aimEquipMode && lastShotTs !== latestAvailableShotTs) return showToast("请刷新画面后再点图穿装");
  setAimEquip(!aimEquipMode);
  showToast(aimEquipMode ? "点击原图中的干员穿装，关闭画面后自动退出" : "已关闭点图穿装");
}

function onShotBoxClick(ev) {
  if (!aimEquipMode) return;
  if (lastShotTs !== latestAvailableShotTs || loadingShotTs) return showToast("请等画面刷新后再点击");
  const geom = getRenderedImageBox();
  if (!geom) {
    showToast("暂无实机画面，请先点击「抓一帧」");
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

// 日志、游标和计数由同一份状态快照驱动，旧请求不能覆盖刚提交的任务。
async function pollStatus() {
  if (pollingInFlight || pendingTask || savingLoop) return;
  const epoch = statusEpoch;
  pollingInFlight = true;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const d = await Workbench.readStatus(controller.signal);
    if (epoch !== statusEpoch) return;
    connected = true;
    const restarted = Workbench.acceptStatus(d);
    if (restarted) {
      lastMemSig = "";
      resetScreenshot();
    }
    lastTaskStatus = String(d.status || "idle");
    lastTaskMode = String(d.config?.mode || "");
    syncPacketTask(d);
    const running = d.status === "running";
    const stopping = d.status === "stopping";
    if ((running || stopping) && lastTaskMode === "auto") displayMatchLoop(d.config);
    else matchLoop = null;
    syncCoopConfigFromStatus(d.config, running || stopping);
    const phase = d.ai_memory?.phase;
    // 切换单人或重新启动托管时，旧对局快照仍然可供复盘。
    const phaseTime = Number(d.ai_memory?.ts);
    const phaseAge = Date.now() / 1000 - phaseTime;
    const coopNotice = running && lastTaskMode === "auto" && d.config?.play_mode === "coop"
      && Number.isFinite(d.task_started_at) && phaseTime >= d.task_started_at
      && ["联机重连中", "联机限制提示"].includes(phase)
      && phaseAge >= -1 && phaseAge < 20;
    const dot = byId("statusDot");
    if (dot) dot.className = "dot" + (coopNotice ? " warning" : running ? " running" : stopping ? " stopping" : "");
    const stTxt = byId("statusText");
    if (stTxt) stTxt.textContent = coopNotice ? phase : running ? "运行中" : (stopping ? "停止中…" : "待命中");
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

        if (latestAiMemory && byId("utilityDock").open && activeDockTab === "shadow") renderSupplies(latestAiMemory);
      }
    }

    if (d.manual && !pauseSaving) applyPauseState(d.manual);
    if (d.manual && !manualWritesPending) applyManualPreferences(d.manual);

    if (d.ai_memory && !d.ai_memory.empty) {
      // Advice can finish or be withdrawn after the board snapshot was saved.
      // Refresh the drawer and its compact copy together, even at the same ts.
      const sig = (d.ai_memory.ts !== undefined && d.ai_memory.ts !== null)
        ? JSON.stringify([d.ai_memory.ts, d.ai_memory.hand_advice])
        : JSON.stringify([d.ai_memory.updated_at, d.ai_memory.phase, d.ai_memory.ocr, d.ai_memory.board, d.ai_memory.shop,
            d.ai_memory.battle_prediction, d.ai_memory.hand_advice]);
      if (sig !== lastMemSig) {
        lastMemSig = sig;
        renderAiMemory(d.ai_memory, true);
      }
    } else if (latestAiMemory !== null) {
      clearAiMemoryView(false);
    }

    syncControls();
    if (typeof syncAdvisorWithMemory === "function" && (!d.ai_memory || d.ai_memory.empty)) {
      syncAdvisorWithMemory(null);
    }
    window.ReadyReview?.render(d);
    const tick = statusPollTick++;
    if (typeof pollOverlayState === "function" && (running || (tick % 3 === 0 && (!d.ai_memory || d.ai_memory.empty || !d.ai_memory.battle_prediction)))) {
      pollOverlayState();
    }
    if (typeof pollOverlayStatus === "function" && (tick % 4 === 0)) {
      pollOverlayStatus();
    }
    if (typeof refreshMcpStatus === "function" && (externalDialog.open ||
        (byId("selBrain")?.value === "mcp" && externalProvider === "mcp")) && tick % 2 === 0) {
      refreshMcpStatus();
    }
    syncScreenshot(d.screenshot_ts, d.screenshot_time);
  } catch (e) {
    if (epoch === statusEpoch) {
      connected = false;
      Workbench.disconnect();
      window.ReadyReview?.render(null);
      syncPacketTask(null);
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
  if (roiDlg && roiDlg.open && activeMainTab === "calibration") _updateRoiStageAspect();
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

let statusPollTick = 0;

Workbench.mount(() => switchDockTab("shadow"));
hydrateIcons();
enhanceAllSelects();
if (typeof initMemEditor === "function") initMemEditor();
initMainTabs();
if (typeof loadCoopUiPrefs === "function") loadCoopUiPrefs();
if (typeof initExusiaiThemeUI === "function") initExusiaiThemeUI();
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
