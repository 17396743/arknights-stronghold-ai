// ── 决策大脑、单人/联机模型池、ONNX 决策模式、AlphaArk 独立路由与避开阵营 ──

const soloPackage = document.body.dataset.soloPackage === "true";

function isHybridSelection() {
  const model = byId("selModel")?.value;
  return supportsDecisionMode() && (model === "pivot_solo" || model === "pivot_coop");
}

function isAlphaArkModelId(id) {
  return Boolean(id && ALPHAARK_MODEL_IDS.has(String(id).trim()));
}

function hasSpecialistOptions() {
  return false;
}

function isRuleEngine(brain) {
  return brain === "astra" || brain === "nana";
}

function isValidCoopModelId(id) {
  return Boolean(id && coopModels.some(x => x.id === id));
}

function isValidSoloModelId(id) {
  return Boolean(id && availableModels.some(x => x.id === id));
}

function isAlphaArkSelected() {
  const selBrain = byId("selBrain");
  const selModel = byId("selModel");
  return Boolean(
    selBrain && selBrain.value === "onnx" &&
    selModel && isAlphaArkModelId(selModel.value)
  );
}

function fallbackBucketKey(modelId) {
  const id = String(modelId || "").trim();
  return id || "onnx";
}

function isStrategyLockActive() {
  const sel = byId("selStrategy");
  const sid = sel ? String(sel.value || "").trim() : String(preferredManualStrategy || "").trim();
  return Boolean(manualLockStrategy && sid && sid !== "auto" && sid !== "default");
}

function syncLockStrategyUI() {
  const chk = byId("chkLockStrategy");
  const lbl = byId("lockStrategyLabel");
  const sel = byId("selStrategy");
  const sid = sel ? String(sel.value || "").trim() : "";
  const hasExplicit = Boolean(sid && sid !== "auto" && sid !== "default");
  if (chk) {
    chk.disabled = !hasExplicit;
    chk.checked = Boolean(hasExplicit && manualLockStrategy);
  }
  if (lbl) {
    lbl.textContent = hasExplicit
      ? "锁定人工策略刷（优先级高于 AI，未刷到/被抢则暂停）"
      : "选择具体策略后可开启锁定刷（优先级高于 AI）";
  }
}

function onStrategyChange() {
  const sel = byId("selStrategy");
  preferredManualStrategy = sel ? String(sel.value || "").trim() : "";
  if (!preferredManualStrategy) manualLockStrategy = false;
  userExplicitCoopConfigChange = true;
  syncLockStrategyUI();
  saveCoopUiPrefs();
  renderSelectedModelInfo();
}

function onLockStrategyChange() {
  const chk = byId("chkLockStrategy");
  const sel = byId("selStrategy");
  const sid = sel ? String(sel.value || "").trim() : "";
  if (!sid) {
    manualLockStrategy = false;
    if (chk) chk.checked = false;
    showToast("请先在「开局策略」中选择一个具体策略，再开启锁定刷");
    return;
  }
  manualLockStrategy = chk ? Boolean(chk.checked) : false;
  preferredManualStrategy = sid;
  userExplicitCoopConfigChange = true;
  syncLockStrategyUI();
  saveCoopUiPrefs();
  renderSelectedModelInfo();
}

function saveCoopUiPrefs() {
  try {
    if (typeof localStorage === "undefined") return;
    const payload = {
      brainZone: brainZone === "coop" && !soloPackage ? "coop" : "solo",
      coopCustomFallbacks: (coopCustomFallbacks && typeof coopCustomFallbacks === "object" && !Array.isArray(coopCustomFallbacks))
        ? coopCustomFallbacks
        : {},
      manualLockStrategy: Boolean(manualLockStrategy),
      preferredManualStrategy: String(preferredManualStrategy || ""),
      lastSoloModelId: String(lastSoloModelId || ""),
      lastCoopModelId: String(lastCoopModelId || ""),
    };
    localStorage.setItem(COOP_UI_STORAGE_KEY, JSON.stringify(payload));
  } catch (_e) {
    // 忽略私密模式或受限环境下的 localStorage 写入异常
  }
}

function loadCoopUiPrefs() {
  try {
    if (typeof localStorage === "undefined") return;
    const raw = localStorage.getItem(COOP_UI_STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return;
    if (!soloPackage && parsed.brainZone === "coop") {
      brainZone = "coop";
    } else if (parsed.brainZone === "solo") {
      brainZone = "solo";
    }
    if (typeof parsed.preferredManualStrategy === "string") {
      preferredManualStrategy = parsed.preferredManualStrategy.trim();
    }
    if (typeof parsed.manualLockStrategy === "boolean") {
      manualLockStrategy = parsed.manualLockStrategy && Boolean(preferredManualStrategy);
    }
    syncLockStrategyUI();
    const nextBuckets = {};
    if (parsed.coopCustomFallbacks && typeof parsed.coopCustomFallbacks === "object" && !Array.isArray(parsed.coopCustomFallbacks)) {
      Object.entries(parsed.coopCustomFallbacks).forEach(([k, arr]) => {
        const key = String(k || "").trim();
        if (!key || !Array.isArray(arr)) return;
        const clean = [];
        const seen = new Set();
        arr.forEach(item => {
          const sid = String(item || "").trim();
          if (sid.startsWith("band_") && !seen.has(sid)) {
            seen.add(sid);
            clean.push(sid);
          }
        });
        if (clean.length) nextBuckets[key] = clean;
      });
    }
    coopCustomFallbacks = nextBuckets;
    if (typeof parsed.lastSoloModelId === "string" && parsed.lastSoloModelId.trim()) {
      lastSoloModelId = parsed.lastSoloModelId.trim();
    }
    if (typeof parsed.lastCoopModelId === "string" && parsed.lastCoopModelId.trim()) {
      lastCoopModelId = parsed.lastCoopModelId.trim();
    }
  } catch (_e) {
    // 忽略损坏的本地持久化内容
  }
}

function syncCoopConfigFromStatus(cfg, isRunning) {
  if (!cfg || typeof cfg !== "object" || !Object.keys(cfg).length) return;
  if (!metadataReady) {
    pendingStatusConfig = { cfg, isRunning: Boolean(isRunning) };
    return;
  }
  const cfgSig = JSON.stringify({
    running: Boolean(isRunning),
    play_mode: cfg.play_mode || "",
    brain: cfg.brain || "",
    model_path: cfg.model_path || "",
    focus_faction: cfg.focus_faction || "",
    strategy_id: cfg.strategy_id || "",
    lock_strategy: Boolean(cfg.lock_strategy),
    strategy_fallbacks: Array.isArray(cfg.strategy_fallbacks) ? cfg.strategy_fallbacks : [],
  });
  if (cfgSig === lastSyncedStatusCfgSig) return;
  if (!isRunning && (statusConfigSynced || userExplicitCoopConfigChange)) return;
  lastSyncedStatusCfgSig = cfgSig;
  statusConfigSynced = true;

  const cfgZone = !soloPackage && cfg.play_mode === "coop" ? "coop" : "solo";
  const cfgModel = String(cfg.model_path || "").trim();
  const cfgBrain = String(cfg.brain || "").trim();
  if (isRunning && typeof cfg.strategy_id === "string" && cfg.strategy_id.trim()) {
    preferredManualStrategy = cfg.strategy_id.trim();
    manualLockStrategy = Boolean(cfg.lock_strategy);
    syncLockStrategyUI();
  }
  if (cfgZone === "coop") {
    // 已结束的旧任务不能覆盖本地已取消的备选策略。
    const bucket = fallbackBucketKey(cfgModel);
    const syncChoices = isRunning || !coopCustomFallbacks[bucket]?.length;
    if (syncChoices && !Boolean(cfg.lock_strategy) && Array.isArray(cfg.strategy_fallbacks) && cfg.strategy_fallbacks.length) {
      const base = defaultFallbacksForModelId(cfgModel);
      const allowed = new Set(base);
      const cleaned = cfg.strategy_fallbacks.filter(sid => allowed.has(sid));
      if (cleaned.length) {
        const cleanedSet = new Set(cleaned);
        coopCustomFallbacks[bucket] = base.filter(x => cleanedSet.has(x));
      }
    }
  }
  const selBrain = byId("selBrain");
  if (selBrain && cfgZone === "solo" && isRuleEngine(cfgBrain)) {
    selBrain.value = cfgBrain;
    syncCustomSelect(selBrain);
    const selFocus = byId("selRuleFocus");
    if (selFocus && typeof cfg.focus_faction === "string") {
      selFocus.value = cfg.focus_faction;
      syncCustomSelect(selFocus);
    }
  }
  setBrainZone(cfgZone, cfgModel || undefined, { fromSync: true });
}

function defaultFallbacksForModelId(modelId) {
  const id = String(modelId || "").trim();
  if (id === ALPHAARK_MODEL_ID) return [...(defaultCoopFallbacks.alphaark || DEFAULT_COOP_FALLBACKS.alphaark)];
  if (id === ALPHAARK_BLOODWOLF_ID) return [...(defaultCoopFallbacks.alphaark_bloodwolf || DEFAULT_COOP_FALLBACKS.alphaark_bloodwolf)];
  return [...(defaultCoopFallbacks.onnx || DEFAULT_COOP_FALLBACKS.onnx)];
}

function activeCoopFallbacks(modelId) {
  const id = String(modelId || "").trim();
  const base = defaultFallbacksForModelId(id);
  const bucket = fallbackBucketKey(id);
  const custom = coopCustomFallbacks && typeof coopCustomFallbacks === "object" && !Array.isArray(coopCustomFallbacks)
    ? coopCustomFallbacks[bucket]
    : null;
  if (!Array.isArray(custom) || !custom.length) return base;
  const allowed = new Set(base);
  const filtered = custom.filter(sid => allowed.has(sid));
  return filtered.length ? filtered : base;
}

function resetCoopFallbacks() {
  const selModel = byId("selModel");
  const modelId = selModel ? selModel.value : "";
  const bucket = fallbackBucketKey(modelId);
  if (coopCustomFallbacks && typeof coopCustomFallbacks === "object") {
    delete coopCustomFallbacks[bucket];
  }
  userExplicitCoopConfigChange = true;
  saveCoopUiPrefs();
  renderSelectedModelInfo();
}

function toggleCoopFallbackStrategy(sid) {
  const selModel = byId("selModel");
  const modelId = selModel ? selModel.value : "";
  const base = defaultFallbacksForModelId(modelId);
  const cur = new Set(activeCoopFallbacks(modelId));
  if (cur.has(sid)) {
    if (cur.size <= 1) {
      showToast("联机至少保留 1 个备选策略");
      return;
    }
    cur.delete(sid);
  } else {
    cur.add(sid);
  }
  if (!coopCustomFallbacks || typeof coopCustomFallbacks !== "object" || Array.isArray(coopCustomFallbacks)) {
    coopCustomFallbacks = {};
  }
  coopCustomFallbacks[fallbackBucketKey(modelId)] = base.filter(x => cur.has(x));
  userExplicitCoopConfigChange = true;
  saveCoopUiPrefs();
  renderSelectedModelInfo();
}

function strategyLabelById(sid) {
  const found = allStrategies.find(s => s.id === sid);
  if (found && found.name) return found.name;
  const fallbackNames = {
    band_bonus: "二重奏(复奏)",
    band_amiya: "众志合一(阿米娅)",
    band_ioleta: "统御号令(伊奥莱塔)",
    band_sarkazb: "坚不可摧(歌利亚)",
    band_weakness: "以己之长(陈)",
    band_amedic: "外勤医疗(Touch)",
    band_cannot: "利滚利(坎诺特)",
    band_smith: "全力熔铸(奥达)",
    band_lmlee: "得闲饮茶(老鲤)",
    band_harold: "人才盲盒(哈洛德)",
    band_damaztic: "变形同构(变形者集群)",
    band_jesica: "集结指示(杰西卡)",
    band_kjerag: "雪域礼赠(休露丝)",
    band_mlynar: "业务指标(玛恩纳)",
    band_pepe: "流沙掘金(佩佩)",
    band_bond: "精诚合作(贾维)",
  };
  return fallbackNames[sid] || sid;
}

function renderCoopFallbackChips(modelId) {
  const box = byId("coopFallbackChips");
  if (!box) return;
  const id = String(modelId || "").trim();
  const base = defaultFallbacksForModelId(id);
  const active = activeCoopFallbacks(id);
  const titleEl = byId("coopFallbackTitle");
  if (titleEl) {
    if (isStrategyLockActive()) {
      const lockSid = String(byId("selStrategy")?.value || preferredManualStrategy || "").trim();
      titleEl.textContent = `联机策略已人工锁定（仅刷 ${strategyLabelById(lockSid)}）`;
    } else {
      titleEl.textContent = `联机备选策略顺位（已启用 ${active.length}/${base.length} 项）`;
    }
  }
  box.innerHTML = "";
  base.forEach(sid => {
    const btn = document.createElement("button");
    btn.type = "button";
    const rank = active.indexOf(sid);
    const isOn = rank >= 0;
    btn.className = "chip" + (isOn ? " active" : "");
    btn.disabled = false;
    btn.setAttribute("aria-pressed", String(isOn));
    const prefix = rank === 0 ? "首选·" : (rank === 1 ? "1备·" : "");
    btn.textContent = `${prefix}${strategyLabelById(sid)}`;
    btn.title = `${sid}（点击启用/停用联机备选）`;
    btn.onclick = () => toggleCoopFallbackStrategy(sid);
    box.appendChild(btn);
  });
}

function supportsDecisionMode() {
  const selBrain = byId("selBrain");
  const brain = selBrain ? selBrain.value : "onnx";
  if (isRuleEngine(brain)) return false;
  if (isAlphaArkSelected() || document.body.classList.contains("alphaark-only")) return false;
  return true;
}

function selectedDecisionMode() {
  if (isHybridSelection()) return "assisted";
  const sel = byId("selDecisionMode");
  const val = sel ? String(sel.value || "").trim() : decisionMode;
  return val === "assisted" ? "assisted" : "model";
}

function isOnnxPureModelMode() {
  return supportsDecisionMode() && selectedDecisionMode() === "model";
}

function syncDecisionModeUI() {
  const supported = supportsDecisionMode();
  const hybrid = isHybridSelection();
  const selector = byId("selDecisionMode");
  if (selector) {
    if (hybrid && !selector.disabled) decisionMode = selector.value;
    if (hybrid || selector.disabled) selector.value = hybrid ? "assisted" : decisionMode;
    selector.disabled = hybrid;
    syncCustomSelect(selector);
  }
  const mode = selectedDecisionMode();
  if (!hybrid) decisionMode = mode;
  const meta = DECISION_MODE_META[mode] || DECISION_MODE_META.model;

  const field = byId("fieldDecisionMode");
  if (field) field.style.display = supported ? "" : "none";

  const badge = byId("decisionModeBadge");
  if (badge) {
    badge.textContent = meta.badge;
    badge.className = "mode-badge " + (mode === "assisted" ? "is-assisted" : "is-model");
  }

  const note = byId("decisionModeNote");
  if (note) {
    note.textContent = hybrid
      ? "转型接力先用规则等核，再切换阵营模型。选择独立模型可开启 AI 原始决策。"
      : meta.note;
    note.title = hybrid ? note.textContent : meta.detail;
  }

  const isRawModel = supported && mode === "model";
  const isAssisted = supported && mode === "assisted";
  const isAlpha = isAlphaArkSelected() || document.body.classList.contains("alphaark-only");

  const autoHint = document.querySelector('[data-mode="auto"] small');
  if (autoHint) autoHint.textContent = isRawModel || isAlpha ? "异常时暂停" : "异常自动恢复";
  document.body.classList.toggle("decision-model-raw", isRawModel);
  document.body.classList.toggle("decision-assisted", isAssisted);

  const avoidHint = byId("avoidModeHint");
  if (avoidHint) {
    if (isRawModel) {
      avoidHint.textContent = "已保留阵营选择。切换到规则辅助或规则脚本后生效。";
      avoidHint.className = "context-note is-passive";
    } else if (isAlpha) {
      avoidHint.textContent = "AlphaArk 独立引擎使用局内自设禁用组，此处选择不会改写其决策。";
      avoidHint.className = "context-note is-passive";
    } else {
      avoidHint.textContent = "选中阵营后，将避开该阵营的核心干员。";
      avoidHint.className = "context-note is-active";
    }
  }

  const presetNotice = byId("presetAssistNotice");
  if (presetNotice) {
    if (isRawModel) {
      presetNotice.hidden = false;
      presetNotice.textContent = "AI 原始决策下可编辑和保存预设。切到规则辅助或规则脚本后，预设才会影响买牌和摆阵。";
      presetNotice.className = "assist-banner is-info";
    } else if (isAlpha) {
      presetNotice.hidden = false;
      presetNotice.textContent = "AlphaArk 使用独立策略。你仍可编辑并保存预设供其他模式使用。";
      presetNotice.className = "assist-banner is-warn";
    } else {
      presetNotice.hidden = true;
    }
  }

  const manualNote = byId("manualModeNote");
  if (manualNote) {
    if (isRawModel) {
      manualNote.hidden = false;
      manualNote.textContent = "保留手动接管与安全暂停。装备优先名单不参与模型动作。自动选奖和悬赏由选奖开关单独控制。";
      manualNote.className = "context-note is-passive";
    } else if (isAssisted) {
      manualNote.hidden = false;
      manualNote.textContent = "规则辅助下，自动穿装、选策、选奖和装备优先名单均按下方设置执行。";
      manualNote.className = "context-note is-active";
    } else {
      manualNote.hidden = true;
    }
  }

  const coopFoot = byId("coopInlineFootNote");
  if (coopFoot) {
    coopFoot.textContent = "禁自动进单人 · 6选项动态识别 · 置灰保护 · 保留交易校验";
  }

  updateRailPresetModeNote();
}

function updateRailPresetModeNote() {
  const railMeta = byId("railPresetMeta");
  const railBox = byId("railPresetBox");
  if (!railMeta || !railBox) return;
  const active = activePresetLive;
  const isOn = Boolean(presetsState && presetsState.enabled && active);
  if (!isOn) return;
  const mTxt = active.mode === "strict" ? "严格搜牌" : "智能辅助";
  const base = `${(active.units || []).length} 人落位 · ${(active.reserve_ops || []).length} 候补 · ${mTxt}`;
  if (isOnnxPureModelMode()) {
    railMeta.textContent = `${base}（仅规则辅助生效）`;
  } else {
    railMeta.textContent = base;
  }
}

function onDecisionModeChange() {
  decisionMode = selectedDecisionMode();
  syncDecisionModeUI();
  renderSelectedModelInfo();
  if (typeof syncControls === "function") syncControls();
}

function renderStrategyOptions(prefNames) {
  const selStrat = byId("selStrategy");
  if (!selStrat) return;
  const oldStrat = String(selStrat.value || preferredManualStrategy || "").trim();
  const selModel = byId("selModel");
  const curModelId = selModel ? selModel.value : "";
  const prefList = Array.isArray(prefNames) ? prefNames : [];
  const isPref = (s) => prefList.some(p => p.includes(s.name) || s.name.includes(p));
  const rank = s => isPref(s) ? prefList.findIndex(p => p.includes(s.name) || s.name.includes(p)) : prefList.length;
  const sorted = [...allStrategies].sort((a, b) => rank(a) - rank(b));
  const enabled = (brainZone === "coop" && !manualLockStrategy) ? new Set(activeCoopFallbacks(curModelId)) : null;
  const defaults = new Set(defaultFallbacksForModelId(curModelId));
  const canSelect = sid => !enabled || enabled.has(sid) || !defaults.has(sid);
  const autoLabel = enabled ? "自动按已启用的备选顺位" : "自动识图选策";
  selStrat.innerHTML = `<option value="">${autoLabel}</option>`;
  sorted.forEach(s => {
    if (!canSelect(s.id)) return;
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `${isPref(s) ? "⭐ " : ""}${s.name}`;
    selStrat.appendChild(opt);
  });
  if (oldStrat && canSelect(oldStrat)) {
    selStrat.value = oldStrat;
    preferredManualStrategy = oldStrat;
  } else {
    selStrat.value = "";
    if (!oldStrat) preferredManualStrategy = "";
  }
  syncLockStrategyUI();
  syncCustomSelect(selStrat);
}

function renderAvoidChips(covenants) {
  const wrap = byId("avoidChips");
  if (!wrap) return;
  wrap.innerHTML = "";
  covenants.forEach(name => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip" + (avoidSet.has(name) ? " avoid" : "");
    chip.setAttribute("aria-pressed", String(avoidSet.has(name)));
    chip.textContent = name;
    chip.onclick = () => {
      if (avoidSet.has(name)) avoidSet.delete(name);
      else avoidSet.add(name);
      renderAvoidChips(covenants);
    };
    wrap.appendChild(chip);
  });
  const badge = byId("avoidBadge");
  if (badge) badge.textContent = avoidSet.size || "";
  const cnt = byId("avoidCount");
  if (cnt) {
    cnt.textContent = avoidSet.size > 0 ? `已选 ${avoidSet.size} 个 · ${[...avoidSet].join("、")}` : "未禁用任何阵营";
    cnt.style.color = avoidSet.size > 0 ? "#fca5a5" : "";
  }
}

function populateModelOptionsForZone(preferredId) {
  const selModel = byId("selModel");
  if (!selModel) return;
  selModel.innerHTML = "";
  const list = brainZone === "coop" ? (coopModels.length ? coopModels : availableModels) : availableModels;
  list.forEach(item => {
    const opt = document.createElement("option");
    opt.value = item.id;
    opt.textContent = item.display_name;
    selModel.appendChild(opt);
  });
  const target = preferredId || (brainZone === "coop" ? (lastCoopModelId || lastSoloModelId) : (lastSoloModelId || lastCoopModelId));
  if (target && list.some(x => x.id === target)) {
    selModel.value = target;
  } else if (list.length > 0) {
    selModel.value = list[0].id;
  }
  if (brainZone === "coop") lastCoopModelId = selModel.value;
  else lastSoloModelId = selModel.value;
  syncCustomSelect(selModel);
}

function setBrainZone(zone, preferredModelId, opts) {
  const exclusive = document.body.classList.contains("alphaark-only");
  if (exclusive) {
    preferredModelId = ALPHAARK_MODEL_ID;
  }
  const next = !soloPackage && zone === "coop" ? "coop" : "solo";
  const fromSync = Boolean(opts && opts.fromSync);
  const skipSave = Boolean(opts && opts.skipSave);
  if (!fromSync) {
    userExplicitCoopConfigChange = true;
  }
  const selModel = byId("selModel");
  if (selModel && selModel.value) {
    if (brainZone === "coop" && isValidCoopModelId(selModel.value)) {
      lastCoopModelId = selModel.value;
    } else if (brainZone === "solo" && isValidSoloModelId(selModel.value)) {
      lastSoloModelId = selModel.value;
    }
  }
  const engine = byId("selBrain");
  if (engine) {
    if (brainZone === "solo") engine.dataset.solo = engine.value;
    if (brainZone === "coop" && next === "solo") {
      engine.value = isRuleEngine(engine.dataset.solo) ? engine.dataset.solo : "onnx";
      syncCustomSelect(engine);
    }
  }
  brainZone = next;
  const bSolo = byId("btnZoneSolo");
  const bCoop = byId("btnZoneCoop");
  if (bSolo) {
    bSolo.classList.toggle("active", next === "solo");
    bSolo.setAttribute("aria-pressed", next === "solo" ? "true" : "false");
  }
  if (bCoop) {
    bCoop.classList.toggle("active", next === "coop");
    bCoop.setAttribute("aria-pressed", next === "coop" ? "true" : "false");
  }
  const zTag = byId("brainZoneTag");
  if (zTag) {
    zTag.textContent = next === "coop" ? "联机模式" : "单人模式";
    zTag.style.color = next === "coop" ? "#fde68a" : "";
  }
  const lbl = byId("lblModelSelect");
  if (lbl) lbl.textContent = next === "coop" ? "联机通用 AI 模型" : "单人通用 AI 模型";
  if ((exclusive || next === "coop") && engine && engine.value !== "onnx") {
    engine.value = "onnx";
    syncCustomSelect(engine);
  }
  populateModelOptionsForZone(preferredModelId);
  if (!skipSave) saveCoopUiPrefs();
  onBrainChange();
}

function renderAlphaArkInlineCard() {
  const card = byId("alphaArkInlineCard");
  if (!card) return;
  const show = isAlphaArkSelected() || document.body.classList.contains("alphaark-only");
  document.body.classList.toggle("use-alphaark", show);
  card.style.display = show ? "flex" : "none";
  if (!show) return;

  const selModel = byId("selModel");
  const curId = selModel ? selModel.value : ALPHAARK_MODEL_ID;
  const isBw = curId === ALPHAARK_BLOODWOLF_ID;
  const titleEl = byId("alphaArkInlineTitle");
  const stateEl = byId("alphaArkInlineState");
  const metaEl = byId("alphaArkInlineMeta");
  const warnEl = byId("alphaArkInlineWarn");
  if (titleEl) titleEl.textContent = isBw ? "AlphaArk · 血狼电表倒转版" : "AlphaArk · 原版 CPU";
  const ecoVer = isBw ? "v0.3.0-bloodwolf-p2-speedstack" : (alphaArkMeta.economy_version || "v0.3.2");
  const plcVer = alphaArkMeta.placement_version || "v0.2.0";
  if (metaEl) metaEl.textContent = `经济 ${ecoVer} · 摆位与评分 ${plcVer}`;

  const presetConflict = Boolean(presetsState && presetsState.enabled && activePresetLive);
  document.body.classList.toggle("alphaark-conflict", presetConflict);
  const engineReady = isBw ? alphaArkMeta.bloodwolf_available : alphaArkMeta.available;
  const engineErr = isBw ? alphaArkMeta.bloodwolf_error : alphaArkMeta.error;
  const warns = [];
  if (!engineReady) {
    warns.push(`引擎不可用：${engineErr || "未检测到 AlphaArk 运行时或权重"}`);
  }
  if (presetConflict) {
    warns.push(`当前已启用预设阵容「${activePresetLive.name || "当前预设"}」：AlphaArk 不支持与预设阵容混用，请先关闭预设再启动。`);
  }
  if (stateEl) {
    if (!engineReady) {
      stateEl.textContent = "不可用";
      stateEl.style.color = "var(--danger)";
    } else if (presetConflict) {
      stateEl.textContent = "与预设冲突";
      stateEl.style.color = "var(--amber)";
    } else {
      stateEl.textContent = brainZone === "coop" ? "联机 · 就绪" : "单人 20 · 就绪";
      stateEl.style.color = "var(--accent)";
    }
  }
  if (warnEl) {
    warnEl.style.display = warns.length ? "" : "none";
    warnEl.textContent = warns.join(" ");
  }
}

function onModelChange() {
  const selModel = byId("selModel");
  userExplicitModelSelection = true;
  userExplicitCoopConfigChange = true;
  if (selModel && selModel.value) {
    if (brainZone === "coop") lastCoopModelId = selModel.value;
    else lastSoloModelId = selModel.value;
  }
  saveCoopUiPrefs();
  renderSelectedModelInfo();
}

function renderCoopInlineCard(activeModel) {
  const card = byId("coopInlineCard");
  const stats = byId("coopInlineStats");
  const badge = byId("coopInlineBadge");
  const descEl = byId("coopInlineDesc");
  if (!card) return;
  const selBrain = byId("selBrain");
  const show = brainZone === "coop" && selBrain && selBrain.value === "onnx";
  card.style.display = show ? "flex" : "none";
  if (!show) return;
  const modelId = activeModel ? activeModel.id : (byId("selModel") ? byId("selModel").value : "");
  const isBw = modelId === ALPHAARK_BLOODWOLF_ID;
  if (badge) {
    badge.textContent = isStrategyLockActive()
      ? "联机 · 人工锁定策略刷"
      : (isBw ? "联机 · 血狼电表倒转" : "联机 · 按启用顺位选策");
  }
  if (stats) {
    stats.innerHTML =
      `<div class="coop-inline-stat"><small>选奖识别</small><strong class="hi-cyan">6选项动态</strong></div>` +
      `<div class="coop-inline-stat"><small>置灰保护</small><strong class="hi-green">已开启</strong></div>` +
      `<div class="coop-inline-stat"><small>联机轮询</small><strong class="hi-amber">低延时</strong></div>` +
      `<div class="coop-inline-stat"><small>策略范围</small><strong class="hi-green">全策略直跑</strong></div>`;
  }
  if (descEl) {
    descEl.style.display = "";
    descEl.textContent = isStrategyLockActive()
      ? "已开启锁定人工策略刷。未刷到或被抢时立即暂停，绝不改选。"
      : "只尝试已启用的策略。全部不可选时停止自动确认。";
  }
  renderCoopFallbackChips(modelId);
}

function openCoopCompareDock() {
  switchDockTab("model");
  renderCoopModels();
  const el = byId("coopCompareSection");
  if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
}

function onBrainChange() {
  const selBrain = byId("selBrain");
  const brain = selBrain ? selBrain.value : "onnx";
  if (isRuleEngine(brain) && brainZone === "coop") {
    brainZone = "solo";
    const bSolo = byId("btnZoneSolo");
    const bCoop = byId("btnZoneCoop");
    if (bSolo) { bSolo.classList.add("active"); bSolo.setAttribute("aria-pressed", "true"); }
    if (bCoop) { bCoop.classList.remove("active"); bCoop.setAttribute("aria-pressed", "false"); }
    const zTag = byId("brainZoneTag");
    if (zTag) { zTag.textContent = "单人模式"; zTag.style.color = ""; }
    const lbl = byId("lblModelSelect");
    if (lbl) lbl.textContent = "单人通用 AI 模型";
    populateModelOptionsForZone();
    saveCoopUiPrefs();
  }
  const isRule = isRuleEngine(brain);
  const isCoop = brainZone === "coop" && !isRule;
  const engField = byId("fieldBrainEngine");
  if (engField) engField.style.display = isCoop ? "none" : "";
  const modelField = byId("fieldModel");
  if (modelField) modelField.style.display = isRule ? "none" : "";
  const focusField = byId("fieldRuleFocus");
  if (focusField) focusField.style.display = isRule ? "" : "none";
  renderSelectedModelInfo();
}

function renderSelectedModelInfo() {
  const selBrain = byId("selBrain");
  const selModel = byId("selModel");
  const brain = selBrain ? selBrain.value : "onnx";
  const selVal = selModel ? selModel.value : "";
  const ruleFocus = byId("selRuleFocus") ? byId("selRuleFocus").value : "";
  const box = byId("modelInfo");

  syncDecisionModeUI();
  if (!box) return;

  const dm = selectedDecisionMode();
  const dmMeta = DECISION_MODE_META[dm] || DECISION_MODE_META.model;
  const dmPill = `<span class="info-pill ${dm === "assisted" ? "is-amber" : "is-accent"}">${escHtml(dmMeta.label)}</span>`;
  const dmLine = `<div class="model-info-status ${dm === "assisted" ? "is-amber" : "is-ok"}">● ${escHtml(dmMeta.detail)}</div>`;

  if (isRuleEngine(brain)) {
    renderCoopInlineCard(null);
    renderAlphaArkInlineCard();
    const rulePref = rulePrefMap[ruleFocus] || rulePrefMap[""] || [];
    renderStrategyOptions(rulePref);
    const modeLabel = ruleFocus ? `专精阵营 · ${ruleFocus}` : "通才全自动（按 Ban 表动态择优）";
    const engineName = selBrain && selBrain.selectedOptions[0] ? selBrain.selectedOptions[0].textContent : brain;
    const hint = brain === "astra"
      ? "单人 +20 · 无需模型。按地形和敌情试摆，保留预设锁位，首领回合可重排。"
      : "单人 +20 纯规则全接管 · 无需模型。4本5精锐运营 + 奈奈V4纯规则联合摆位，保留预设锁位与在场朝向。";
    box.innerHTML = `<div>当前大脑：<b>${escHtml(engineName)}</b><span class="info-pill is-ok">纯规则引擎</span></div>
      <div>阵营策略：<b>${escHtml(modeLabel)}</b></div>
      <div>推荐策略：<b>${escHtml(rulePref.slice(0, 5).join(" / "))}</b></div>
      <div class="model-info-status is-ok">● ${escHtml(hint)}</div>`;
    return;
  }

  if (isAlphaArkModelId(selVal)) {
    const isBw = selVal === ALPHAARK_BLOODWOLF_ID;
    const activeEntry = availableModels.find(x => x.id === selVal) || coopModels.find(x => x.id === selVal);
    renderCoopInlineCard(brainZone === "coop" ? (activeEntry || { id: selVal }) : null);
    const fbIds = activeCoopFallbacks(selVal);
    const fbLabels = fbIds.slice(0, 5).map(strategyLabelById);
    renderStrategyOptions(fbLabels);
    renderAlphaArkInlineCard();
    const disp = (activeEntry && activeEntry.display_name) || (isBw ? ALPHAARK_BLOODWOLF_DISPLAY_NAME : ALPHAARK_DISPLAY_NAME);
    const ecoVer = isBw ? "v0.3.0-bloodwolf-p2-speedstack" : (alphaArkMeta.economy_version || "v0.3.2");
    const plcVer = alphaArkMeta.placement_version || "v0.2.0";
    const engineReady = isBw ? alphaArkMeta.bloodwolf_available : alphaArkMeta.available;
    const engineErr = isBw ? alphaArkMeta.bloodwolf_error : alphaArkMeta.error;
    const presetConflict = Boolean(presetsState && presetsState.enabled && activePresetLive);
    const modeTag = brainZone === "coop" ? "联机模式 · 通用引擎" : "单人 20 · 通用引擎";
    const stLine = !engineReady
      ? `<div class="model-info-status is-danger">● 引擎不可用：${escHtml(engineErr || "请检查安装状态")}</div>`
      : (presetConflict
        ? `<div class="model-info-status is-amber">● 当前已启用预设阵容，请先关闭预设再启动 AlphaArk</div>`
        : `<div class="model-info-status is-ok">● ${brainZone === "coop" ? "联机低延时 + 6选项动态选奖 + 禁误进单人" : "单人 20 难默认三选一与正常时序"}，支持画面自检与演练预览</div>`);
    const lockActive = isStrategyLockActive();
    const curStratId = String(byId("selStrategy")?.value || "").trim();
    const lockArg = lockActive && curStratId ? ` --strategy ${curStratId} --lock-strategy` : "";
    const customBucket = coopCustomFallbacks && typeof coopCustomFallbacks === "object"
      ? coopCustomFallbacks[fallbackBucketKey(selVal)]
      : null;
    const customFbArg = (brainZone === "coop" && !lockActive && Array.isArray(customBucket) && customBucket.length)
      ? ` --strategy-fallbacks ${fbIds.join(",")}`
      : "";
    const stratDesc = lockActive && curStratId
      ? `人工锁定 <b>${escHtml(strategyLabelById(curStratId))}</b>（<code translate="no">${escHtml(curStratId)}</code>，未刷到或被抢则暂停）`
      : (brainZone === "coop"
        ? `自动顺位 <b>${escHtml(fbLabels.join(" → "))}${fbIds.length > fbLabels.length ? " …" : ""}</b>`
        : (isBw
          ? `默认优先 <b>二重奏(复奏)</b>，支持全策略直跑与人工指定/锁定`
          : `默认优先 <b>二重奏(复奏)</b>，已解除复奏锁定，支持全策略直跑与人工指定/锁定`));
    box.innerHTML = `<div>当前引擎：<b>${escHtml(disp)}</b><span class="info-pill is-accent">${modeTag}</span></div>
      <div class="model-info-dim">经济决策（${escHtml(ecoVer)}）与摆位 + 评分（${escHtml(plcVer)}）；单人与联机共享通用模型池。</div>
      <div class="tnum">路由参数：<code translate="no">--brain onnx --model ${escHtml(selVal)}${brainZone === "coop" ? " --play-mode coop" : ""}${escHtml(lockArg)}${escHtml(customFbArg)}</code></div>
      <div>开局选策：${stratDesc}</div>
      ${stLine}`;
    renderCoopModels();
    return;
  }

  if (selVal === "pivot_coop" || selVal === "pivot_solo") {
    const pm = PIVOT_MODEL_META[selVal];
    const isPivotCoop = selVal === "pivot_coop";
    const poolCount = isPivotCoop
      ? coopModels.length
      : availableModels.filter(x => String(x.name || "").endsWith("_v7_grid.onnx")).length;
    renderStrategyOptions(pm.preferred_strategies || []);
    renderCoopInlineCard(isPivotCoop ? pm : null);
    renderAlphaArkInlineCard();
    const zoneTag = isPivotCoop
      ? `<span class="info-pill is-amber">4人叠层 · 动态转型接力</span>`
      : `<span class="info-pill is-accent">单人兜底 · 动态转型接力</span>`;
    const missWarn = poolCount < 10
      ? `<div class="model-info-status is-amber">提示：当前仅检测到 ${poolCount}/10 个专精模型，缺失阵营触发转型时将自动降级为聚焦规则老师。</div>`
      : "";
    box.innerHTML = `<div>当前 AI：<b>${escHtml(pm.display_name)}</b>${zoneTag}${dmPill}</div>
      <div class="model-info-dim">${escHtml(pm.desc)}</div>
      <div>阶段策略：<b>先规则抓战力 / 留对子 / 严格先上本后碰牌</b> → 拿到核心锚点自动热切对应 10 阵营专精模型 + <b>2 回合防误卖护栏</b></div>
      <div class="tnum">热切池：<b translate="no">${escHtml(pm.poolLabel)}</b>（本地已就绪 <b>${poolCount}/10</b> 个阵营 · 标识 <code translate="no">${escHtml(pm.id)}</code>）</div>
      <div>推荐策略：<b>${escHtml(pm.preferred_strategies.join(" / "))}</b></div>
      ${missWarn}
      ${dmLine}`;
    renderCoopModels();
    return;
  }

  if (selVal === "auto") {
    renderCoopInlineCard(null);
    renderAlphaArkInlineCard();
    const names = availableModels.map(x => x.display_name).join(" / ") || "默认模型";
    const firstPref = (availableModels[0] && availableModels[0].preferred_strategies) || [];
    renderStrategyOptions(firstPref);
    box.innerHTML = `<div>模式：<b>自动按本局 Ban 表选绝活</b>${dmPill}</div>
      <div>本地可用模型（${availableModels.length} 个）：<b>${escHtml(names)}</b></div>
      ${dmLine}`;
    return;
  }

  const m = (brainZone === "coop"
    ? (coopModels.find(x => x.id === selVal) || coopModels[0])
    : (availableModels.find(x => x.id === selVal) || coopModels.find(x => x.id === selVal) || availableModels[0]));
  if (!m || !m.exists) {
    renderStrategyOptions([]);
    renderCoopInlineCard(null);
    renderAlphaArkInlineCard();
    box.innerHTML = `<div class="model-info-status is-amber">当前分区暂无可用 ONNX 模型</div>
      <div>可在 <b>单人模式</b> 下选择 Astra 或奈奈，无需模型即可运行。使用 ONNX 时，请将模型放入对应的 models/ 目录。</div>`;
    renderCoopModels();
    return;
  }

  renderStrategyOptions(m.preferred_strategies || []);
  renderCoopInlineCard(brainZone === "coop" ? m : null);
  renderAlphaArkInlineCard();
  const coopTag = brainZone === "coop"
    ? `<span class="info-pill is-amber">联机模式 · 通用 AI</span>`
    : `<span class="info-pill is-accent">单人模式 · 通用 AI</span>`;
  const met = m.metrics || {};
  const coopMetricLine = "";
  const firstHtml = dm === "assisted" && m.first_choice ? `<div>出现时优先选择 <b>${escHtml(m.first_choice)}</b></div>` : "";
  const prefHtml = (m.preferred_strategies && m.preferred_strategies.length)
    ? `<div>推荐策略：<b>${escHtml(m.preferred_strategies.join(" / "))}</b></div>`
    : "";
  const detail = dm === "model" && m.model_items
    ? "保留模型的购买、刷新和结束动作。检索采购仅在规则辅助模式下启用。"
    : m.desc || m.name;
  box.innerHTML = `<div>当前 AI：<b>${escHtml(m.display_name)}</b>${coopTag}${dmPill}</div>
    <div class="model-info-dim">${escHtml(detail)}</div>
    <div class="tnum">文件：<b translate="no">${escHtml(m.id || m.name)}</b>（${escHtml(m.size_mb)}&nbsp;MB） · <b>${escHtml(m.obs_dim)}维 / ${escHtml(m.num_actions)}动作</b></div>
    ${coopMetricLine}${firstHtml}${prefHtml}
    <div class="tnum">更新时间：<b>${escHtml(m.updated_at)}</b></div>
    ${dmLine}`;
  renderCoopModels();
}

function setCoopTierFilter(tier) {
  coopTierFilter = String(tier || "all");
  document.querySelectorAll("#coopTierFilters .coop-filter-btn").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-tier") === coopTierFilter);
  });
  renderCoopModels();
}

function renderCoopModels() {
  const sBadge = byId("soloCountBadge");
  if (sBadge) sBadge.textContent = String(availableModels.length);
  const cBadge = byId("coopCountBadge");
  if (cBadge) cBadge.textContent = String(coopModels.length);
  const grid = byId("coopModelGrid");
  if (!grid) return;

  const selModel = byId("selModel");
  const selBrain = byId("selBrain");
  const curId = (selBrain && selBrain.value === "onnx" && selModel) ? selModel.value : "";

  const list = coopModels.length ? coopModels : availableModels;
  if (!list.length) {
    grid.innerHTML = `<div class="coop-empty">暂未检测到可用的最新通用 AI 模型，请检查 AlphaArk 引擎或 <code translate="no">stronghold_maa/models/</code>。</div>`;
    return;
  }

  grid.innerHTML = list.map(m => {
    const selected = curId === m.id;
    const safeIdJs = jsAttr(m.id);
    const tagTxt = isAlphaArkModelId(m.id) ? "AlphaArk 通用" : "3M 通用 ONNX";
    const fbIds = m.coop_fallback_ids || defaultFallbacksForModelId(m.id);
    const stratTxt = fbIds.slice(0, 4).map(strategyLabelById).join(" → ") || "自动识图选策";
    return `<article class="coop-card${selected ? " is-selected" : ""}" data-model-id="${escHtml(m.id)}">
      <div class="coop-card-head">
        <div class="coop-card-meta">
          <span class="coop-tier-tag coop-tier-1">单人/联机通用</span>
          <span class="coop-sub-badge tnum">${escHtml(tagTxt)}</span>
        </div>
        <div class="coop-card-title" title="${escHtml(m.display_name)}">${escHtml(m.display_name)}</div>
      </div>
      <div class="coop-desc">${escHtml(m.desc || m.name)}</div>
      <div class="coop-strats">联机策略顺位：${escHtml(stratTxt)}</div>
      <div class="coop-card-foot">
        <button type="button" class="btn btn-sm${selected ? " btn-ok" : ""}" onclick='selectCoopModel(${safeIdJs})'>${selected ? "✓ 当前已选" : "联机选用"}</button>
        <button type="button" class="btn btn-sm btn-primary" onclick='launchCoopModel(${safeIdJs}, "auto")'>联机启动托管</button>
      </div>
    </article>`;
  }).join("");
}

function selectCoopModel(modelId) {
  const list = coopModels.length ? coopModels : availableModels;
  const found = list.find(x => x.id === modelId);
  if (!found) {
    showToast("未找到对应的通用 AI 模型");
    return false;
  }
  setBrainZone("coop", found.id);
  showToast(`已切至「联机模式」：${found.display_name}`);
  return true;
}

function launchCoopModel(modelId, mode) {
  if (!selectCoopModel(modelId)) return;
  if (typeof selectMode === "function") selectMode(mode || "auto");
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (typeof startTask === "function") startTask();
}

function selectedBrainConfig() {
  const brain = byId("selBrain").value;
  const playMode = brainZone === "coop" ? "coop" : "solo";
  if (isRuleEngine(brain)) {
    const focus = byId("selRuleFocus").value;
    return {
      brain,
      play_mode: "solo",
      zone: "solo",
      coop: false,
      model_path: `${brain}:${focus || "auto"}`,
      focus_faction: focus,
    };
  }
  const modelPath = byId("selModel").value;
  const explicit = String(byId("selStrategy")?.value || "").trim();
  const lockStrategy = isStrategyLockActive();
  let fallbacks = playMode === "coop" ? activeCoopFallbacks(modelPath) : [];
  if (playMode === "coop" && explicit) {
    if (lockStrategy) {
      fallbacks = [explicit];
    } else if (!defaultFallbacksForModelId(modelPath).includes(explicit)) {
      fallbacks = [explicit, ...fallbacks.filter(sid => sid !== explicit)];
    }
  }
  if (isAlphaArkModelId(modelPath)) {
    return {
      brain,
      play_mode: playMode,
      zone: playMode,
      coop: playMode === "coop",
      model_path: modelPath,
      focus_faction: "",
      lock_strategy: lockStrategy,
      ...(fallbacks.length ? { strategy_fallbacks: fallbacks } : {}),
    };
  }
  return {
    brain,
    play_mode: playMode,
    zone: playMode,
    coop: playMode === "coop",
    model_path: modelPath,
    focus_faction: "",
    decision_mode: selectedDecisionMode(),
    lock_strategy: lockStrategy,
    ...(fallbacks.length ? { strategy_fallbacks: fallbacks } : {}),
  };
}

function validateAlphaArkStart(brainCfg) {
  const mp = String((brainCfg && brainCfg.model_path) || "").trim();
  const br = String((brainCfg && brainCfg.brain) || "").trim();
  const parts = mp.replace(/\\/g, "/").split("/").filter(Boolean).map(s => s.toLowerCase());
  const wantsAlphaArk = br.toLowerCase() === ALPHAARK_MODEL_ID
    || parts.some(s =>
      s === ALPHAARK_MODEL_ID
      || s === `${ALPHAARK_MODEL_ID}.onnx`
      || s.startsWith(`${ALPHAARK_MODEL_ID}:`)
      || s === ALPHAARK_BLOODWOLF_ID
      || s === `${ALPHAARK_BLOODWOLF_ID}.onnx`
      || s.startsWith(`${ALPHAARK_BLOODWOLF_ID}:`)
    );
  if (!wantsAlphaArk) return "";
  if (br !== "onnx") {
    return "AlphaArk 仅支持 ONNX 路由（--brain onnx --model alphaark），禁止与阵营或规则脚本混用。";
  }
  if (parts.includes("coop") || !isAlphaArkModelId(mp)) {
    return "AlphaArk 模型标识必须为精确小写 alphaark 或 alphaark_bloodwolf，不能拼接 models/ 或 .onnx 后缀。";
  }
  if (String((brainCfg && brainCfg.focus_faction) || "").trim()) {
    return "AlphaArk 不支持指定目标阵营参数，请清空后再启动。";
  }
  if (presetsState && presetsState.enabled && activePresetLive) {
    return `AlphaArk 不支持与自定义预设阵容混用，请先关闭预设「${activePresetLive.name || "当前预设"}」后再启动。`;
  }
  const ready = mp === ALPHAARK_BLOODWOLF_ID ? alphaArkMeta.bloodwolf_available : alphaArkMeta.available;
  const err = mp === ALPHAARK_BLOODWOLF_ID ? alphaArkMeta.bloodwolf_error : alphaArkMeta.error;
  if (!ready) {
    return `AlphaArk 引擎不可用：${err || "请先确认模型与运行环境已就绪"}`;
  }
  return "";
}
