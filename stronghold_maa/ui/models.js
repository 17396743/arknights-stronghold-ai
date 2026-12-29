// ── 决策大脑、通用模型池、ONNX 决策模式、AlphaArk 独立路由与避开阵营 ──

const soloPackage = document.body.dataset.soloPackage === "true";

function isHybridSelection() {
  const model = byId("selModel")?.value;
  return supportsDecisionMode() && (model === "pivot_solo" || model === "pivot_coop");
}

function isAlphaArkModelId(id) {
  return Boolean(id && (ALPHAARK_MODEL_IDS.has(String(id).trim()) ||
    availableModels.some(m => m.id === id && m.bundled)));
}

function isRuleEngine(brain) {
  return brain === "astra" || brain === "nana";
}

function isMcpEngine(brain) {
  return brain === "mcp";
}

// 只分组展示，不改 availableModels、路由候选顺位或已保存的模型 ID。
// 云端和随包名称可能不同（如“幻雨之秋”），用同一套别名归类。
const modelFamilies = [
  ["AlphaArk", /^alpha[\s_-]*ark(?=$|[^a-z])/i],
  ["MetaV3", /^(?:unified[_-])?meta[\s_-]*v?3(?=$|[^0-9])/i],
  ["UABQ-GF", /^uabq[\s_-]*gf(?=$|[^a-z])/i],
  ["Siracusa AI", /^(?:siracusa(?:[\s_-]*ai)?|victoria[_-]v\d+)(?=$|[^a-z])/i],
  ["Solo20", /^solo[\s_-]*20(?=$|[^0-9])/i],
  ["智能路由", /^(?:auto_route|智能自动路由|智能路由)/i],
  ["AlphaStronghold", /^alpha[\s_-]*stronghold(?=$|[^a-z])/i],
];

function modelFamily(model) {
  const name = String(model.display_name || model.name || "").trim().normalize("NFKC");
  const id = String(model.id || "").split(/[\\/]/).pop();
  const known = modelFamilies.find(([, match]) => match.test(name) || match.test(id));
  if (known) return known[0];
  // 新收录的项目也能按前缀聚合。保留项目名中的连字符，去掉模型版本和文件扩展名。
  const prefix = (name || id).replace(/\.(onnx|npz|genrs)$/i, "")
    .split(/[\s·_（(【/]|-(?=v?\d)/i, 1)[0];
  return prefix && prefix.length <= 32 ? prefix : "其他模型";
}

function groupModels(items, familyOf = modelFamily) {
  const groups = new Map();
  for (const item of items) {
    const label = familyOf(item);
    const key = label.toLowerCase();
    if (!groups.has(key)) groups.set(key, {label, items: []});
    groups.get(key).items.push(item);
  }
  const rank = label => {
    const index = modelFamilies.findIndex(([known]) => known === label);
    return index < 0 ? modelFamilies.length : index;
  };
  return [...groups.values()].sort((a, b) => rank(a.label) - rank(b.label));
}

function modelOptionGroups(models, title = m => m.display_name || m.name || m.id) {
  return groupModels(models).map(({label, items}) => {
    const group = document.createElement("optgroup");
    group.label = label + " · " + items.length;
    group.append(...items.map(m => new Option(title(m), m.id)));
    return group;
  });
}

function isValidModelId(id) {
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

function currentOpeningModel() {
  return byId("selBrain")?.value === "onnx" ? byId("selModel")?.value || "" : "";
}

function fixedOpeningStrategy() {
  const id = currentOpeningModel();
  if (id === SOLO20_MODEL_ID) {
    const spec = (solo20Meta.bonds || []).find(b => b.bond_id === byId("selTargetBond")?.value);
    return spec?.commanders?.length === 1 ? spec.commanders[0] : "";
  }
  return fixedOpenings[id]?.strategy_id || "";
}

function isStrategyLockActive() {
  if (fixedOpeningStrategy()) return false;
  const sel = byId("selStrategy");
  const sid = sel ? String(sel.value || "").trim() : String(preferredManualStrategy || "").trim();
  return Boolean(manualLockStrategy && sid && sid !== "auto" && sid !== "default");
}

function syncLockStrategyUI() {
  const chk = byId("chkLockStrategy");
  const lbl = byId("lockStrategyLabel");
  const sel = byId("selStrategy");
  const sid = sel ? String(sel.value || "").trim() : "";
  const paired = Boolean(fixedOpeningStrategy());
  const wrap = byId("lockStrategyWrap");
  if (wrap) wrap.hidden = paired;
  const hasExplicit = Boolean(!paired && sid && sid !== "auto" && sid !== "default");
  if (chk) {
    chk.disabled = !hasExplicit;
    chk.checked = Boolean(hasExplicit && manualLockStrategy);
  }
  if (lbl) {
    lbl.textContent = hasExplicit
      ? "锁定手选策略，不可用时暂停"
      : "手动选择开局策略后可锁定";
  }
}

function onStrategyChange() {
  if (fixedOpeningStrategy()) return;
  const sel = byId("selStrategy");
  preferredManualStrategy = sel ? String(sel.value || "").trim() : "";
  if (!preferredManualStrategy) manualLockStrategy = false;
  userExplicitCoopConfigChange = true;
  if (brainZone !== "coop" && preferredManualStrategy) {
    const picked = allStrategies.find(s => s && s.id === preferredManualStrategy);
    if (picked && picked.coop_only) {
      showToast(`${picked.name} 仅在联机模式可用`);
    }
  }
  syncLockStrategyUI();
  syncControls();
  saveCoopUiPrefs();
  renderSelectedModelInfo();
}

function onLockStrategyChange() {
  if (fixedOpeningStrategy()) return;
  const chk = byId("chkLockStrategy");
  const sel = byId("selStrategy");
  const sid = sel ? String(sel.value || "").trim() : "";
  if (!sid) {
    manualLockStrategy = false;
    if (chk) chk.checked = false;
    showToast("请先在「开局策略」中选择一个具体策略，再锁定策略");
    return;
  }
  manualLockStrategy = chk ? Boolean(chk.checked) : false;
  preferredManualStrategy = sid;
  userExplicitCoopConfigChange = true;
  syncLockStrategyUI();
  syncControls();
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
      allowModelHandoff: byId("chkModelHandoff").checked, modelPriority,
      manualLockStrategy: Boolean(manualLockStrategy),
      preferredManualStrategy: String(preferredManualStrategy || ""),
      lastModelId: String(lastModelId || ""),
    };
    localStorage.setItem(COOP_UI_STORAGE_KEY, JSON.stringify(payload));
  } catch (_e) {
    // 忽略私密模式或受限环境下的 localStorage 写入异常
  }
}

function loadCoopUiPrefs(saved) {
  try {
    if (!saved && typeof localStorage === "undefined") return;
    const parsed = saved || JSON.parse(localStorage.getItem(COOP_UI_STORAGE_KEY) || "null");
    if (!parsed || typeof parsed !== "object") return;
    if (!soloPackage && parsed.brainZone === "coop") {
      brainZone = "coop";
    } else if (parsed.brainZone === "solo") {
      brainZone = "solo";
    }
    if (typeof parsed.preferredManualStrategy === "string") {
      preferredManualStrategy = parsed.preferredManualStrategy.trim();
    }
    byId("chkModelHandoff").checked = parsed.allowModelHandoff !== false;
    if (Array.isArray(parsed.modelPriority)) modelPriority = parsed.modelPriority.slice(0, 3);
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
    // Migrate a split preference once, preferring the last active mode.
    const legacy = brainZone === "coop"
      ? [parsed.lastCoopModelId, parsed.lastSoloModelId]
      : [parsed.lastSoloModelId, parsed.lastCoopModelId];
    const ids = [parsed.lastModelId, ...legacy]
      .filter(id => typeof id === "string" && id.trim()).map(id => id.trim());
    if (ids.length) lastModelId = ids.find(isValidModelId) || ids[0];
  } catch (_e) {
    // 忽略损坏的本地持久化内容
  }
}

function syncCoopConfigFromStatus(cfg, isRunning) {
  if (!cfg || typeof cfg !== "object" || !Object.keys(cfg).length) return;
  // 抓一帧只提交设备和对局模式，服务端填充的默认模型等不能覆盖开局选择。
  if (cfg.mode === "check") return;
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
  if (isRunning && typeof setPerceptionMode === "function" && (cfg.perception_mode === "packet_fast" || cfg.perception_mode === "ocr")) {
    setPerceptionMode(cfg.perception_mode, { skipSave: true, silent: true });
  }
  if (isRunning && typeof cfg.packet_source === "string") {
    const pktInp = byId("inpPacketSource");
    if (pktInp && document.activeElement !== pktInp) pktInp.value = cfg.packet_source;
  }
  if (isRunning && !fixedOpenings[cfgModel] && cfgModel !== SOLO20_MODEL_ID
      && typeof cfg.strategy_id === "string" && cfg.strategy_id.trim()) {
    preferredManualStrategy = cfg.strategy_id.trim();
    manualLockStrategy = Boolean(cfg.lock_strategy);
    syncLockStrategyUI();
  }
  if (cfgModel && isRunning) {
    // 已结束的旧任务不能覆盖本地已取消的备选策略。
    const bucket = fallbackBucketKey(cfgModel);
    if (!Boolean(cfg.lock_strategy) && Array.isArray(cfg.strategy_fallbacks) && cfg.strategy_fallbacks.length) {
      const base = defaultFallbacksForModelId(cfgModel);
      const allowed = knownStrategyIdSet(cfgModel);
      const seen = new Set();
      const cleaned = [];
      cfg.strategy_fallbacks.forEach(item => {
        const sid = String(item || "").trim();
        if (sid && allowed.has(sid) && !seen.has(sid)) {
          seen.add(sid);
          cleaned.push(sid);
        }
      });
      if (cleaned.length) {
        const baseSet = new Set(base);
        const cleanedSet = new Set(cleaned);
        const orderedDefaults = base.filter(x => cleanedSet.has(x));
        const orderedExtras = cleaned.filter(x => !baseSet.has(x));
        coopCustomFallbacks[bucket] = [...orderedDefaults, ...orderedExtras];
      }
    }
  }
  const selBrain = byId("selBrain");
  if (selBrain && (isRuleEngine(cfgBrain) || isMcpEngine(cfgBrain) || cfgBrain === "onnx")) {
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
  const seed = defaultCoopFallbacks[id] || defaultCoopFallbacks.onnx || [];
  const other = allStrategies.filter(s => s?.id).sort((a, b) =>
    Number(a.type !== "passive") - Number(b.type !== "passive") || a.sort_id - b.sort_id
  );
  const known = new Set(other.map(s => s.id));
  return [...new Set([...seed, ...known])].filter(sid => !known.size || known.has(sid));
}

function knownStrategyIdSet(modelId) {
  const known = new Set();
  if (Array.isArray(allStrategies) && allStrategies.length) {
    allStrategies.forEach(s => {
      if (s && s.id) known.add(String(s.id).trim());
    });
  }
  defaultFallbacksForModelId(modelId).forEach(sid => {
    const clean = String(sid || "").trim();
    if (clean) known.add(clean);
  });
  return known;
}

function activeCoopFallbacks(modelId) {
  const id = String(modelId || "").trim();
  const base = defaultFallbacksForModelId(id);
  const bucket = fallbackBucketKey(id);
  const custom = coopCustomFallbacks && typeof coopCustomFallbacks === "object" && !Array.isArray(coopCustomFallbacks)
    ? coopCustomFallbacks[bucket]
    : null;
  if (!Array.isArray(custom) || !custom.length) return base;
  const hasCatalog = Array.isArray(allStrategies) && allStrategies.length > 0;
  const allowed = hasCatalog ? knownStrategyIdSet(id) : null;
  const seen = new Set();
  const filtered = [];
  custom.forEach(item => {
    const sid = String(item || "").trim();
    if (!sid || !sid.startsWith("band_") || seen.has(sid)) return;
    if (allowed && !allowed.has(sid)) return;
    seen.add(sid);
    filtered.push(sid);
  });
  return filtered.length ? filtered : base;
}

function resetCoopFallbacks() {
  const selModel = byId("selModel");
  const modelId = selModel ? selModel.value : "";
  const bucket = fallbackBucketKey(modelId);
  if (coopCustomFallbacks && typeof coopCustomFallbacks === "object") {
    delete coopCustomFallbacks[bucket];
  }
  if (fixedOpenings[modelId]) syncOpeningRouteUI();
  userExplicitCoopConfigChange = true;
  saveCoopUiPrefs();
  renderSelectedModelInfo();
}

function toggleCoopFallbackStrategy(sid) {
  const targetSid = String(sid || "").trim();
  if (!targetSid) return;
  const selModel = byId("selModel");
  const modelId = selModel ? selModel.value : "";
  const base = defaultFallbacksForModelId(modelId);
  if (!base.includes(targetSid) || isStrategyLockActive()) return;
  const cur = new Set(activeCoopFallbacks(modelId));
  if (cur.has(targetSid)) {
    if (fixedOpenings[modelId]?.strategy_id === targetSid) return;
    if (cur.size <= 1) {
      showToast("至少保留 1 个备选策略");
      return;
    }
    cur.delete(targetSid);
    if (!fixedOpenings[modelId] && preferredManualStrategy === targetSid) preferredManualStrategy = "";
  } else {
    cur.add(targetSid);
  }
  coopCustomFallbacks[fallbackBucketKey(modelId)] = base.filter(sid => cur.has(sid));
  if (fixedOpenings[modelId]) syncOpeningRouteUI();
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
    band_pepe: "博学多通(佩佩)",
    band_bond: "团伙行动(贾维)",
  };
  return fallbackNames[sid] || sid;
}

function strategyMatchesPrefToken(s, token) {
  if (!s || !token) return false;
  const p = String(token).trim();
  if (!p) return false;
  if (p === s.id) return true;
  const fullName = String(s.name || "").trim();
  if (fullName && (p.includes(fullName) || fullName.includes(p))) return true;
  const sBase = String(s.strategy_name || fullName.split(/[（(]/)[0] || "").trim();
  const pBase = p.split(/[（(]/)[0].trim();
  return Boolean(sBase && pBase && sBase === pBase);
}

function strategySortKey(s, fallbackIdx) {
  if (s && s.sort_id !== undefined && s.sort_id !== null && s.sort_id !== "") {
    const n = Number(s.sort_id);
    if (Number.isFinite(n)) return n;
  }
  return 10000 + fallbackIdx;
}

function strategyOptionText(s, opts) {
  const isPref = Boolean(opts && opts.isPref);
  const markCoopOnly = Boolean(opts && opts.markCoopOnly);
  const baseName = String((s && s.name) || strategyLabelById(s && s.id));
  const coopSuffix = (markCoopOnly && s && s.coop_only) ? " · 仅联机" : "";
  return `${isPref ? "⭐ " : ""}${baseName}${coopSuffix}`;
}

function populateGroupedStrategySelect(sel, strategies, opts) {
  if (!sel) return;
  const placeholder = (opts && opts.placeholder !== undefined) ? String(opts.placeholder) : "";
  const prefList = Array.isArray(opts && opts.prefList) ? opts.prefList : [];
  const markCoopOnly = Boolean(opts && opts.markCoopOnly);
  const seenIds = new Set();
  const list = [];
  (Array.isArray(strategies) ? strategies : []).forEach(s => {
    const sid = String((s && s.id) || "").trim();
    if (!sid || seenIds.has(sid)) return;
    seenIds.add(sid);
    list.push(s);
  });

  sel.innerHTML = "";
  if (placeholder) {
    const phOpt = document.createElement("option");
    phOpt.value = "";
    phOpt.textContent = placeholder;
    sel.appendChild(phOpt);
  }

  const indexed = list.map((s, idx) => ({ s, sortKey: strategySortKey(s, idx), idx }));
  const bySort = (a, b) => (a.sortKey - b.sortKey) || (a.idx - b.idx);

  const prefEntries = [];
  const coreEntries = [];
  const passiveEntries = [];
  const activeEntries = [];

  indexed.forEach(entry => {
    const s = entry.s;
    const prefIdx = prefList.length ? prefList.findIndex(tok => strategyMatchesPrefToken(s, tok)) : -1;
    if (prefIdx >= 0) {
      prefEntries.push({ ...entry, prefIdx });
      return;
    }
    const linkedCov = String(s.linked_cov || "").trim();
    if (linkedCov) {
      coreEntries.push(entry);
    } else if (s.type === "active" || s.type === "hybrid") {
      activeEntries.push(entry);
    } else {
      passiveEntries.push(entry);
    }
  });

  prefEntries.sort((a, b) => (a.prefIdx - b.prefIdx) || bySort(a, b));
  coreEntries.sort(bySort);
  passiveEntries.sort(bySort);
  activeEntries.sort(bySort);

  const groups = [
    { label: "推荐优先", entries: prefEntries, isPref: true },
    { label: "核心阵营策略", entries: coreEntries, isPref: false },
    { label: "通用被动策略", entries: passiveEntries, isPref: false },
    { label: "通用主动/混合策略", entries: activeEntries, isPref: false },
  ];

  groups.forEach(g => {
    if (!g.entries.length) return;
    const og = document.createElement("optgroup");
    og.label = g.label;
    g.entries.forEach(({ s }) => {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = strategyOptionText(s, { isPref: g.isPref, markCoopOnly });
      og.appendChild(opt);
    });
    sel.appendChild(og);
  });
}

function renderCoopFallbackChips(modelId) {
  const box = byId("coopFallbackChips");
  if (!box) return;
  const base = defaultFallbacksForModelId(modelId);
  const active = activeCoopFallbacks(modelId);
  const filter = byId("strategyFilter").value.trim().toLowerCase();
  const labels = new Map(allStrategies.map(s => [s.id, s]));
  const locked = isStrategyLockActive();
  byId("coopFallbackTitle").textContent = locked
    ? "已锁定 · " + strategyLabelById(byId("selStrategy").value)
    : "备选策略 · 已启用 " + active.length + " / " + base.length;
  const frag = document.createDocumentFragment();
  for (const sid of base) {
    const s = labels.get(sid);
    const label = strategyLabelById(sid);
    if (filter && ![sid, label, s?.initiator].join(" ").toLowerCase().includes(filter)) continue;
    const btn = document.createElement("button");
    btn.type = "button";
    const rank = active.indexOf(sid);
    const manual = ["active", "hybrid"].includes(s?.type) && sid !== "band_closeout" &&
        !(sid === "band_gain" && modelId === SIRACUSA_V23_ID);
    btn.className = "chip" + (rank < 0 ? "" : " active");
    const required = fixedOpenings[modelId]?.strategy_id === sid;
    btn.disabled = locked || (required && rank >= 0);
    btn.dataset.strategy = sid;
    btn.setAttribute("aria-pressed", String(rank >= 0));
    btn.textContent = (required ? "固定 · " : rank === 0 ? "首选 · " : "") + label + (manual ? " · 手动" : "") +
        (s?.coop_only ? " · 仅联机" : "");
    btn.title = [sid, rank < 0 ? "已停用" : "顺位 " + (rank + 1), s?.description].filter(Boolean).join("  ");
    btn.onclick = () => toggleCoopFallbackStrategy(sid);
    frag.appendChild(btn);
  }
  if (!frag.childNodes.length) frag.append("没有匹配的策略");
  box.replaceChildren(frag);
}

function supportsDecisionMode() {
  const selBrain = byId("selBrain");
  const brain = selBrain ? selBrain.value : "onnx";
  if (isRuleEngine(brain) || isMcpEngine(brain)) return false;
  if ([AUTO_ROUTE_ID, SOLO20_MODEL_ID].includes(byId("selModel")?.value)) return false;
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

function syncAutoModeHint() {
  const hint = document.querySelector('[data-mode="auto"] small');
  if (!hint) return;
  const strictModel = isOnnxPureModelMode() || isAlphaArkSelected() || document.body.classList.contains("alphaark-only");
  hint.textContent = byId("chkForceContinue")?.checked
    ? "遇障强制继续"
    : strictModel ? "异常时暂停" : "异常自动恢复";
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

  syncAutoModeHint();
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
      manualNote.textContent = "可随时手动接管。装备优先名单不参与模型动作。自动选奖和悬赏由选奖开关单独控制。";
      manualNote.className = "context-note is-passive";
    } else if (isAssisted) {
      manualNote.hidden = false;
      manualNote.textContent = "规则辅助下，自动穿装、选策、选奖和装备优先名单均按下方设置执行。";
      manualNote.className = "context-note is-active";
    } else {
      manualNote.hidden = true;
    }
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
  const pinned = fixedOpeningStrategy();
  // A model requirement must never overwrite the player's last manual choice.
  const oldStrat = String((!selStrat.dataset.pinned && selStrat.value) || preferredManualStrategy || "").trim();
  selStrat.disabled = Boolean(pinned);
  if (pinned) {
    selStrat.dataset.pinned = pinned;
    selStrat.replaceChildren(new Option("固定 · " + strategyLabelById(pinned), pinned));
    syncLockStrategyUI();
    syncCustomSelect(selStrat);
    return;
  }
  delete selStrat.dataset.pinned;
  const selModel = byId("selModel");
  const curModelId = selModel ? selModel.value : "";
  const prefList = Array.isArray(prefNames) ? prefNames : [];
  const useFallbacks = byId("selBrain").value === "onnx" && !manualLockStrategy && curModelId !== SOLO20_MODEL_ID;
  const enabled = useFallbacks ? new Set(activeCoopFallbacks(curModelId)) : null;
  const defaults = new Set(defaultFallbacksForModelId(curModelId));
  const canSelect = sid => !enabled || enabled.has(sid) || !defaults.has(sid);
  const soloSpec = curModelId === SOLO20_MODEL_ID && byId("selBrain")?.value === "onnx"
    ? (solo20Meta.bonds || []).find(item => item.bond_id === byId("selTargetBond")?.value) : null;
  const visibleStrategies = allStrategies.filter(s => s && s.id && canSelect(s.id)
    && (!soloSpec || soloSpec.commanders.includes(s.id)));
  const autoLabel = enabled ? "按备选顺位选策" : "自动识图选策";
  populateGroupedStrategySelect(selStrat, visibleStrategies, {
    placeholder: autoLabel,
    prefList,
    markCoopOnly: brainZone !== "coop",
  });
  const selectableIds = new Set(visibleStrategies.map(s => s.id));
  if (oldStrat && selectableIds.has(oldStrat)) {
    selStrat.value = oldStrat;
    preferredManualStrategy = oldStrat;
  } else {
    selStrat.value = "";
    if (!oldStrat) preferredManualStrategy = "";
  }
  syncLockStrategyUI();
  syncCustomSelect(selStrat);
}

function renderEdStrategyOptions() {
  const edStrat = byId("edStrategyId");
  if (!edStrat) return;
  const oldEdS = String(edStrat.value || "").trim();
  populateGroupedStrategySelect(edStrat, allStrategies, {
    placeholder: "保持当前/不修改",
    prefList: [],
    markCoopOnly: brainZone !== "coop",
  });
  if (oldEdS && [...edStrat.options].some(o => o.value === oldEdS)) {
    edStrat.value = oldEdS;
  } else {
    edStrat.value = "";
  }
  syncCustomSelect(edStrat);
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
  const list = availableModels;
  selModel.replaceChildren(...modelOptionGroups(list));
  const target = isValidModelId(preferredId) ? preferredId : lastModelId;
  if (target && list.some(x => x.id === target)) {
    selModel.value = target;
  } else if (list.length > 0) {
    selModel.value = list[0].id;
  }
  if (selModel.value) lastModelId = selModel.value;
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
  if (isValidModelId(selModel?.value)) lastModelId = selModel.value;
  const engine = byId("selBrain");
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
  const lbl = byId("lblModelSelect");
  if (lbl) lbl.textContent = "基础模型";
  byId("zoneNote").textContent = next === "coop"
    ? "从联合模拟大厅搜寻队友。旁观时不操作。"
    : "从单人大厅开始。局内自动识别奖励选项。";
  if (exclusive && engine && engine.value !== "onnx") {
    engine.value = "onnx";
    syncCustomSelect(engine);
  }
  populateModelOptionsForZone(preferredModelId);
  renderEdStrategyOptions();
  if (!skipSave) saveCoopUiPrefs();
  onBrainChange();
}

// 所有入口共用一次型号映射，缺失的新权重不能借用原版的就绪状态。
function alphaArkEngineStatus(id) {
  if (availableModels.some(m => m.id === id && m.bundled)) return {available:true, error:""};
  let prefix = "";
  if (id === ALPHAARK_STABLE_ID) prefix = "stable_";
  else if (id === ALPHAARK_BLOODWOLF_ID) prefix = "bloodwolf_";
  else if (isMetaV3Model(id) || id === RAIN_ID || id === ALPHAARK_CARRY_V2_ID || id === ALPHAARK_CARRY_V23_ID || CARRY_V4.has(id) || COMMUNITY_NATIVE_META.has(id)) {
    prefix = id + "_";
  }
  return {
    available: Boolean(alphaArkMeta[prefix + "available"]),
    error: alphaArkMeta[prefix + "error"] || "",
  };
}

function alphaArkVersions(id) {
  if (CARRY_V4.has(id)) {
    const version = CARRY_V4.get(id).version;
    return ["v0.3.2-carry-" + version, "v0.2.0-carry-" + version];
  }
  if (COMMUNITY_NATIVE_META.has(id)) {
    const cm = COMMUNITY_NATIVE_META.get(id);
    return [cm.econ, cm.placement];
  }
  if (id === ALPHAARK_CARRY_V23_ID) return ["v0.3.2-carry-v2.3-IT64", "v0.2.0-carry-v2.3-IT64"];
  if (id === ALPHAARK_CARRY_V2_ID) return ["v0.3.2-carry-v2-999L", "v0.2.0-carry-v2-stable"];
  if (id === ALPHAARK_STABLE_ID) return [
    alphaArkMeta.stable_economy_version || "v0.3.0",
    alphaArkMeta.stable_placement_version || "v0.1.0-stable"
  ];
  if (id === ALPHAARK_BLOODWOLF_ID) return ["v0.3.0-bloodwolf-p2-speedstack", "v0.1.0"];
  if (id === RAIN_ID) return ["hs-iter5 · 999 层", "v0.2.0"];
  if (id === "alphaark_damaztic") return ["v0.3.0-bloodwolf-damaztic", "v0.1.0"];
  return [alphaArkMeta.economy_version || "v0.3.2", alphaArkMeta.placement_version || "v0.2.0"];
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
  const isStable = curId === ALPHAARK_STABLE_ID;
  const v4 = CARRY_V4.get(curId);
  const cm = COMMUNITY_NATIVE_META.get(curId);
  const isCarryV2 = curId === ALPHAARK_CARRY_V2_ID;
  const isUni = isMetaV3Model(curId);
  const isCarry = curId === UNIFIED_CARRY_ID;
  const titleEl = byId("alphaArkInlineTitle");
  const stateEl = byId("alphaArkInlineState");
  const metaEl = byId("alphaArkInlineMeta");
  const warnEl = byId("alphaArkInlineWarn");
  if (titleEl) {
    titleEl.textContent = v4 ? v4.name : cm ? cm.name : curId === ALPHAARK_CARRY_V23_ID ? "AlphaArk · 四策略兜底 V2.3 IT64" : curId === RAIN_ID ? RAIN_TITLE : isUni
      ? (isCarry ? "MetaV3 · 兜底版 V6.1" : "MetaV3 · 血狼版（上限）")
      : (isCarryV2 ? "AlphaArk · 原版999层兜底V2" : (isBw ? "AlphaArk · 血狼电表倒转版" : (isStable ? "AlphaArk · 原版低换位 CPU" : "AlphaArk · 原版 CPU")));
  }
  const [ecoVer, plcVer] = isCarry ? ["V6.1 IT24", "V6.1 IT24"]
      : isUni ? ["Unified-3.19M-MetaV3", "Unified-SHGENRS4-MetaV3"] : alphaArkVersions(curId);
  if (metaEl) {
    metaEl.textContent = v4 ? v4.note : cm ? cm.note : curId === ALPHAARK_CARRY_V23_ID
      ? "复奏 / 阿米娅 / 私募基金 / 重点监护 · 999 层"
      : isUni
      ? (isCarry ? "IT24 · 推荐复奏 / 阿米娅 · 999 层" : "原通用权重 · 固定血狼版 · 999 层")
      : (isCarryV2
        ? "原版双网 GELU · 终极模拟3倍波 V2 IT20 · 999 层"
        : (isStable
          ? `经济 ${ecoVer} · 低换位摆位 ${plcVer} · 评分 v0.1.0`
          : (isBw ? `经济 ${ecoVer} · 摆位与评分 ${plcVer}` : `经济 ${ecoVer} · 摆位 ${plcVer} · 评分 v0.1.0`)));
  }

  const bundled = availableModels.find(m => m.id === curId && m.bundled);
  if (bundled) {
    titleEl.textContent = bundled.display_name;
    metaEl.textContent = bundled.desc;
  }
  const presetConflict = Boolean(presetsState && presetsState.enabled && activePresetLive);
  document.body.classList.toggle("alphaark-conflict", presetConflict);
  const { available: engineReady, error: engineErr } = alphaArkEngineStatus(curId);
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
      stateEl.textContent = "已就绪";
      stateEl.style.color = "var(--ok)";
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
    lastModelId = selModel.value;
  }
  syncOpeningRouteUI();
  saveCoopUiPrefs();
  renderSelectedModelInfo();
}

function onTargetBondChange() {
  syncOpeningRouteUI();
  renderSelectedModelInfo();
  setTimeout(saveLaunchChoices, 0);
}

function onRouteFallbackChange() {
  setTimeout(saveLaunchChoices, 0);
}

function syncOpeningRouteUI() {
  const row = byId("openingRouteRow");
  const fieldBond = byId("fieldTargetBond");
  const selBond = byId("selTargetBond");
  const fieldFb = byId("fieldRouteFallback");
  const selFb = byId("selRouteFallbackModel");
  const hint = byId("routeHintBanner");
  const brain = byId("selBrain")?.value || "onnx";
  const modelId = byId("selModel")?.value || "";
  const showRoute = brain === "onnx";
  if (row) row.hidden = !showRoute;
  if (!showRoute) {
    if (hint) hint.hidden = true;
    return;
  }

  const isAuto = modelId === AUTO_ROUTE_ID;
  const isSolo20 = modelId === SOLO20_MODEL_ID;
  const fixed = fixedOpenings[modelId];
  const bondName = fixed && (coreBondCatalog.find(b => b.id === fixed.bond_id)?.name || fixed.bond_id);

  if (fieldFb) fieldFb.hidden = !isAuto;
  if (fieldBond) fieldBond.hidden = isAuto;

  if (selFb && isAuto) {
    const prevFb = selFb.value;
    const candidates = (availableModels || []).filter(m =>
      m && m.id && m.route_fallback === true
    );
    selFb.replaceChildren(...modelOptionGroups(candidates));
    if (candidates.length) {
      if (prevFb && candidates.some(m => m.id === prevFb)) selFb.value = prevFb;
      else if (candidates.some(m => m.id === "metav3_split_d2")) selFb.value = "metav3_split_d2";
    }
    syncCustomSelect(selFb);
  }

  if (selBond) {
    // A specialist's forced bond is not a manual preference for general weights.
    const scope = (isAuto || isSolo20 || fixed) ? modelId : "general";
    if (selBond.dataset.routeScope === "general") selBond.dataset.generalBond = selBond.value;
    const prev = selBond.dataset.routeScope === scope ? selBond.value
      : scope === "general" ? selBond.dataset.generalBond || "" : "";
    selBond.disabled = Boolean(fixed);
    selBond.dataset.routeScope = scope;
    selBond.innerHTML = "";
    if (isSolo20) {
      const installed = (solo20Meta.bonds || []).filter(b => b.installed);
      if (!installed.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "尚未导入 Solo20 权重";
        selBond.appendChild(opt);
      } else {
        installed.forEach(b => {
          const opt = document.createElement("option");
          opt.value = b.bond_id;
          opt.textContent = `${b.bond_name}（Solo20）`;
          selBond.appendChild(opt);
        });
        selBond.value = installed.some(b => b.bond_id === prev) ? prev : installed[0].bond_id;
      }
    } else if (fixed) {
      selBond.appendChild(new Option("固定保留 · " + bondName, fixed.bond_id));
    } else {
      const autoOpt = document.createElement("option");
      autoOpt.value = "";
      autoOpt.textContent = "自动（模型决定）";
      selBond.appendChild(autoOpt);
      (coreBondCatalog || []).forEach(b => {
        const opt = document.createElement("option");
        opt.value = b.id;
        opt.textContent = b.name;
        selBond.appendChild(opt);
      });
      if (prev && Array.from(selBond.options).some(o => o.value === prev)) selBond.value = prev;
    }
    syncCustomSelect(selBond);
  }

  if (hint) {
    if (isAuto) {
      hint.textContent = brainZone === "coop"
        ? "确认叙拉古可用时优先选 V23 和铃兰。被禁或信息不足时使用备选模型。"
        : "1/3 简报优先保留叙拉古，选 V23 和铃兰。两组均被禁时使用备选模型。";
      hint.hidden = false;
    } else if (fixed) {
      hint.textContent = activeCoopFallbacks(modelId).includes(fixed.strategy_id)
        ? "固定搭配被禁或被队友选走时，按换模设置处理。"
        : "固定策略已停用，请在备选中重新启用，或切换模型。";
      hint.hidden = false;
    } else if (isSolo20) {
      const curBond = selBond?.value || "";
      const info = (solo20Meta.bonds || []).find(b => b.bond_id === curBond);
      hint.textContent = info
        ? `Solo20 · ${info.bond_name}：${brainZone === "coop" ? "请确认本局可用该盟约" : "开局自动保留该主盟约"}，自选编队建议携带 ${info.squad_picks.join(" / ")}。`
        : "Solo20：请在模型库导入至少一份 solo20-*.onnx 权重后再启动。";
      hint.hidden = false;
    } else {
      hint.hidden = true;
    }
  }
}

function renderCoopInlineCard(activeModel) {
  const card = byId("coopInlineCard");
  const descEl = byId("coopInlineDesc");
  if (!card) return;
  const selBrain = byId("selBrain");
  const modelId = activeModel?.id || byId("selModel")?.value || "";
  const show = selBrain?.value === "onnx" && modelId !== SOLO20_MODEL_ID;
  byId("handoffWrap").hidden = !show || (modelId !== AUTO_ROUTE_ID && !weightIndex.bases[modelId]);
  byId("chkModelHandoff").disabled = isStrategyLockActive();
  card.style.display = show ? "" : "none";
  if (!show) return;
  if (descEl) {
    descEl.textContent = isStrategyLockActive()
      ? "锁定期间不自动改选"
      : fixedOpenings[modelId] ? "其他策略仅在换用兼容模型时生效"
      : "只尝试已启用的策略，均不可选时暂停确认";
  }
  renderCoopFallbackChips(modelId);
}

function onBrainChange() {
  const selBrain = byId("selBrain");
  const brain = selBrain ? selBrain.value : "onnx";
  const isRule = isRuleEngine(brain);
  const isMcp = isMcpEngine(brain);
  const modelField = byId("fieldModel");
  if (modelField) modelField.style.display = (isRule || isMcp) ? "none" : "";
  const focusField = byId("fieldRuleFocus");
  if (focusField) focusField.style.display = isRule ? "" : "none";
  const mcpCard = byId("mcpInlineCard");
  if (mcpCard) {
    mcpCard.hidden = !isMcp;
    if (isMcp && typeof refreshMcpStatus === "function") {
      showExternalSummary();
      refreshMcpStatus();
    }
  }
  if (typeof syncOpeningRouteUI === "function") syncOpeningRouteUI();
  renderSelectedModelInfo();
}

function renderSelectedModelInfo() {
  syncWeights();
  syncControls();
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

  if (isMcpEngine(brain)) {
    renderCoopInlineCard(null);
    renderAlphaArkInlineCard();
    renderStrategyOptions([]);
    if (externalProvider === "api") {
      box.textContent = "API 直连 · 仅接受本步合法动作，局面变化或超时时停止执行。";
      return;
    }
    box.innerHTML = `<div>当前大脑：<b>外部大模型 MCP 接管</b><span class="info-pill is-accent">stdio JSON-RPC 2.0</span></div>
      <div>接入方式：支持 <b>Claude Code / Codex / Antigravity</b> 通过本机私密桥接长轮询决策</div>
      <div class="model-info-status is-ok">● 内置干员/盟约/敌怪/装备图鉴、本地 BM25 攻略检索与实战模拟器方案推演（evaluate_lineup）。</div>`;
    return;
  }
  if (isRuleEngine(brain)) {
    renderCoopInlineCard(null);
    renderAlphaArkInlineCard();
    const rulePref = rulePrefMap[ruleFocus] || rulePrefMap[""] || [];
    renderStrategyOptions(rulePref);
    const modeLabel = ruleFocus ? `专精阵营 · ${ruleFocus}` : "通才全自动（按 Ban 表动态择优）";
    const engineName = selBrain && selBrain.selectedOptions[0] ? selBrain.selectedOptions[0].textContent : brain;
    const hint = brain === "astra"
      ? "无需权重。按地形和敌情试摆，保留预设锁位，首领回合可重排。"
      : "纯规则全接管，无需权重。4本5精锐运营 + 奈奈V4纯规则联合摆位，保留预设锁位与在场朝向。";
    box.innerHTML = `<div>当前大脑：<b>${escHtml(engineName)}</b><span class="info-pill is-ok">纯规则引擎</span></div>
      <div>阵营策略：<b>${escHtml(modeLabel)}</b></div>
      <div>推荐策略：<b>${escHtml(rulePref.slice(0, 5).join(" / "))}</b></div>
      <div class="model-info-status is-ok">● ${escHtml(hint)}</div>`;
    return;
  }

  if (selVal === AUTO_ROUTE_ID || selVal === SOLO20_MODEL_ID) {
    renderCoopInlineCard(null);
    renderAlphaArkInlineCard();
    renderStrategyOptions([]);
    const selected = (availableModels || []).find(m => m.id === selVal);
    box.innerHTML = '<div><b>' + escHtml(selected?.display_name || selVal) + '</b></div>'
      + '<div class="model-info-status is-ok">' + escHtml(selected?.desc || "") + '</div>';
    return;
  }

  if (isAlphaArkModelId(selVal)) {
    const isBw = selVal === ALPHAARK_BLOODWOLF_ID;
    const isStable = selVal === ALPHAARK_STABLE_ID;
    const isCarryV2 = selVal === ALPHAARK_CARRY_V2_ID;
    const isUni = isMetaV3Model(selVal);
    const isCarry = selVal === UNIFIED_CARRY_ID;
    const activeEntry = availableModels.find(x => x.id === selVal);
    const fbIds = activeCoopFallbacks(selVal);
    const fbLabels = fbIds.slice(0, 5).map(strategyLabelById);
    renderStrategyOptions(fbLabels);
    renderCoopInlineCard(activeEntry || { id: selVal });
    renderAlphaArkInlineCard();
    const disp = (activeEntry && activeEntry.display_name) || (selVal === RAIN_ID && RAIN_TITLE)
      || CARRY_V4.get(selVal)?.name
      || COMMUNITY_NATIVE_META.get(selVal)?.name
      || (selVal === ALPHAARK_CARRY_V23_ID && ALPHAARK_CARRY_V23_DISPLAY_NAME)
      || (isUni ? (isCarry ? UNIFIED_CARRY_DISPLAY_NAME : UNIFIED_METAV3_DISPLAY_NAME) : (isCarryV2 ? ALPHAARK_CARRY_V2_DISPLAY_NAME : (isBw ? ALPHAARK_BLOODWOLF_DISPLAY_NAME : (isStable ? ALPHAARK_STABLE_DISPLAY_NAME : ALPHAARK_DISPLAY_NAME))));
    const [ecoVer, plcVer] = isCarry ? ["V6.1 IT24", "V6.1 IT24"]
      : isUni ? ["Unified-3.19M-MetaV3", "Unified-SHGENRS4-MetaV3"] : alphaArkVersions(selVal);
    const { available: engineReady, error: engineErr } = alphaArkEngineStatus(selVal);
    const presetConflict = Boolean(presetsState && presetsState.enabled && activePresetLive);
    const modeTag = "单人/联机通用";
    const stLine = !engineReady
      ? `<div class="model-info-status is-danger">● 引擎不可用：${escHtml(engineErr || "请检查安装状态")}</div>`
      : (presetConflict
        ? `<div class="model-info-status is-amber">● 当前已启用预设阵容，请先关闭预设再启动 AlphaArk</div>`
        : `<div class="model-info-status is-ok">● ${brainZone === "coop" ? "联机低延时 + 6选项动态选奖 + 禁误进单人" : "单人 20 难默认三选一与正常时序"}，支持画面自检与演练预览</div>`);
    const lockActive = isStrategyLockActive();
    const curStratId = String(byId("selStrategy")?.value || "").trim();
    const fixed = fixedOpenings[selVal];
    const lockArg = fixed ? ` --target-bond ${fixed.bond_id} --strategy ${fixed.strategy_id}`
      : lockActive && curStratId ? ` --strategy ${curStratId} --lock-strategy` : "";
    const customBucket = coopCustomFallbacks && typeof coopCustomFallbacks === "object"
      ? coopCustomFallbacks[fallbackBucketKey(selVal)]
      : null;
    const customFbArg = (!lockActive && Array.isArray(customBucket) && customBucket.length)
      ? ` --strategy-fallbacks ${fbIds.join(",")}`
      : "";
    const recommendations = activeEntry?.preferred_strategies?.length
      ? activeEntry.preferred_strategies : fbLabels.slice(0, 2);
    const stratDesc = fixed
      ? `固定 <b>${escHtml(strategyLabelById(fixed.strategy_id))}</b>，其他策略仅用于换模`
      : lockActive && curStratId
        ? `人工锁定 <b>${escHtml(strategyLabelById(curStratId))}</b>，不可用时暂停`
        : customFbArg || brainZone === "coop"
          ? `自动顺位 <b>${escHtml(fbLabels.join(" → "))}${fbIds.length > fbLabels.length ? " …" : ""}</b>`
          : `优先 <b>${escHtml(recommendations.join(" / "))}</b>，可手选其他策略`;
    box.innerHTML = `<div>当前引擎：<b>${escHtml(disp)}</b><span class="info-pill is-accent">${modeTag}</span></div>
      <div class="model-info-dim">经济决策（${escHtml(ecoVer)}）、摆位（${escHtml(plcVer)}）和评分（v0.1.0）；单人与联机共享通用模型池。</div>
      <div class="tnum">路由参数：<code translate="no">--brain onnx --model ${escHtml(selVal)}${brainZone === "coop" ? " --play-mode coop" : ""}${escHtml(lockArg)}${escHtml(customFbArg)}</code></div>
      ${selVal === VICTORIA_V1_ID ? '<div class="model-info-status is-amber">● 原作者仅完成模拟器评测，实机运行请留意观察。</div>' : ""}
      ${isUni ? '<div class="model-info-dim">按所选版本固定权重，改选策略或连打时保持当前版本。</div>' : ""}
      <div>开局选策：${stratDesc}</div>
      ${stLine}`;
    renderCoopModels();
    return;
  }

  if (selVal === "pivot_coop" || selVal === "pivot_solo") {
    const pm = PIVOT_MODEL_META[selVal];
    const isPivotCoop = selVal === "pivot_coop";
    const poolCount = isPivotCoop
      ? availableModels.length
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

  const m = availableModels.find(x => x.id === selVal) || availableModels[0];
  if (!m || !m.exists) {
    renderStrategyOptions([]);
    renderCoopInlineCard(null);
    renderAlphaArkInlineCard();
    box.innerHTML = `<div class="model-info-status is-amber">当前分区暂无可用模型</div>
      <div>可选择 <b>Astra 或奈奈</b>，无需模型即可运行。要使用 AI，请打开「模型库」，安装或导入模型后点「选用」。</div>`;
    renderCoopModels();
    return;
  }

  const onnxPref = (m.preferred_strategies && m.preferred_strategies.length)
    ? m.preferred_strategies
    : (brainZone === "coop" ? activeCoopFallbacks(m.id).slice(0, 5).map(strategyLabelById) : []);
  renderStrategyOptions(onnxPref);
  renderCoopInlineCard(m);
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

function renderCoopModels() {
  const grid = byId("coopModelGrid");
  if (!grid) return;

  const selModel = byId("selModel");
  const selBrain = byId("selBrain");
  const curId = (selBrain && selBrain.value === "onnx" && selModel) ? selModel.value : "";

  const list = availableModels;
  if (!list.length) {
    grid.innerHTML = `<div class="coop-empty">暂无通用 AI 模型。请在「模型库」安装或导入模型，再点「选用」。</div>`;
    return;
  }

  const card = m => {
    const selected = curId === m.id;
    const tagTxt = m.id === SOLO20_MODEL_ID ? "盟约专属" : m.id === AUTO_ROUTE_ID ? "智能路由"
      : m.bundled ? m.display_name : CARRY_V4.has(m.id) ? CARRY_V4.get(m.id).tag : COMMUNITY_NATIVE_META.has(m.id) ? COMMUNITY_NATIVE_META.get(m.id).tag : m.id === ALPHAARK_CARRY_V23_ID ? "四策略兜底 · V2.3 IT64" : m.id === RAIN_ID ? "hs-iter5 · 999 层" : isMetaV3Model(m.id)
      ? (m.id === UNIFIED_CARRY_ID ? "兜底 · V6.1 IT24" : "血狼 · 上限")
      : (m.id === ALPHAARK_CARRY_V2_ID ? "原版双网 · 999层兜底V2" : (isAlphaArkModelId(m.id) ? "AlphaArk 通用" : "通用 ONNX"));
    const fbIds = m.coop_fallback_ids || defaultFallbacksForModelId(m.id);
    const fixed = fixedOpenings[m.id];
    const bond = fixed && coreBondCatalog.find(b => b.id === fixed.bond_id);
    const preferred = m.preferred_strategies?.length ? m.preferred_strategies : fbIds.map(strategyLabelById);
    const stratTxt = fixed ? `固定搭配 · ${bond?.name || fixed.bond_id} + ${strategyLabelById(fixed.strategy_id)}`
      : m.id === SOLO20_MODEL_ID ? "按阵营选权重 · 仅显示兼容指挥官"
      : m.id === AUTO_ROUTE_ID ? "自动选模 · 叙拉古可用时优先铃兰"
      : preferred.length ? "优先策略 · " + preferred.slice(0, 4).join(" / ") : "自由选策";
    return `<article class="coop-card${selected ? " is-selected" : ""}" data-model-id="${escHtml(m.id)}">
      <div class="coop-card-head">
        <div class="coop-card-meta">
          <span class="coop-tier-tag coop-tier-1">单人/联机通用</span>
          <span class="coop-sub-badge tnum">${escHtml(tagTxt)}</span>
        </div>
        <div class="coop-card-title" title="${escHtml(m.display_name)}">${escHtml(m.display_name)}</div>
      </div>
      <div class="coop-desc">${escHtml(m.desc || m.name)}</div>
      <div class="coop-strats">${escHtml(stratTxt)}</div>
    </article>`;
  };
  grid.innerHTML = groupModels(list).map(({label, items}) =>
    `<h3 class="model-family">${escHtml(label)}<span>${items.length}</span></h3>` + items.map(card).join("")
  ).join("");
}

function selectedBrainConfig() {
  const brain = byId("selBrain").value;
  const playMode = brainZone === "coop" ? "coop" : "solo";
  if (isMcpEngine(brain)) {
    return {
      brain, play_mode: playMode, zone: playMode, coop: playMode === "coop",
      model_path: "mcp:agent", focus_faction: "", decision_mode: "assisted", external_provider:externalProvider,
    };
  }
  if (isRuleEngine(brain)) {
    const focus = byId("selRuleFocus").value;
    return {
      brain,
      play_mode: playMode,
      zone: playMode,
      coop: playMode === "coop",
      model_path: `${brain}:${focus || "auto"}`,
      focus_faction: focus,
    };
  }
  const modelPath = byId("selModel").value;
  const targetBond = modelPath !== AUTO_ROUTE_ID
    ? String(byId("selTargetBond")?.value || "").trim() : "";
  const routeFallbackModel = modelPath === AUTO_ROUTE_ID
    ? String(byId("selRouteFallbackModel")?.value || "").trim() : "";
  const explicit = String(byId("selStrategy")?.value || "").trim();
  const lockStrategy = isStrategyLockActive();
  let fallbacks = activeCoopFallbacks(modelPath);
  if (explicit) {
    if (lockStrategy) {
      fallbacks = [explicit];
    } else if (fallbacks.includes(explicit)) {
      fallbacks = [explicit, ...fallbacks.filter(sid => sid !== explicit)];
    }
  }
  if (modelPath === AUTO_ROUTE_ID || modelPath === SOLO20_MODEL_ID) {
    return {
      brain,
      play_mode: playMode,
      zone: playMode,
      coop: playMode === "coop",
      model_path: modelPath,
      ...selectedWeights(modelPath),
      focus_faction: "",
      lock_strategy: lockStrategy,
      ...(targetBond ? { target_bond: targetBond } : {}),
      ...(routeFallbackModel ? { route_fallback_model: routeFallbackModel } : {}),
      ...(modelPath === AUTO_ROUTE_ID && coopCustomFallbacks[modelPath]?.length ? {strategy_fallbacks: fallbacks} : {}),
      decision_mode: "assisted",
    };
  }
  if (isAlphaArkModelId(modelPath)) {
    return {
      brain,
      play_mode: playMode,
      zone: playMode,
      coop: playMode === "coop",
      model_path: modelPath,
      ...selectedWeights(modelPath),
      focus_faction: "",
      lock_strategy: lockStrategy,
      ...(targetBond ? { target_bond: targetBond } : {}),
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
    ...(targetBond ? { target_bond: targetBond } : {}),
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
      || s === RAIN_ID || s === RAIN_ID + ".onnx" || s.startsWith(RAIN_ID + ":")
      || s === UNIFIED_CARRY_ID
      || s === `${UNIFIED_CARRY_ID}.onnx`
      || s.startsWith(`${UNIFIED_CARRY_ID}:`)
      || s === UNIFIED_METAV3_ID
      || s === `${UNIFIED_METAV3_ID}.onnx`
      || s.startsWith(`${UNIFIED_METAV3_ID}:`)
      || CARRY_V4.has(s.split(":")[0].replace(/\.onnx$/, ""))
      || COMMUNITY_NATIVE_META.has(s.split(":")[0].replace(/\.onnx$/, ""))
      || s === ALPHAARK_CARRY_V23_ID
      || s === ALPHAARK_CARRY_V23_ID + ".onnx"
      || s.startsWith(ALPHAARK_CARRY_V23_ID + ":")
      || s === ALPHAARK_CARRY_V2_ID
      || s === `${ALPHAARK_CARRY_V2_ID}.onnx`
      || s.startsWith(`${ALPHAARK_CARRY_V2_ID}:`)
    );
  if (!wantsAlphaArk) return "";
  if (br !== "onnx") {
    return "AlphaArk 仅支持 ONNX 路由（--brain onnx --model alphaark），禁止与阵营或规则脚本混用。";
  }
  if (parts.includes("coop") || !isAlphaArkModelId(mp)) {
    return "AlphaArk 模型标识必须为精确小写原生 ID（如 alphaark、alphaark_cond_v031、siracusa_v23、victoria_v1 等），不能拼接 models/ 或 .onnx 后缀。";
  }
  if (String((brainCfg && brainCfg.focus_faction) || "").trim()) {
    return "AlphaArk 不支持指定目标阵营参数，请清空后再启动。";
  }
  if (presetsState && presetsState.enabled && activePresetLive) {
    return `AlphaArk 不支持与自定义预设阵容混用，请先关闭预设「${activePresetLive.name || "当前预设"}」后再启动。`;
  }
  const { available: ready, error: err } = alphaArkEngineStatus(mp);
  if (!ready) {
    return `AlphaArk 引擎不可用：${err || "请先确认模型与运行环境已就绪"}`;
  }
  return "";
}
