// ── 决策大脑、单人/联机模型池、ONNX 决策模式、AlphaArk 独立路由与避开阵营 ──

const soloPackage = document.body.dataset.soloPackage === "true";

function isHybridSelection() {
  const model = byId("selModel")?.value;
  return supportsDecisionMode() && (model === "pivot_solo" || model === "pivot_coop");
}

function hasSpecialistOptions() {
  if (document.body.classList.contains("alphaark-only")) return false;
  return !soloPackage || availableModels.some(x => String(x.name || "").endsWith("_v7_grid.onnx"));
}

function isRuleEngine(brain) {
  return brain === "astra" || brain === "nana";
}

function isValidCoopModelId(id) {
  return Boolean(id && (id === "pivot_coop" || coopModels.some(x => x.id === id)));
}

function isValidSoloModelId(id) {
  return Boolean(id && (availableModels.some(x => x.id === id)
    || (hasSpecialistOptions() && (id === "auto" || id === "pivot_solo"))));
}

function isAlphaArkSelected() {
  const selBrain = byId("selBrain");
  const selModel = byId("selModel");
  return Boolean(
    brainZone === "solo" &&
    selBrain && selBrain.value === "onnx" &&
    selModel && selModel.value === ALPHAARK_MODEL_ID
  );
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
    coopFoot.textContent = isRawModel ? "AI 原始决策 · 纯模型输出" : "规则辅助 · 预设保护优先";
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
  const oldStrat = selStrat.value;
  if (isAlphaArkSelected()) {
    selStrat.innerHTML = '<option value="band_bonus">二重奏（复奏）</option>';
    selStrat.dataset.alphaArk = "1";
    syncCustomSelect(selStrat);
    return;
  }
  const prefList = Array.isArray(prefNames) ? prefNames : [];
  const isPref = (s) => prefList.some(p => p.includes(s.name) || s.name.includes(p));
  const rank = s => isPref(s) ? prefList.findIndex(p => p.includes(s.name) || s.name.includes(p)) : prefList.length;
  const sorted = [...allStrategies].sort((a, b) => rank(a) - rank(b));
  selStrat.innerHTML = '<option value="">自动识图选策</option>';
  sorted.forEach(s => {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `${isPref(s) ? "⭐ " : ""}${s.name}`;
    selStrat.appendChild(opt);
  });
  if (oldStrat && !selStrat.dataset.alphaArk) selStrat.value = oldStrat;
  delete selStrat.dataset.alphaArk;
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
  if (brainZone === "coop") {
    const pivotCoopOpt = document.createElement("option");
    pivotCoopOpt.value = "pivot_coop";
    pivotCoopOpt.textContent = PIVOT_MODEL_META.pivot_coop.optionText;
    selModel.appendChild(pivotCoopOpt);
    const tierGroups = [
      [1, "优先推荐"],
      [2, "车队强推"],
      [3, "备选"],
    ];
    if (!coopModels.length) {
      selModel.value = "pivot_coop";
      lastCoopModelId = "pivot_coop";
    } else {
      tierGroups.forEach(([rank, label]) => {
        const list = coopModels.filter(m => Number(m.tier_rank || 3) === rank);
        if (!list.length) return;
        const grp = document.createElement("optgroup");
        grp.label = `${label} (${list.length})`;
        list.forEach(m => {
          const met = m.metrics || {};
          const shortTag = met.r15_eval ? ` · ${met.r15_eval}` : "";
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = `${m.display_name}${shortTag}`;
          grp.appendChild(opt);
        });
        selModel.appendChild(grp);
      });
      const target = preferredId || lastCoopModelId;
      if (isValidCoopModelId(target)) {
        selModel.value = target;
      } else {
        selModel.value = coopModels[0].id;
      }
      lastCoopModelId = selModel.value;
    }
  } else {
    if (hasSpecialistOptions()) {
      const pivotSoloOpt = document.createElement("option");
      pivotSoloOpt.value = "pivot_solo";
      pivotSoloOpt.textContent = PIVOT_MODEL_META.pivot_solo.optionText;
      selModel.appendChild(pivotSoloOpt);
    }
    availableModels.forEach(item => {
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = item.display_name;
      selModel.appendChild(opt);
    });
    if (hasSpecialistOptions()) {
      const autoOpt = document.createElement("option");
      autoOpt.value = "auto";
      autoOpt.textContent = "自动按 Ban 表选绝活";
      selModel.appendChild(autoOpt);
    }
    const target = preferredId || lastSoloModelId;
    if (isValidSoloModelId(target)) {
      selModel.value = target;
    } else if (availableModels.length > 0) {
      selModel.value = availableModels[0].id;
    } else {
      selModel.value = "pivot_solo";
    }
    lastSoloModelId = selModel.value;
  }
  syncCustomSelect(selModel);
}

function setBrainZone(zone, preferredModelId) {
  const exclusive = document.body.classList.contains("alphaark-only");
  if (exclusive) {
    zone = "solo";
    preferredModelId = ALPHAARK_MODEL_ID;
  }
  const next = !soloPackage && zone === "coop" ? "coop" : "solo";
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
    zTag.textContent = next === "coop" ? "4人锁血叠层" : "单人稳血";
    zTag.style.color = next === "coop" ? "#fde68a" : "";
  }
  const lbl = byId("lblModelSelect");
  if (lbl) lbl.textContent = next === "coop" ? "4人叠层模型 (Wave 18)" : "单人兜底模型";
  if ((exclusive || next === "coop") && engine && engine.value !== "onnx") {
    engine.value = "onnx";
    syncCustomSelect(engine);
  }
  populateModelOptionsForZone(preferredModelId);
  onBrainChange();
}

function renderAlphaArkInlineCard() {
  const card = byId("alphaArkInlineCard");
  if (!card) return;
  const show = isAlphaArkSelected() || document.body.classList.contains("alphaark-only");
  document.body.classList.toggle("use-alphaark", show);
  card.style.display = show ? "flex" : "none";
  if (!show) return;

  const titleEl = byId("alphaArkInlineTitle");
  const stateEl = byId("alphaArkInlineState");
  const metaEl = byId("alphaArkInlineMeta");
  const warnEl = byId("alphaArkInlineWarn");
  if (titleEl) titleEl.textContent = "AlphaArk · CPU";
  const ecoVer = alphaArkMeta.economy_version || "v0.3.0";
  const plcVer = alphaArkMeta.placement_version || "v0.1.0";
  if (metaEl) metaEl.textContent = `经济 ${ecoVer} · 摆位与评分 ${plcVer}`;

  const presetConflict = Boolean(presetsState && presetsState.enabled && activePresetLive);
  document.body.classList.toggle("alphaark-conflict", presetConflict);
  const warns = [];
  if (!alphaArkMeta.available) {
    warns.push(`引擎不可用：${alphaArkMeta.error || "未检测到 AlphaArk 运行时或权重"}`);
  }
  if (presetConflict) {
    warns.push(`当前已启用预设阵容「${activePresetLive.name || "当前预设"}」：AlphaArk 不支持与预设阵容混用，请先关闭预设再启动。`);
  }
  if (stateEl) {
    if (!alphaArkMeta.available) {
      stateEl.textContent = "不可用";
      stateEl.style.color = "var(--danger)";
    } else if (presetConflict) {
      stateEl.textContent = "与预设冲突";
      stateEl.style.color = "var(--amber)";
    } else {
      stateEl.textContent = "单人 20 · 就绪";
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
  if (selModel && selModel.value) {
    if (brainZone === "coop") lastCoopModelId = selModel.value;
    else lastSoloModelId = selModel.value;
  }
  renderSelectedModelInfo();
}

function renderCoopInlineCard(activeCoop) {
  const card = byId("coopInlineCard");
  const stats = byId("coopInlineStats");
  const badge = byId("coopInlineBadge");
  const descEl = byId("coopInlineDesc");
  if (!card) return;
  const selBrain = byId("selBrain");
  const show = brainZone === "coop" && selBrain && selBrain.value === "onnx";
  card.style.display = show ? "flex" : "none";
  if (!show) return;
  if (!activeCoop) {
    if (badge) badge.textContent = "未检测到 4人叠层模型";
    if (stats) stats.innerHTML = "";
    if (descEl) { descEl.style.display = "none"; descEl.textContent = ""; }
    return;
  }
  if (activeCoop.id === "pivot_coop") {
    if (badge) badge.textContent = activeCoop.badge || "智能接力 · 先规则等核";
    if (stats) {
      stats.innerHTML =
        `<div class="coop-inline-stat"><small>前期阶段</small><strong class="hi-amber">规则等核</strong></div>` +
        `<div class="coop-inline-stat"><small>上本顺序</small><strong class="hi-cyan">先升后碰</strong></div>` +
        `<div class="coop-inline-stat"><small>热切池</small><strong class="hi-green">${coopModels.length}/10阵营</strong></div>` +
        `<div class="coop-inline-stat"><small>防误卖</small><strong class="hi-cyan">2回合</strong></div>`;
    }
    if (descEl) {
      descEl.style.display = "";
      descEl.textContent = activeCoop.shortTip || "";
    }
    return;
  }
  if (descEl) { descEl.style.display = "none"; descEl.textContent = ""; }
  const met = activeCoop.metrics || {};
  const dieStr = String(met.would_die || "-");
  const dieCls = dieStr === "100%" ? "hi-red" : "hi-amber";
  if (badge) badge.textContent = `${activeCoop.tier_label || "联机"} · ${activeCoop.badge || "Wave 18"}`;
  if (stats) {
    stats.innerHTML =
      `<div class="coop-inline-stat"><small>R15过Boss</small><strong class="hi-cyan">${escHtml(met.r15_eval || "-")}</strong></div>` +
      `<div class="coop-inline-stat"><small>专精均层</small><strong class="hi-cyan">${escHtml(met.focus_layers || "-")}</strong></div>` +
      `<div class="coop-inline-stat"><small>6核率</small><strong class="hi-green">${escHtml(met.six_core || "-")}</strong></div>` +
      `<div class="coop-inline-stat"><small>原死率</small><strong class="${dieCls}">${escHtml(dieStr)}</strong></div>`;
  }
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
    if (zTag) { zTag.textContent = "单人稳血"; zTag.style.color = ""; }
    const lbl = byId("lblModelSelect");
    if (lbl) lbl.textContent = "单人兜底模型";
    populateModelOptionsForZone();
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

  if (selVal === ALPHAARK_MODEL_ID && brainZone === "solo") {
    renderCoopInlineCard(null);
    const bonusLabel = alphaArkMeta.preferred_strategy_label || "二重奏(复奏)";
    renderStrategyOptions([bonusLabel]);
    renderAlphaArkInlineCard();
    const disp = alphaArkMeta.display_name || ALPHAARK_DISPLAY_NAME;
    const ecoVer = alphaArkMeta.economy_version || "v0.3.0";
    const plcVer = alphaArkMeta.placement_version || "v0.1.0";
    const presetConflict = Boolean(presetsState && presetsState.enabled && activePresetLive);
    const stLine = !alphaArkMeta.available
      ? `<div class="model-info-status is-danger">● 引擎不可用：${escHtml(alphaArkMeta.error || "请检查安装状态")}</div>`
      : (presetConflict
        ? `<div class="model-info-status is-amber">● 当前已启用预设阵容，请先关闭预设再启动 AlphaArk</div>`
        : `<div class="model-info-status is-ok">● 仅单人 20 难（mode_single_20），支持画面自检与演练预览（不触控）</div>`);
    box.innerHTML = `<div>当前引擎：<b>${escHtml(disp)}</b><span class="info-pill is-accent">单人 20 · 实验入口</span></div>
      <div class="model-info-dim">原版经济决策（${escHtml(ecoVer)}）与摆位 + 评分（${escHtml(plcVer)}）；实验版本无实机胜率承诺，前端不承诺支持全部动作。</div>
      <div class="tnum">路由参数：<code translate="no">--brain onnx --model alphaark</code>（禁止联机、预设阵容及阵营脚本，不回退其他模型）</div>
      <div>开局选策：默认固定优先 <b>${escHtml(bonusLabel)}</b>（<code translate="no">band_bonus</code>），未识别到复奏时等待人工选择</div>
      <div>使用提示：建议手动选择禁用组与自编队伍；遇到未支持界面请暂停并人工接管</div>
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
      <div>可在 <b>单人兜底</b> 下选择 Astra 或奈奈，无需模型即可运行。使用 ONNX 时，请将模型放入对应的 models/ 目录。</div>`;
    renderCoopModels();
    return;
  }

  renderStrategyOptions(m.preferred_strategies || []);
  const isCoop = m.category === "coop" || String(m.id || "").startsWith("models/coop/");
  renderCoopInlineCard(isCoop ? m : null);
  renderAlphaArkInlineCard();
  const coopTag = isCoop
    ? `<span class="info-pill is-amber">4人叠层 · ${escHtml(m.tier_label || "Wave 18")}</span>`
    : `<span class="info-pill is-accent">单人兜底</span>`;
  const met = m.metrics || {};
  const coopMetricLine = (isCoop && met.r15_eval)
    ? `<div class="tnum">联机实测：<b>R15过Boss ${escHtml(met.r15_eval)}</b>（vs老师 ${escHtml(met.vs_teacher || "-")} · 专精均层 ${escHtml(met.focus_layers || "-")} · 6核 ${escHtml(met.six_core || "-")} · 原死率 ${escHtml(met.would_die || "-")}）</div>`
    : "";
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

  const allBtn = document.querySelector('#coopTierFilters .coop-filter-btn[data-tier="all"]');
  if (allBtn) allBtn.textContent = `全部 (${coopModels.length})`;

  const selModel = byId("selModel");
  const selBrain = byId("selBrain");
  const curId = (brainZone === "coop" && selBrain && selBrain.value === "onnx" && selModel) ? selModel.value : "";

  if (!coopModels.length) {
    grid.innerHTML = `<div class="coop-empty">暂未在 <code translate="no">stronghold_maa/models/coop/</code> 检测到 4人叠层专精模型（<code translate="no">*_v7_sb.onnx</code>）。</div>`;
    return;
  }

  const list = coopTierFilter === "all"
    ? coopModels
    : coopModels.filter(m => String(m.tier_rank || 3) === coopTierFilter);

  if (!list.length) {
    grid.innerHTML = `<div class="coop-empty">当前梯队筛选下暂无模型，可切回「全部」查看全部 ${coopModels.length} 个阵营。</div>`;
    return;
  }

  grid.innerHTML = list.map(m => {
    const met = m.metrics || {};
    const tierRank = Number(m.tier_rank || 3);
    const tierCls = tierRank === 1 ? "coop-tier-1" : (tierRank === 2 ? "coop-tier-2" : "coop-tier-3");
    const selected = curId === m.id;
    const stratTxt = (m.preferred_strategies || []).slice(0, 3).join(" / ") || "自动识图选策";
    const safeIdJs = jsAttr(m.id);
    const dieStr = String(met.would_die || "-");
    const dieCls = dieStr === "100%" ? "hi-red" : "hi-amber";
    const r15Txt = met.r15_eval
      ? (met.r15_replay && met.r15_replay !== met.r15_eval ? `${met.r15_eval}/${met.r15_replay}` : met.r15_eval)
      : "-";
    return `<article class="coop-card${selected ? " is-selected" : ""}" data-model-id="${escHtml(m.id)}">
      <div class="coop-card-head">
        <div class="coop-card-meta">
          <span class="coop-tier-tag ${tierCls}">${escHtml(m.tier_label || "备选")}</span>
          <span class="coop-sub-badge tnum">${escHtml(m.badge || "V7 联机")}</span>
        </div>
        <div class="coop-card-title" title="${escHtml(m.display_name)}">${escHtml(m.display_name)}</div>
      </div>
      <div class="coop-desc">${escHtml(m.desc || m.name)}</div>
      <div class="coop-metrics tnum">
        <div class="coop-metric"><small>R15过Boss</small><strong class="hi-cyan">${escHtml(r15Txt)}</strong></div>
        <div class="coop-metric"><small>vs老师</small><strong class="hi-green">${escHtml(met.vs_teacher || "-")}</strong></div>
        <div class="coop-metric"><small>R14过Boss</small><strong>${escHtml(met.r14_clear || "-")}</strong></div>
        <div class="coop-metric"><small>专精均层</small><strong class="hi-cyan">${escHtml(met.focus_layers || "-")}</strong></div>
        <div class="coop-metric"><small>6核率</small><strong class="hi-green">${escHtml(met.six_core || "-")}</strong></div>
        <div class="coop-metric"><small>原死率</small><strong class="${dieCls}">${escHtml(dieStr)}</strong></div>
        <div class="coop-metric"><small>均废金</small><strong>${escHtml(met.waste || "-")}</strong></div>
        <div class="coop-metric"><small>R15均伤</small><strong>${escHtml(met.r15_dmg || "-")}</strong></div>
      </div>
      <div class="coop-strats">推荐策略：${escHtml(stratTxt)}</div>
      <div class="coop-card-foot">
        <button type="button" class="btn btn-sm${selected ? " btn-ok" : ""}" onclick='selectCoopModel(${safeIdJs})'>${selected ? "✓ 当前已选" : "选用此模型"}</button>
        <button type="button" class="btn btn-sm btn-primary" onclick='launchCoopModel(${safeIdJs}, "auto")'>直接启动托管</button>
      </div>
    </article>`;
  }).join("");
}

function selectCoopModel(modelId) {
  const found = coopModels.find(x => x.id === modelId);
  if (!found) {
    showToast("未找到对应的 4人叠层模型文件");
    return false;
  }
  setBrainZone("coop", found.id);
  showToast(`已切至「4人叠层」：${found.display_name}`);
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
  if (isRuleEngine(brain)) {
    const focus = byId("selRuleFocus").value;
    return {
      brain,
      model_path: `${brain}:${focus || "auto"}`,
      focus_faction: focus,
    };
  }
  const modelPath = byId("selModel").value;
  if (modelPath === ALPHAARK_MODEL_ID) {
    return {
      brain,
      zone: brainZone,
      model_path: modelPath,
      focus_faction: "",
    };
  }
  return {
    brain,
    model_path: modelPath,
    focus_faction: "",
    decision_mode: selectedDecisionMode(),
  };
}

function validateAlphaArkStart(brainCfg) {
  const mp = String((brainCfg && brainCfg.model_path) || "").trim();
  const br = String((brainCfg && brainCfg.brain) || "").trim();
  const parts = mp.replace(/\\/g, "/").split("/").filter(Boolean).map(s => s.toLowerCase());
  const wantsAlphaArk = br.toLowerCase() === ALPHAARK_MODEL_ID
    || parts.some(s => s === ALPHAARK_MODEL_ID || s === `${ALPHAARK_MODEL_ID}.onnx` || s.startsWith(`${ALPHAARK_MODEL_ID}:`));
  if (!wantsAlphaArk) return "";
  if (br !== "onnx") {
    return "AlphaArk 仅支持单人 ONNX 路由（--brain onnx --model alphaark），禁止与阵营或规则脚本混用。";
  }
  if (brainZone !== "solo" || parts.includes("coop")) {
    return "AlphaArk 仅支持单人 20 难（mode_single_20），禁止用于联机/4人叠层模式。";
  }
  if (mp !== ALPHAARK_MODEL_ID) {
    return "AlphaArk 模型标识必须为精确小写 alphaark，不能拼接 models/ 或 .onnx 后缀。";
  }
  if (String((brainCfg && brainCfg.focus_faction) || "").trim()) {
    return "AlphaArk 不支持指定目标阵营参数，请清空后再启动。";
  }
  if (presetsState && presetsState.enabled && activePresetLive) {
    return `AlphaArk 不支持与自定义预设阵容混用，请先关闭预设「${activePresetLive.name || "当前预设"}」后再启动。`;
  }
  if (!alphaArkMeta.available) {
    return `AlphaArk 引擎不可用：${alphaArkMeta.error || "请先确认模型与运行环境已就绪"}`;
  }
  return "";
}
