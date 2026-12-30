// Decisions come from the actual ranking used by the live executor.
// Hand advice is a separate preview and must not replace the selected action.
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const toggle = el("chkReadyReview");
  if (!toggle || !el("decisionOrder")) return;
  const checks = Array.from(el("rrKinds").querySelectorAll("input"));
  const pct = el("rrPct"), slider = el("rrSlider");
  const names = Object.fromEntries(checks.map(c => [c.value, c.parentElement.textContent.trim()]));
  Object.assign(names, {end: "结束采购", offer: "晋升", skipOffer: "跳过晋升"});
  const elem = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = String(text);
    return node;
  };
  const selected = () => checks.filter(c => c.checked).map(c => c.value);
  const validPct = n => Number.isInteger(n) && n >= 1 && n <= 100;
  let server = null, pending = null, saving = false, editing = false;
  let latest = null, signature = "";
  let applicable = false;
  const message = text => {
    const label = el("rrSaveStatus");
    label.textContent = text;
    label.hidden = !text;
  };
  // 门槛是全局预设，仅 AlphaArk 系列的实机采购流程会使用它。
  function refreshScope() {
    const task = activeTaskConfig;
    const mode = task ? task.mode : currentMode;
    const engine = task ? task.brain : el("selBrain").value;
    const model = task ? task.model_path : el("selModel").value;
    const next = (mode === "single" || mode === "auto") && engine === "onnx"
      && isAlphaArkModelId(model);
    if (next === applicable) return;
    applicable = next;
    reflect();
  }
  function reflect() {
    const enabled = toggle.checked;
    const kinds = selected();
    const threshold = Number(slider.value);
    el("rrOptions").disabled = !enabled;
    el("rrOptions").hidden = !enabled;
    el("rrPreference").textContent = !applicable ? "当前方案不使用"
      : enabled ? threshold + "% · 放行 " + kinds.length + " 项" : "模型原序";
    el("rrShortcut").textContent = !applicable ? "复核预设" : enabled ? "门槛 " + threshold + "%" : "门槛关闭";
    el("rrHelp").textContent = toggle.disabled ? "重新启动新版工作台后可配置准备门槛。"
      : !applicable ? "当前方案不使用准备复核。可以预先保存设置，供兼容模型在单回合辅助或自动托管时使用。"
      : enabled ? "模型首选准备且低于门槛时，按模型顺序改选一项已勾选、可执行的动作。"
      : "默认关闭。按模型原有顺序选择可执行动作。";
    el("rrScope").textContent = kinds.length
      ? "仅限制替代准备的动作。正常买卖不受影响，已拦截的动作不能放行。"
      : "没有勾选动作，模型选择准备时将照常准备。";
    el("rrScope").classList.toggle("rr-warn", !kinds.length);
  }
  function display(mc) {
    if (!mc) return;
    const supported = typeof mc.ready_review_enabled === "boolean" && Array.isArray(mc.ready_review_actions);
    toggle.disabled = !supported;
    toggle.checked = supported && mc.ready_review_enabled;
    const value = validPct(mc.ready_review_pct) ? mc.ready_review_pct : 60;
    pct.value = slider.value = String(value);
    for (const c of checks) c.checked = !supported || mc.ready_review_actions.includes(c.value);
    reflect();
  }
  function sync(mc) {
    if (!mc || saving || pending || editing || mc.control_unavailable) return;
    server = mc;
    display(mc);
  }
  // Serialize quick edits and coalesce changes made while the last save was in flight.
  async function save() {
    const n = Number(pct.value);
    if (!validPct(n)) {
      message("请填写 1 到 100 的整数。");
      pct.value = slider.value;
      return;
    }
    slider.value = String(n);
    reflect();
    pending = { ready_review_enabled: toggle.checked, ready_review_pct: n, ready_review_actions: selected() };
    if (saving) return;
    saving = true;
    message("");
    while (pending) {
      const patch = pending;
      pending = null;
      try {
        const result = await saveManualSettings(patch);
        server = result.manual;
        message("");
      } catch (err) {
        message("设置未保存，请检查连接后重试。");
      }
    }
    saving = false;
    if (!editing) display(server);
  }
  toggle.addEventListener("change", save);
  for (const c of checks) c.addEventListener("change", save);
  for (const [id, filter] of [
    ["rrAll", () => true],
    ["rrSafe", kind => kind !== "sell" && kind !== "bench"],
    ["rrNone", () => false],
  ]) {
    el(id).addEventListener("click", () => {
      for (const c of checks) c.checked = filter(c.value);
      save();
    });
  }
  pct.addEventListener("focus", () => { editing = true; });
  pct.addEventListener("input", () => {
    if (validPct(Number(pct.value))) { slider.value = pct.value; reflect(); }
  });
  pct.addEventListener("change", save);
  pct.addEventListener("blur", () => { editing = false; if (!saving) display(server); });
  pct.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); pct.blur(); } });
  slider.addEventListener("input", () => { editing = true; pct.value = slider.value; reflect(); });
  slider.addEventListener("change", () => { editing = false; save(); });
  slider.addEventListener("blur", () => { editing = false; });
  el("rrShortcut").addEventListener("click", () => {
    openSettingsPanel("readyReviewPanel");
    el("readyReviewPanel").scrollIntoView({block: "start"});
  });
  const percent = value => Number.isFinite(value) ? (100 * value).toFixed(2) + "%" : "—";
  const labelFor = row => row.label || names[row.kind] || row.kind || "未知动作";
  const shortLabel = row => row.kind === "end" ? "准备"
    : labelFor(row).replace(/^使用装备 #\d+/, "穿装").replace(/[「」]/g, "");
  const verdicts = {
    off: "门槛关闭，按模型原序选择",
    normal: "按模型原序选择",
    preview: "只读预览，不会操作",
    met: "准备占比已达到门槛",
    only_end: "没有其他可执行动作，正常准备",
    unavailable: "分数不完整，按模型原序选择",
    no_allowed: "没有勾选且可执行的替代动作，正常准备",
    substituted: "准备占比低于门槛，按放行列表改选"
  };
  const scrollBox = el("rrDetails").querySelector(".rr-scroll");
  function focusSelection() {
    if (!latest || el("rrDetails").hidden) return;
    const chosen = el("rrRows").querySelector(".rr-selected");
    if (!chosen) return;
    // Keep earlier blocked candidates accessible without burying the selection
    // below a long list of unconfirmed equipment targets.
    const table = chosen.closest("table");
    const heading = table.tHead.offsetHeight;
    const rect = chosen.getBoundingClientRect();
    const top = rect.top - scrollBox.getBoundingClientRect().top + scrollBox.scrollTop;
    const free = Math.max(0, scrollBox.clientHeight - heading - rect.height);
    scrollBox.scrollTop = Math.max(0, top - heading - free * .72);
    el("rrHistory").scrollLeft = el("rrHistory").scrollWidth;
  }
  if (window.ResizeObserver) new ResizeObserver(focusSelection).observe(scrollBox);
  function drawDetails() {
    if (!latest || el("rrDetails").hidden) return;
    const { order, first } = latest;
    const ready = first.kind === "end" && order.threshold && Number.isFinite(first.probability)
      ? percent(first.probability) + (first.probability < order.threshold / 100 ? " < " : " ≥ ") + order.threshold + "% · " : "";
    el("rrOutcome").textContent = ready + (verdicts[order.status] || "模型排序");
    el("rrCount").textContent = order.rows.filter(r => r.outcome !== "blocked").length + " / " + order.rows.length + " 可用";
    const body = document.createDocumentFragment();
    for (const row of order.rows) {
      const tr = elem("tr", "rr-" + row.outcome);
      const name = elem("td", "rr-name", labelFor(row));
      name.title = name.textContent;
      const prob = elem("td", "rr-prob", percent(row.probability));
      const bar = elem("i");
      bar.style.width = Math.max(0, Math.min(100, (Number(row.probability) || 0) * 100)) + "%";
      prob.append(bar);
      const outcome = row.outcome === "selected"
        ? (order.status === "preview" ? "预览" : order.status === "substituted" ? "改选" : "选定")
        : row.reason || "可执行";
      const note = elem("td", "rr-why", outcome);
      note.title = outcome;
      tr.append(elem("td", "rr-n", "#" + row.rank), name, prob, note);
      body.append(tr);
    }
    el("rrRows").replaceChildren(body);
    const history = el("rrHistory");
    history.hidden = !Array.isArray(order.history) || !order.history.length;
    if (!history.hidden) {
      const nodes = [elem("b", "", "本回合选择")];
      for (const h of order.history) {
        const chip = elem("span", "", (names[h.kind] || h.kind) + " #" + h.rank);
        chip.title = h.label;
        nodes.push(chip);
      }
      history.replaceChildren(...nodes);
    }
    focusSelection();
  }
  // Use the same resolved snapshot and formatted cards as the details drawer.
  // Only the real executor may supply the separate "决策顺序" row.
  let adviceKey = "", collapsed = false, hasAdviceBody = false;
  const advToggle = el("rrAdvToggle");
  const updateAdviceVisibility = () => {
    el("rrAdvBody").hidden = collapsed || !hasAdviceBody;
    advToggle.disabled = !hasAdviceBody;
    advToggle.setAttribute("aria-expanded", String(!el("rrAdvBody").hidden));
  };
  advToggle.addEventListener("click", () => {
    collapsed = !collapsed;
    updateAdviceVisibility();
  });
  el("rrAdvFull").addEventListener("click", () => switchDockTab("advisor"));
  function renderAdvice(data) {
    const running = data?.status === "running";
    const mem = data?.ai_memory;
    const ov = typeof latestOverlayState === "undefined" ? null : latestOverlayState;
    const { pred, advice } = running && mem && !mem.empty
      ? resolveAdvisorSnapshot(mem, ov) : {};
    const rank = Array.isArray(advice?.advices) ? advice.advices.slice(0, 3) : [];
    const hasReady = Number.isFinite(advice?.ready_probability) && advice.ready_rank > 0;
    const round = pred?.round_num || advice?.round_num || mem?.ocr?.round;
    const engine = typeof advice?.engine_name === "string" ? advice.engine_name : "";
    const note = typeof advice?.notice === "string" ? advice.notice : "";
    const key = JSON.stringify([running, round, pred, rank, engine, note, advice?.ready_rank, advice?.ready_probability]);
    if (key === adviceKey) return;
    adviceKey = key;
    const hasData = !!pred || !!rank.length || hasReady || !!note;
    const sourceTag = el("rrAdvSource");
    sourceTag.hidden = !engine || !hasData;
    sourceTag.textContent = engine;
    sourceTag.title = engine ? "建议由" + engine + "提供。托管实际选择见决策顺序。" : "";
    const adviceNote = el("rrAdvNote");
    adviceNote.hidden = !note;
    adviceNote.textContent = note;
    const empty = el("rrAdvEmpty");
    empty.hidden = hasData;
    empty.textContent = running ? "等待本回合建议" : "进入对局后显示预测和建议";
    el("rrAdvRound").textContent = hasData && round ? "R" + round : "";
    const metrics = [];
    if (pred) {
      for (const [label, id] of [
        ["当波胜率", "advWinProb"], ["生命", "advHpDelta"],
        ["通关", "advClearProb"], ["战力", "advPowerScore"]
      ]) {
        const source = el(id);
        const metric = elem("span", "rr-stat");
        metric.append(elem("small", "", label), elem("b", source.className, source.textContent));
        metrics.push(metric);
      }
    }
    if (hasReady) {
      const ready = elem("span", "rr-stat rr-adv-ready");
      ready.append(elem("small", "", "准备"), elem("b", "", percent(advice.ready_probability)));
      ready.title = "战斗建议中准备排第 " + advice.ready_rank + " 名，托管实际选择见决策顺序";
      metrics.push(ready);
    }
    el("rrAdvMetrics").replaceChildren(...metrics);
    const cards = rank.length ? Array.from(el("advisorList").querySelectorAll(".adv-card"), card => {
      const copy = card.cloneNode(true);
      copy.removeAttribute("data-adv-idx");
      copy.title = Array.from(copy.children, child => child.textContent).join("\n");
      return copy;
    }) : [];
    el("rrAdvList").replaceChildren(...cards);
    el("rrAdvList").hidden = !cards.length;
    const warnings = pred && Array.isArray(pred.key_threats) && pred.key_threats.length
      ? Array.from(el("advisorThreats").querySelectorAll(".threat-chip")) : [];
    const threat = el("rrAdvRisk");
    threat.hidden = !warnings.length;
    threat.replaceChildren();
    if (warnings.length) {
      threat.append(elem("span", "", warnings[0].textContent));
      if (warnings.length > 1) threat.append(elem("b", "", "+" + (warnings.length - 1)));
      threat.title = warnings.map(node => node.textContent).join("\n");
      threat.classList.toggle("rr-alert", warnings[0].classList.contains("sev-high"));
    }
    hasAdviceBody = !!(cards.length || warnings.length || note);
    updateAdviceVisibility();
  }
  function render(data) {
    renderAdvice(data);
    const mem = data?.ai_memory;
    const decision = mem?.decision;
    const order = decision?.order;
    const rows = Array.isArray(order?.rows) ? order.rows : [];
    const first = rows.find(row => row.rank === order.model_rank);
    const picked = rows.find(row => row.rank === order.selected_rank);
    const liveRound = Number(mem?.ocr?.round || mem?.ocr?.round_num || mem?.match?.round_num || 0);
    const valid = data?.status === "running" && !mem?.empty && first && picked
      && (!liveRound || !decision.round || liveRound === Number(decision.round));
    const shell = el("decisionOrder");
    shell.hidden = !valid;
    if (!valid) {
      signature = "";
      latest = null;
      return;
    }
    const key = JSON.stringify([data.log_session, decision.round, order]);
    if (key === signature) return;
    signature = key;
    latest = { order, first, picked };
    el("rrRound").textContent = (decision.round ? "R" + decision.round : "") + " · 第 " + order.step + " 步";
    const flow = el("rrFlow");
    function token(row, cls) {
      const chip = elem("span", "rr-chip " + cls);
      chip.append(elem("b", "", "#" + row.rank), elem("span", "", shortLabel(row)));
      if (Number.isFinite(row.probability)) chip.append(elem("strong", "", percent(row.probability)));
      chip.title = labelFor(row);
      return chip;
    }
    if (first.rank !== picked.rank) {
      flow.replaceChildren(token(first, "rr-was"), elem("i", "", "→"), token(picked, "rr-picked"));
    } else {
      const prefix = order.status === "preview" ? "预览" : "选定";
      const nodes = [elem("small", "", prefix), token(picked, "rr-picked")];
      const next = rows.find(r => r.rank > picked.rank && r.outcome === "available");
      if (next) nodes.push(token(next, "rr-next"));
      flow.replaceChildren(...nodes);
    }
    drawDetails();
  }
  el("rrToggle").addEventListener("click", () => {
    const panel = el("rrDetails");
    panel.hidden = !panel.hidden;
    el("rrToggle").setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) drawDetails();
  });
  window.ReadyReview = {sync, refreshScope, render};
})();
