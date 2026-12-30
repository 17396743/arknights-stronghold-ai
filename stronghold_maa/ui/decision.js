// Workbench layout and the independent weight selectors.
let weightIndex = {bases: {}, economy: [], placement: []};
let weightModel = "";
let restoredWeights = null;
let weightDialogModel = "";
let activePrefModel = "";

function toggleLogs(open = byId("consoleApp").hidden) {
  closeAllCustomSelects();
  byId("consoleApp").hidden = !open;
  byId("decisionSettings").hidden = open;
  byId("btnLogs").setAttribute("aria-expanded", String(open));
  byId("logToggleLabel").textContent = open ? "返回设置" : "展开日志";
  window.dispatchEvent(new Event("resize"));
}
document.addEventListener("keydown", event => {
  if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented) return;
  if (document.querySelector("dialog[open]") || !byId("panelMain").clientHeight) return;
  if (event.target?.matches("input, textarea, select") || event.target.isContentEditable) return;
  if (byId("consoleApp").hidden) toggleLogs(true);
}, true);

function bindWeightIndex(data) {
  weightIndex = data.weights || {bases: {}, economy: [], placement: []};
  if (data.launch_preferences && !launchLoaded) restoredWeights = data.launch_preferences;
}
function setWeightOptions(id, entries, value, fallback) {
  const el = byId(id);
  const key = JSON.stringify(entries);
  if (el.dataset.choices !== key) {
    el.dataset.choices = key;
    const models = entries.filter(([v]) => v !== "original" && v !== "auto")
      .map(([id, name]) => ({id, name}));
    const defaults = entries.filter(([v]) => v === "original" || v === "auto");
    el.replaceChildren(...defaults.map(([v, text]) => new Option(text, v)), ...modelOptionGroups(models));
  }
  el.value = entries.some(row => row[0] === value) ? value : fallback;
  syncCustomSelect(el);
}
function placementAvailable(entry, selected) {
  if (entry.id.startsWith("local_")) return entry.base === (weightIndex.bases[selected]?.weight_base || selected);
  const info = weightIndex.bases[selected];
  return info?.compatible ? info.compatible.includes(entry.base) : info?.format === "GenRS4";
}
function autoPlacement(selected) {
  return weightIndex.placement.find(row => !row.id.startsWith("local_")
    && placementAvailable(row, selected)
    && (weightIndex.bases[selected]?.format === "GenRS4" || row.format === "GenRS5"));
}
function syncWeights() {
  const selected = byId("selBrain").value === "onnx" ? byId("selModel").value : "";
  const info = weightIndex.bases[selected];
  const model = availableModels.find(row => row.id === selected);
  byId("fieldEconomy").hidden = !info;
  byId("fieldPlacement").hidden = !info;
  byId("btnWeights").hidden = !info && !model?.files;
  byId("btnWeights").textContent = info ? "查看与导入权重 ›" : "查看权重文件 ›";
  syncBondTrigger(model);
  if (!info) return;
  const old = restoredWeights;
  const currentEcon = old?.economyWeight || (weightModel === selected ? byId("selEconomy").value : "");
  const currentPlace = old?.placementWeight || byId("selPlacement").value;
  restoredWeights = null;
  weightModel = selected;
  const econ = [["original", info.economy_label || "模型原配"]];
  for (const entry of weightIndex.economy) {
    if (entry.base === (info.weight_base || selected) || entry.base === "*") econ.push([entry.id, entry.name]);
  }
  const preferred = autoPlacement(selected);
  const recommended = preferred?.format === "GenRS5" ? "AlphaArk 0.4.0" :
    preferred?.name?.replace(/（.*?）/g, "").split(" · ")[0];
  const siracusa = selected === SIRACUSA_V23_ID;
  const automaticLabel = siracusa
    ? (info?.leader_pair ? "自动 · 按回合切换摆位" : "自动 · gen3（缺首领权重）")
    : recommended ? "自动 · " + recommended : "自动 · 模型原配";
  const place = [["auto", automaticLabel]];
  if (!siracusa) place.push(["original", "跟随经济模型"]);
  for (const entry of weightIndex.placement) {
    if (placementAvailable(entry, selected) && (entry.id !== selected || currentPlace === selected)) {
      place.push([entry.id, entry.name.replace(/（单人\/联机通用）/g, "")]);
    }
  }
  setWeightOptions("selEconomy", econ, currentEcon, "original");
  setWeightOptions("selPlacement", place, currentPlace, "auto");
}
function weightChoiceChanged() {
  userExplicitModelSelection = true;
  saveLaunchChoices();
}
function selectedWeights(id) {
  if (!weightIndex.bases[id]) return {};
  return {
    economy_weight: byId("selEconomy").value || "original",
    placement_weight: byId("selPlacement").value || "auto"
  };
}
function updateWeightHelp() {
  const eco = byId("weightKind").value === "economy";
  byId("weightHelp").textContent = eco
    ? "请选择与基础模型架构、词表和张量顺序一致的 float32 经济权重。沿用原配参数表，不接受训练检查点。"
    : "选择与基础模型格式、张量和词表一致的 .genrs 摆位文件。会先试跑经济决策和摆位。";
  byId("weightFile").accept = eco ? "" : ".genrs";
  byId("weightFile").value = "";
  byId("weightUploadState").textContent = "";
}
function suggestWeightName() {
  const file = byId("weightFile").files[0];
  if (file) byId("weightName").value = file.name.replace(/\.(bin|genrs)$/i, "").slice(0, 64);
}
function openWeights() {
  weightDialogModel = byId("selModel").value;
  const entry = availableModels.find(x => x.id === weightDialogModel);
  const meta = weightIndex.bases[weightDialogModel];
  if (!entry) return;
  const dl = byId("weightPaths");
  dl.replaceChildren();
  byId("weightBaseName").textContent = entry.display_name;
  function row(name, path) {
    const label = document.createElement("dt"), value = document.createElement("dd");
    label.textContent = name;
    value.textContent = path;
    dl.append(label, value);
  }
  if (meta) {
    const choices = selectedWeights(entry.id);
    const econ = choices.economy_weight, place = choices.placement_weight;
    const sel = place === "auto" ? autoPlacement(entry.id)?.id : place;
    row("经济", econ.startsWith("local_") ? "weights/economy/" + econ + "/data.bin" : meta.economy);
    const reranker = weightIndex.economy.find(item => item.id === econ && item.base === "*");
    if (reranker?.path) {
      row("经济重排", reranker.path);
      row("重排引擎", "ONNX Runtime · CPU，仅对基础模型的合法经济候选评分");
    }
    if (entry.id === SIRACUSA_V23_ID && !place.startsWith("local_")) {
      row(meta.leader_pair ? "1～13 回合" : "全局摆位", meta.placement);
      if (meta.leader_pair) {
        row("14 回合及已知核心", "models/siracusa_v23/placement/told1.genrs");
        row("15 回合核心未知", "models/siracusa_v23/placement/lead2.genrs");
      } else {
        row("首领摆位", "当前仅有 gen3，请到「模型库 → 本机 → 叙拉古 V23」点击「补齐首领摆位」。");
      }
    } else {
      row("摆位", place.startsWith("local_") ? "weights/placement/" + place + "/data.bin" :
          weightIndex.bases[sel]?.placement || meta.placement);
    }
    row("引擎", weightIndex.engine);
    if (entry.id === "siracusa_v23") row("铃兰主动技", "包含在 siracusa-v23.bin 的 suzuran 参数中");
  } else if (entry.files) {
    entry.files.forEach((file, i) => row(i ? "摆位" : "经济", "models/" + entry.id + "/" + file));
  }
  byId("weightUpload").hidden = !meta;
  byId("weightName").value = "";
  updateWeightHelp();
  byId("weightsDialog").showModal();
}
async function submitWeight() {
  const file = byId("weightFile").files[0], kind = byId("weightKind").value;
  const name = byId("weightName").value.trim();
  const status = byId("weightUploadState"), btn = byId("weightConfirm");
  if (!file || !name) { status.textContent = "请选择权重文件并填写名称。"; return; }
  if (file.size > 24 * 1024 * 1024) { status.textContent = "文件超过 24 MB。请选择单独导出的权重。"; return; }
  const base = weightDialogModel;
  btn.disabled = true;
  status.textContent = "正在校验并试跑经济与摆位…";
  try {
    const r = await fetch("/api/weights/import?" + new URLSearchParams({base, kind, name}), {
      method: "POST", body: file, headers: {"Content-Type":"application/octet-stream","X-Stronghold-Weight":"1"}
    });
    const result = await r.json();
    if (!r.ok || !result.ok) throw new Error(result.error || "导入失败");
    await loadMeta();
    const preset = result.preset;
    if (byId("selModel").value === base && (!preset || base === preset)) {
      const el = byId(kind === "economy" ? "selEconomy" : "selPlacement");
      el.value = preset ? "original" : result.weight.id;
      syncCustomSelect(el);
      weightChoiceChanged();
    }
    byId("weightsDialog").close();
    showToast(preset === RAIN_ID ? "幻雨之秋 0.4.0 已就绪，可在模型列表中选择" : "已导入并通过自检，下次启动生效");
  } catch (error) {
    status.textContent = error.message;
  } finally {
    btn.disabled = false;
  }
}
const bondTrigger = byId("btnBondPrefs");
const bondPicker = byId("bondDialog");
const bondForm = byId("bondForm");
let bondRead = null;
let bondSaving = false;

async function bondPreferences(model, patch) {
  const res = await fetch("/api/weights/preferences", {
    method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({model, patch})
  });
  const data = await res.json();
  if (!res.ok || !data.ok) throw new Error(data.error || "偏好读取失败");
  return data;
}

function bondSummary({prefs, bonds}) {
  const chosen = bonds.filter(b => prefs.pref_bonds.includes(b.id)).map(b => b.name);
  byId("bondSummary").textContent = chosen.length > 1 ? "已选 " + chosen.length + " 个" : chosen[0] || "模型决定";
  bondTrigger.title = chosen.join("、") || "未指定盟约，由模型决定";
}

function syncBondTrigger(model) {
  const next = model?.preference_kind === "bonds" ? model.id : "";
  bondTrigger.hidden = !next;
  if (activePrefModel === next) return;
  activePrefModel = next;
  bondRead = null;
  if (bondPicker.open) bondPicker.close();
  if (!next) return;
  byId("bondSummary").textContent = "读取中";
  bondTrigger.title = "";
  // Reuse the pending read when the player opens the list immediately.
  const request = bondPreferences(next);
  bondRead = request;
  request.then(data => {
    if (request === bondRead) bondSummary(data);
  }).catch(() => {
    if (request === bondRead) byId("bondSummary").textContent = "点击重试";
  }).finally(() => {
    if (request === bondRead) bondRead = null;
  });
}

function positionBondPicker() {
  if (!bondPicker.open) return;
  const r = bondTrigger.getBoundingClientRect();
  const w = bondPicker.offsetWidth, h = bondPicker.offsetHeight;
  const below = r.bottom + 6;
  const y = below + h <= innerHeight - 10 ? below : r.top - h - 6;
  bondPicker.style.left = Math.max(10, Math.min(r.left, innerWidth - w - 10)) + "px";
  bondPicker.style.top = Math.max(10, Math.min(y, innerHeight - h - 10)) + "px";
}

function refreshBondChoices() {
  const query = byId("bondQuery").value.trim().toLowerCase();
  let count = 0, visible = 0;
  for (const row of byId("prefBonds").children) {
    row.hidden = !row.textContent.toLowerCase().includes(query);
    if (!row.hidden) visible++;
    if (row.firstElementChild.checked) count++;
  }
  byId("noMatchingBonds").hidden = visible !== 0;
  byId("bondSelectionCount").textContent = count ? "已选 " + count + " 个" : "由模型决定";
  byId("clearBondPrefs").disabled = !count;
  positionBondPicker();
}

async function openBondPreferences() {
  const model = activePrefModel;
  if (!model || bondSaving || bondPicker.open || bondTrigger.disabled) return;
  bondTrigger.disabled = true;
  try {
    const data = await (bondRead || bondPreferences(model));
    if (model !== activePrefModel || model !== byId("selModel").value) return;
    const {prefs, bonds} = data;
    bondSummary(data);
    byId("prefBonds").replaceChildren(...bonds.map(bond => {
      const label = document.createElement("label");
      const item = document.createElement("input");
      item.type = "checkbox";
      item.value = bond.id;
      item.checked = prefs.pref_bonds.includes(bond.id);
      label.append(item, document.createTextNode(bond.name));
      return label;
    }));
    byId("prefSafety").value = prefs.safety_profile;
    byId("prefFloor").value = prefs.emergency_lp_floor;
    byId("prefCandidates").value = prefs.place_candidates;
    byId("bondQuery").value = "";
    byId("bondError").hidden = true;
    bondTrigger.setAttribute("aria-expanded", "true");
    bondPicker.showModal();
    refreshBondChoices();
    byId("bondQuery").focus({preventScroll:true});
    bondPicker.scrollTop = 0;
  } catch (error) { showToast(error.message); }
  finally { bondTrigger.disabled = false; }
}

bondTrigger.addEventListener("click", openBondPreferences);
byId("bondQuery").addEventListener("input", refreshBondChoices);
byId("bondQuery").addEventListener("keydown", event => {
  if (event.key === "Enter") event.preventDefault();
});
byId("prefBonds").addEventListener("change", refreshBondChoices);
byId("clearBondPrefs").addEventListener("click", () => {
  for (const input of byId("prefBonds").querySelectorAll("input")) input.checked = false;
  byId("bondQuery").value = "";
  refreshBondChoices();
});
window.addEventListener("resize", positionBondPicker);
byId("cancelBondPrefs").addEventListener("click", () => bondPicker.close());
bondPicker.addEventListener("cancel", event => { if (bondSaving) event.preventDefault(); });
bondPicker.addEventListener("close", () => {
  bondTrigger.setAttribute("aria-expanded", "false");
  if (!bondTrigger.hidden) bondTrigger.focus({preventScroll:true});
});
bondPicker.addEventListener("click", event => {
  if (event.target !== bondPicker || bondSaving) return;
  const r = bondPicker.getBoundingClientRect();
  if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom)
    bondPicker.close();
});

bondForm.addEventListener("submit", async event => {
  event.preventDefault();
  const model = activePrefModel;
  if (!model || bondSaving || model !== byId("selModel").value || !bondForm.reportValidity()) return;
  const patch = {
    pref_bonds:[...byId("prefBonds").querySelectorAll(":checked")].map(x => x.value),
    safety_profile:byId("prefSafety").value, emergency_lp_floor:Number(byId("prefFloor").value),
    place_candidates:Number(byId("prefCandidates").value)
  };
  bondSaving = true;
  byId("bondError").hidden = true;
  byId("cancelBondPrefs").disabled = true;
  bondForm.inert = true;
  try {
    const data = await bondPreferences(model, patch);
    if (model !== activePrefModel) return;
    bondSummary(data);
    bondPicker.close();
    showToast("盟约和保命偏好已更新");
  } catch (error) {
    byId("bondError").textContent = error.message || "保存失败，请重试";
    byId("bondError").hidden = false;
  } finally {
    bondForm.inert = false;
    byId("cancelBondPrefs").disabled = false;
    bondSaving = false;
  }
});

// One saved value, shared by the OCR and packet control paths.
const placementSlider = byId("selBattleSimPreference");
const placementMarks = [...document.querySelectorAll(".sim-marks button")];
const placementHints = ["优先减少漏怪和掉血", "先保战果，再争取更多叠层", "优先叠层，可能损失生命"];
let editingPlacement = false;
let pendingPlacement = null;
let writingPlacement = false;

function paintPlacement() {
  const index = Number(placementSlider.value);
  placementSlider.setAttribute("aria-valuetext", placementMarks[index].textContent);
  placementMarks.forEach((button, i) => {
    button.disabled = placementSlider.disabled;
    button.classList.toggle("chosen", i === index);
    button.setAttribute("aria-pressed", String(i === index));
  });
  byId("simPreferenceNote").textContent = placementSlider.disabled
    ? "开启深度思考后生效" : placementHints[index];
}

function syncPlacementPreference(pref, enabled) {
  if (editingPlacement || writingPlacement) return;
  const index = placementMarks.findIndex(b => b.dataset.pref === pref);
  placementSlider.value = String(index < 0 ? 1 : index);
  placementSlider.disabled = !enabled;
  paintPlacement();
}

async function commitPlacement() {
  editingPlacement = false;
  paintPlacement();
  pendingPlacement = placementMarks[Number(placementSlider.value)].dataset.pref;
  if (writingPlacement) return;
  writingPlacement = true;
  try {
    while (pendingPlacement) {
      const pref = pendingPlacement;
      pendingPlacement = null;
      await updateManualSetting({battle_sim_preference: pref});
    }
  } finally {
    writingPlacement = false;
    pollStatus();
  }
}
placementSlider.addEventListener("input", () => { editingPlacement = true; paintPlacement(); });
placementSlider.addEventListener("change", commitPlacement);
for (const event of ["blur", "pointercancel", "pointerup"]) {
  placementSlider.addEventListener(event, () => { editingPlacement = false; });
}
placementMarks.forEach((button, i) => button.addEventListener("click", () => {
  placementSlider.value = String(i);
  commitPlacement();
}));

let modelPriority = [];
function fillPriority(list) {
  const native = availableModels.filter(m => weightIndex.bases[m.id]);
  const own = byId("selModel").value;
  document.querySelectorAll("#priorityRows select").forEach((sel, i) => {
    const choices = modelOptionGroups(native, m => m.display_name + (m.id === own ? "（当前主选，跳过）" : ""));
    sel.replaceChildren(new Option("不指定", ""), ...choices);
    if (list[i] && !native.some(m => m.id === list[i])) sel.add(new Option("未安装 · " + list[i], list[i]));
    sel.value = list[i] || "";
  });
  byId("priorityHint").textContent = "全部留空时自动匹配。锁定策略或刷角标时不自动换模型。";
}
function openPriority() {
  fillPriority(modelPriority);
  byId("priorityDialog").showModal();
}
function savePriority() {
  const list = Array.from(document.querySelectorAll("#priorityRows select"), s => s.value);
  const selected = list.filter(Boolean);
  if (new Set(selected).size !== selected.length) {
    byId("priorityHint").textContent = "备选中有相同模型，请去掉重复项。";
    return;
  }
  modelPriority = list;
  byId("priorityDialog").close();
  saveCoopUiPrefs();
  saveLaunchChoices();
  showToast(selected.length ? "已应用备选模型顺位" : "已恢复自动匹配");
}

function updateBuildInfo(data) {
  const build = data.build || {};
  const version = build.version ? "V" + build.version : "本地版";
  const changed = build.state === "changed";
  for (const tag of document.querySelectorAll("#btnBuildInfo, #settingsBuildInfo")) {
    tag.textContent = version + (changed ? " · 文件已变动 ›" : " · 本版改动 ›");
    tag.classList.toggle("build-warning", changed);
  }
  byId("buildInfoTitle").textContent = version + " · 本版改动";
  byId("buildDetails").textContent = [
    build.folder && "目录 " + build.folder,
    build.revision && "源码 " + build.revision,
    build.code_id && "构建 " + build.code_id,
  ].filter(Boolean).join("  /  ") || "本地开发工作区";
  const models = Array.isArray(data.models) ? data.models : [];
  const summary = byId("buildHealth");
  summary.classList.toggle("build-warning", changed);
  summary.textContent = changed
    ? "启动时检测到程序文件与打包清单不符，部分功能可能来自其他版本。"
    : [build.state === "matched" ? "程序文件与构建清单一致" : "开发目录",
       "可选 " + models.length + " 项", ...models.filter(item => item.bundled).map(item => item.display_name || item.name),
       ...(data.weights?.economy || []).filter(w => w.base === "*").map(w => w.name.split(" · ")[0])
      ].join(" · ");
}

function openBuildInfo() {
  byId("buildInfoDialog").showModal();
}
