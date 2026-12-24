// ── 工作台共享状态、常量与通用工具 ──
const byId = id => document.getElementById(id);

const ALPHAARK_MODEL_ID = "alphaark";
const ALPHAARK_BLOODWOLF_ID = "alphaark_bloodwolf";
const ALPHAARK_MODEL_IDS = new Set([ALPHAARK_MODEL_ID, ALPHAARK_BLOODWOLF_ID]);
const ALPHAARK_DISPLAY_NAME = "AlphaArk · 原版（单人/联机通用）";
const ALPHAARK_BLOODWOLF_DISPLAY_NAME = "AlphaArk · 血狼电表倒转版（单人/联机通用）";

const COOP_UI_STORAGE_KEY = "stronghold_coop_ui_prefs_v1";

const DEFAULT_COOP_FALLBACKS = {
  alphaark: [
    "band_bonus", "band_amiya", "band_ioleta", "band_sarkazb", "band_weakness",
    "band_cannot", "band_smith", "band_lmlee", "band_harold", "band_damaztic",
    "band_jesica", "band_kjerag", "band_mlynar", "band_pepe", "band_bond",
  ],
  alphaark_bloodwolf: [
    "band_bonus", "band_amiya", "band_ioleta", "band_sarkazb", "band_weakness",
    "band_harold", "band_damaztic", "band_cannot", "band_smith", "band_lmlee",
    "band_jesica", "band_kjerag", "band_mlynar", "band_pepe", "band_bond",
  ],
  onnx: [
    "band_bonus", "band_amiya", "band_ioleta", "band_sarkazb", "band_weakness",
    "band_amedic", "band_cannot", "band_smith", "band_lmlee",
  ],
};

const DECISION_MODE_META = {
  model: {
    id: "model",
    badge: "纯模型",
    label: "AI 原始决策",
    optionText: "AI 原始决策（纯模型 · 仅校验）",
    note: "按模型评分选择合法动作，识别不确定时暂停。",
    detail: "模型决定选策、采购和站位。预设、阵营偏好和道具辅助不干预模型。",
  },
  assisted: {
    id: "assisted",
    badge: "规则辅助",
    label: "规则辅助模式",
    optionText: "规则辅助模式（保留规则与偏好）",
    note: "允许预设、阵营偏好和辅助规则调整模型动作。",
    detail: "保留原有规则护栏、伊桑动态抽卡、避开阵营、预设指导及偏好权重，适合需要人工定向干预的局内场景。",
  },
};

const PIVOT_MODEL_META = {
  pivot_coop: {
    id: "pivot_coop",
    zone: "coop",
    optionText: "动态转型接力（先规则等核 → 4人叠层AI）",
    display_name: "动态转型接力（先规则等核 → 4人叠层AI）",
    badge: "智能接力 · 先规则等核",
    poolLabel: "models/coop/*_v7_sb.onnx",
    shortTip: "前期规则抓战力、留对子、严格先上本后碰牌；拿到核心锚点自动热切对应 10 阵营 4人叠层模型，并开启 2 回合防误卖护栏。",
    desc: "开局先由规则老师抓战力、留对子，严格先上本后碰牌；命中核心锚点（或触发 R5/R8 兜底）后自动锁定阵营，热切对应 10 阵营 4人叠层专精模型并开启 2 回合防误卖护栏。",
    preferred_strategies: ["众志合一(阿米娅)", "统御号令(伊奥莱塔)", "外勤医疗(Touch)", "以己之长(陈)", "量体裁衣(裁度)"],
  },
  pivot_solo: {
    id: "pivot_solo",
    zone: "solo",
    optionText: "动态转型接力（先规则等核 → 单人V7 AI）",
    display_name: "动态转型接力（先规则等核 → 单人V7 AI）",
    badge: "智能接力 · 稳血单人",
    poolLabel: "models/*_v7_grid.onnx",
    shortTip: "前期规则抓战力、留对子、严格先上本后碰牌；拿到核心锚点自动热切对应 10 阵营单人 V7 模型，并开启 2 回合防误卖护栏。",
    desc: "开局先由规则老师抓战力、留对子，严格先上本后碰牌；命中核心锚点（或触发 R5/R8 兜底）后自动锁定阵营，热切对应 10 阵营单人 V7 逐格专精模型并开启 2 回合防误卖护栏。",
    preferred_strategies: ["众志合一(阿米娅)", "外勤医疗(Touch)", "统御号令(伊奥莱塔)", "以己之长(陈)", "量体裁衣(裁度)"],
  },
};

const DEFAULT_ALL_COVENANTS = [
  "乌萨斯", "伊比利亚", "卡西米尔", "叙拉古", "炎", "维多利亚", "莱塔尼亚", "萨尔贡", "谢拉格", "阿戈尔",
  "不屈", "助力", "协防干员", "坚守", "奇迹", "奥术", "投资人", "灵巧", "独行", "突袭",
  "精准", "绝技", "聚合", "调和", "迅捷", "远见",
];
const PROF_ORDER = ["先锋", "近卫", "重装", "狙击", "术师", "医疗", "辅助", "特种"];
const SPECIAL_CN = { infection: "源石", speedup: "加速", mire: "沼泽", hide: "隐匿" };
const TERRAIN_TAG = { high: "H", sealed: "S", route: "G", obstacle: "X" };

const DEFAULT_CAMERA_CORNERS = {
  expanded: [
    [0.346875, 0.2222222222222222],
    [0.6484375, 0.2222222222222222],
    [0.32890625, 0.5388888888888889],
    [0.6765625, 0.5388888888888889],
  ],
  collapsed: [
    [0.35, 0.2833333333333333],
    [0.70703125, 0.2833333333333333],
    [0.32890625, 0.6666666666666666],
    [0.740625, 0.6666666666666666],
  ],
};

// ── 全局运行状态（供各模块与离屏回归测试直接读取） ──
let currentMode = "check";
let avoidSet = new Set();
let metaAvoidInitialized = false;
let lastSeq = 0;
let logSession = null;
let lastShotTs = 0;
let latestAvailableShotTs = 0;
let loadingShotTs = 0;
let pollingInFlight = false;
let toastTimer = null;

let connected = false;
let pendingTask = "";
let statusEpoch = 0;
let metadataReady = false;
let scanSequence = 0;
let lastLdAddress = "";

let liveViewMode = "twin"; // "twin" (纯网页战术沙盘) | "shot" (按需实机原图)
let activeMainTab = "main"; // "main" | "preset"
let activeDockTab = "logs"; // "logs" | "manual" | "shadow" | "editor" | "model"
let brainZone = "solo"; // "solo" (单人模式) | "coop" (联机模式)
let decisionMode = "model"; // "model" (AI 原始决策) | "assisted" (规则辅助)
let lastSoloModelId = "";
let lastCoopModelId = "";

let availableModels = [];
let coopModels = [];
let coopTierFilter = "all";
let defaultCoopFallbacks = { ...DEFAULT_COOP_FALLBACKS };
let coopCustomFallbacks = {}; // 按模型 ID 分桶保存联机备选策略列表，切模型不串味
let manualLockStrategy = false; // 是否锁定人工指定的开局策略刷（优先级高于 AI）
let preferredManualStrategy = ""; // 最近一次人工选定的具体开局策略 ID
let statusConfigSynced = false;
let lastSyncedStatusCfgSig = "";
let pendingStatusConfig = null;
let userExplicitCoopConfigChange = false;
let alphaArkMeta = {
  id: ALPHAARK_MODEL_ID,
  display_name: ALPHAARK_DISPLAY_NAME,
  available: false,
  error: "",
  bloodwolf_available: false,
  bloodwolf_error: "",
  portable_default: false,
  economy_version: "v0.3.2",
  placement_version: "v0.2.0",
  preferred_strategy_id: "band_bonus",
  preferred_strategy_label: "二重奏(复奏)",
};
let initialModelSelectionApplied = false;
let userExplicitModelSelection = false;

let allStrategies = [];
let rulePrefMap = {};
let allMaps = [];
let mapById = new Map();
let mapCameras = {};
let allOperators = [];
let opByName = new Map();
let allEquipments = [];
let equipByName = new Map();
let coreCovenants = [];
let allCovenants = [];
let covThresholds = {};

let manualPaused = false;
let lastTaskStatus = "idle";
let lastTaskMode = "";
let aimEquipMode = false;
let equipPrioritySynced = false;
let showShotOverlay = true;
let memPanelCollapsed = false;
let latestAiMemory = null;
let lastMemSig = "";

// ── AI 记忆可视化纠错状态 ──
let memEditorDirty = false;
let memEditorLoadedOnce = false;
let edBoardItems = [];
let edBoardTouched = false;
let edBenchTouched = false;
let edEquipTouched = false;
let edShopTouched = false;
let edFrozenTouched = false;
let edFrozenBaseline = null;
let edLayersTouched = false;
let edLayersBaseline = "";
let edTarget = { kind: "board", col: 0, row: 0 };
let edPickerKind = "op";
let edPickerOpDim = "core";
let edPickerEqDim = "role";
let edPickerSubCat = "all";
let edPickerPool = "all";
let edBenchSlots = Array.from({ length: 10 }, () => null);
let edEquipSlots = Array.from({ length: 5 }, () => null);
let edDragPayload = null;

// ── 预设阵容编辑器状态 ──
let presetsState = { version: 1, active_id: "", enabled: false, presets: [] };
let activePresetLive = null;
let presetDraft = {
  id: "",
  name: "",
  map_id: "m01",
  mode: "assist",
  lock_positions: true,
  auto_sell_non_preset: false,
  buy_extra_copies: true,
  units: [],
  reserve_ops: [],
  notes: "",
};
let presetDraftLoaded = false;
let presetBrushOp = null;
let presetBrushSource = "lib";
let opClickMode = "reserve";
let presetSelectedCell = null;
let presetDragPayload = null;
let opGroupDim = "core";
let opSubCat = "all";
let opRoleFilter = "all";
let opTierFilter = "all";
let opPoolFilter = "all";
let opSearchQuery = "";

// ── 通用纯工具函数 ──
function escHtml(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function jsAttr(v) {
  return JSON.stringify(String(v ?? ""))
    .replace(/'/g, "&#39;")
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e");
}

function facingArrow(f) {
  return ({ right: "→", left: "←", up: "↑", down: "↓" })[f] || "";
}

function nextFacing(f) {
  const seq = ["right", "down", "left", "up"];
  const i = seq.indexOf(f);
  return seq[(i + 1) % seq.length];
}

function clamp01(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(1, n));
}

function finiteOrNull(v) {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function safeNormRect(item, fbW = 0.06, fbH = 0.08) {
  if (!item || typeof item !== "object") return null;
  if (Array.isArray(item.norm_rect) && item.norm_rect.length >= 4) {
    const raw4 = item.norm_rect.slice(0, 4);
    if (raw4.every(v => v !== null && v !== undefined && v !== "")) {
      const vals = raw4.map(Number);
      if (vals.every(Number.isFinite)) {
        const [x0, y0, w0, h0] = vals;
        if (w0 <= 0 || h0 <= 0 || x0 >= 1 || y0 >= 1 || x0 + w0 <= 0 || y0 + h0 <= 0) return null;
        const rx = Math.max(0, x0);
        const ry = Math.max(0, y0);
        const x2 = Math.min(1, x0 + w0);
        const y2 = Math.min(1, y0 + h0);
        if (rx >= 1 || ry >= 1 || x2 <= rx || y2 <= ry) return null;
        const rw = Math.min(1 - rx, Math.max(0.01, x2 - rx));
        const rh = Math.min(1 - ry, Math.max(0.01, y2 - ry));
        return (Number.isFinite(rw) && Number.isFinite(rh) && rw > 0 && rh > 0) ? [rx, ry, rw, rh] : null;
      }
    }
  }
  const nx = finiteOrNull(item.norm_x);
  const ny = finiteOrNull(item.norm_y);
  if (nx !== null && ny !== null) {
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return null;
    const w = clamp01(fbW);
    const h = clamp01(fbH);
    if (w <= 0 || h <= 0) return null;
    const rx = Math.max(0, Math.min(1 - Math.min(w, 0.01), nx - w * 0.5));
    const ry = Math.max(0, Math.min(1 - Math.min(h, 0.01), ny - h * 0.5));
    const rw = Math.min(w, 1 - rx);
    const rh = Math.min(h, 1 - ry);
    return (rw > 0 && rh > 0) ? [rx, ry, rw, rh] : null;
  }
  return null;
}

function estimateCellNormPoint(col, row, shopExpanded) {
  const key = shopExpanded ? "expanded" : "collapsed";
  const raw = mapCameras && Array.isArray(mapCameras[key]) ? mapCameras[key] : null;
  let corners = DEFAULT_CAMERA_CORNERS[key];
  if (raw && raw.length >= 4) {
    const parsed = raw.map(pair => (Array.isArray(pair) && Array.isArray(pair[1]) ? pair[1] : null));
    if (parsed.every(pt => pt && pt.length >= 2 && Number.isFinite(Number(pt[0])) && Number.isFinite(Number(pt[1])))) {
      corners = parsed.map(pt => [Number(pt[0]), Number(pt[1])]);
    }
  }
  const [p00, p60, p04, p64] = corners;
  const u = (Number(col) + 0.5) / 6;
  const v = (Number(row) + 0.5) / 4;
  const topX = p00[0] + (p60[0] - p00[0]) * u;
  const topY = p00[1] + (p60[1] - p00[1]) * u;
  const botX = p04[0] + (p64[0] - p04[0]) * u;
  const botY = p04[1] + (p64[1] - p04[1]) * u;
  const nx = Math.max(0.02, Math.min(0.98, topX + (botX - topX) * v));
  const ny = Math.max(0.02, Math.min(0.98, topY + (botY - topY) * v));
  return [nx, ny];
}

function showToast(msg) {
  const el = byId("toast");
  if (!el) return;
  (document.querySelector("dialog[open]") || document.body).appendChild(el);
  el.textContent = String(msg || "");
  el.classList.add("show");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.classList.remove("show");
    toastTimer = null;
  }, 2600);
}

function renderAvatarHtml(name, sizeCls) {
  const op = opByName.get(name);
  const sz = sizeCls === "lg" ? 34 : (sizeCls === "sm" ? 20 : 24);
  const clsImg = sizeCls === "lg" ? "op-av op-av-lg" : (sizeCls === "sm" ? "op-av op-av-sm" : "op-av");
  const clsFb = sizeCls === "lg" ? "op-av-fallback lg" : (sizeCls === "sm" ? "op-av-fallback sm" : "op-av-fallback");
  const abbr = escHtml((op && op.profession ? op.profession[0] : (name ? name[0] : "?")));
  if (op && op.has_avatar) {
    const url = `/api/op-avatar?name=${encodeURIComponent(name)}`;
    return `<img class="${clsImg}" src="${url}" alt="" width="${sz}" height="${sz}" loading="lazy" decoding="async" onerror="this.outerHTML='<span class=&quot;${clsFb}&quot; aria-hidden=&quot;true&quot;>${abbr}</span>'" />`;
  }
  return `<span class="${clsFb}" aria-hidden="true">${abbr}</span>`;
}

// ── 攻击范围坐标旋转（严格对齐 combat_sim.compute_attack_cells） ──
function computeRotatedRange(col, row, offsets, facing) {
  const out = new Set();
  if (!Array.isArray(offsets) || !offsets.length) {
    out.add(`${col},${row}`);
    return out;
  }
  const f = facing || "right";
  offsets.forEach(pair => {
    if (!Array.isArray(pair) || pair.length < 2) return;
    const dx = Number(pair[0]) || 0;
    const dy = Number(pair[1]) || 0;
    let rx = dx;
    let ry = dy;
    if (f === "left") {
      rx = -dx;
      ry = -dy;
    } else if (f === "up") {
      rx = dy;
      ry = -dx;
    } else if (f === "down") {
      rx = -dy;
      ry = dx;
    }
    const tc = col + rx;
    const tr = row + ry;
    if (tc >= 0 && tc <= 6 && tr >= 0 && tr <= 3) {
      out.add(`${tc},${tr}`);
    }
  });
  return out;
}

function highlightBoardRange(gridId, col, row, opName, facing) {
  const grid = byId(gridId);
  if (!grid) return;
  grid.querySelectorAll(".in-range").forEach(el => el.classList.remove("in-range"));
  if (!opName) return;
  const op = opByName.get(opName);
  if (!op || !Array.isArray(op.range_offsets) || !op.range_offsets.length) return;
  const cells = computeRotatedRange(col, row, op.range_offsets, facing || "right");
  cells.forEach(key => {
    const el = grid.querySelector(`[data-xy="${key}"]`);
    if (el) el.classList.add("in-range");
  });
}

function clearBoardRange(gridId) {
  const grid = byId(gridId);
  if (!grid) return;
  grid.querySelectorAll(".in-range").forEach(el => el.classList.remove("in-range"));
}
