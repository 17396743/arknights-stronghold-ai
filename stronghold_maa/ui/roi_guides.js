// 预览直接使用后端下发的原图像素框。拖动时只做临时投影，松手后重算。
const ROI_GUIDE_KEYS = {
  all: "viewport", ai: "classic_cards", labels: "classic_cards", confirm: "classic_cards", controls: "right_controls",
  board: "board_area", hand: "hand_area", equip: "equip_row",
};

function showRoiGuide(mode) {
  roiState.guide = mode;
  selectRoiNode(ROI_GUIDE_KEYS[mode], true);
}

function roiReferenceOnly(key) {
  return !roiState.shopExpanded && ["board_area", "hand_area", "equip_row"].includes(key);
}

function drawBoardRoi(layer, cells, project, occupied, overlaps = []) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 " + roiState.frameW + " " + roiState.frameH);
  svg.setAttribute("preserveAspectRatio", "none");
  for (const cell of cells) {
    const review = overlaps.find(([x, y]) => x === cell.col && y === cell.row)?.[2];
    const fields = ["boundary", "sample"];
    if ((review === "core" || review === "upper") && cell[review]) fields.push(review);
    for (const field of fields) {
      const polygon = document.createElementNS(ns, "polygon");
      polygon.setAttribute("points", cell[field].map(pair => project(pair).join(",")).join(" "));
      polygon.setAttribute("class", "roi-cell-" + field);
      if (field === "sample" && occupied?.some(([x, y]) => x === cell.col && y === cell.row)) {
        polygon.classList.add("is-occupied");
      }
      polygon.setAttribute("vector-effect", "non-scaling-stroke");
      svg.appendChild(polygon);
    }
    const [x,y] = project(cell.boundary[3]);
    const label = document.createElementNS(ns, "text");
    label.setAttribute("x", x + 0.006 * roiState.frameW);
    label.setAttribute("y", y - 0.005 * roiState.frameW);
    label.setAttribute("font-size", Math.max(8, roiState.frameW * 0.010));
    label.textContent = cell.col + "," + cell.row;
    svg.appendChild(label);
  }
  layer.appendChild(svg);
}

function centerRoiSelection() {
  if (!roiState.zoom) return;
  const inner = document.getElementById("roiStageInner");
  const outer = inner.parentElement;
  const [x, y, w, h] = _getRoiRect(roiState.activeKey);
  outer.scrollLeft = (x + w / 2) * inner.offsetWidth - outer.clientWidth / 2;
  outer.scrollTop = (y + h / 2) * inner.offsetHeight - outer.clientHeight / 2;
}

function toggleRoiZoom() {
  roiState.zoom = !roiState.zoom;
  _updateRoiStageAspect();
  centerRoiSelection();
  document.getElementById("roiStageInner").focus({preventScroll: true});
}

function setRoiUnits(pixels) {
  roiState.pixels = pixels;
  syncRoiCoordInputs();
}

function roiPixels(rect) {
  const w = roiState.frameW, h = roiState.frameH;
  const [x, y, width, height] = rect;
  const left = Math.round(x * w), top = Math.round(y * h);
  return [left, top, Math.round((x + width) * w) - left, Math.round((y + height) * h) - top];
}

function roiStepKey(ev) {
  const directions = { ArrowUp: [0,-1], ArrowDown: [0,1], ArrowRight: [1,0], ArrowLeft: [-1,0] };
  const delta = directions[ev.key];
  if (!delta || roiDragState || ev.ctrlKey || ev.metaKey || roiReferenceOnly(roiState.activeKey)) return;
  ev.preventDefault();
  const key = roiState.activeKey;
  const pos = roiPixels(_getRoiRect(key));
  const dims = [roiState.frameW, roiState.frameH];
  const step = ev.shiftKey ? 10 : 1;
  for (let i = 0; i < 2; i++) {
    if (!delta[i]) continue;
    const idx = ev.altKey ? i + 2 : i;
    pos[idx] = Math.max(0, Math.min(pos[idx] + step * delta[i], dims[i] - pos[ev.altKey ? i : i + 2]));
  }
  _setRoiRect(key, pos.map((v,i) => v / dims[i % 2]));
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
  queueRoiPreview();
}

// 试读只针对一个确定的帧和草稿。拖动、换帧或关窗后，迟到的结果不得贴回新框。
let roiReadout = null;
function roiReadKey() {
  return JSON.stringify({frame_id: roiState.frameId, config: roiDraftConfig(),
    mode: roiState.guide === "ai" ? "ai" : "full"});
}

async function readRoiDraft() {
  if (roiReadout?.busy || !roiState.frameId || !roiState.shopExpanded) return;
  if (roiState.guide === "all") showRoiGuide("labels");
  const request = {key: roiReadKey(), busy: true};
  roiReadout = request;
  renderRoiGuides();
  try {
    const response = await fetch("/api/roi-config/read", {
      method: "POST", headers: {"Content-Type":"application/json"}, body: request.key,
    });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || "试读失败");
    if (data.frame_id === roiState.frameId) request.data = data;
  } catch (err) {
    request.error = err.message;
  } finally {
    request.busy = false;
    if (roiReadout === request) renderRoiGuides();
  }
}

function renderRoiReadout(hasImage, mode) {
  const button = document.getElementById("roiRead");
  const summary = document.getElementById("roiReadSummary");
  const busy = Boolean(roiReadout?.busy);
  button.disabled = !hasImage || !roiState.shopExpanded || busy;
  button.textContent = busy ? "试读中…" : mode === "ai" ? "AI 试读" : "试读本帧";
  summary.hidden = true;
  summary.textContent = "";
  if (!hasImage || !roiState.shopExpanded || !roiReadout || mode === "all") return;
  summary.hidden = false;
  const same = roiReadout.key === roiReadKey();
  const data = same ? roiReadout.data : null;
  summary.classList.toggle("is-warning", !same || Boolean(roiReadout.error));
  if (!data) {
    summary.textContent = !same ? "画面或识别区已改变，请重新试读。" :
      roiReadout.error || "正在本地试读当前草稿，不保存也不操作游戏。";
    return;
  }
  if (mode === "ai") {
    const n = data.slots.filter(s => s.name).length;
    const faces = !data.faces_ready ? "未安装卡面模型" : !data.stable ? "画面在移动，请重新抓帧" : "识别 " + n + " / 6 格";
    const money = !data.digits_ready ? "未安装数字模型" : data.money == null ? "资金待核对" :
      "资金 " + data.money + "（" + Math.round(data.money_confidence * 100) + "%）";
    summary.textContent = faces + " · " + money + " · 空位和低置信度结果留空";
    summary.classList.toggle("is-warning", !data.stable || !data.faces_ready || data.money == null);
    return data;
  }
  if (mode === "board") {
    const map = data.map_id ? data.map_id.toUpperCase() + " · " : "";
    summary.classList.toggle("is-warning", !data.board);
    const excluded = (data.board_overlaps || []).map(([x, y]) => "(" + x + "," + y + ")");
    const review = excluded.length ? " · 虚线框已排除邻格立绘 " + excluded.join(" ") : "";
    summary.textContent = map + (data.board ? "检出占用 " + data.board.length + " 格，金色框为已占用位置" + review :
      data.covered ? "详情遮挡棋盘，关闭详情后重新抓一帧" : "未确认地图，仅显示取样框");
    return data;
  }
  if (mode === "hand" || mode === "equip") {
    const slots = data[mode] || [];
    const count = state => slots.filter(value => value === state).length;
    summary.textContent = "检出占用 " + count("occupied") + " 格 · 遮挡 " + count("occluded") + " 格";
    return data;
  }
  const val = n => n == null ? "未读到" : n;
  summary.textContent = [
    "第 " + val(data.round_num) + " 回合", "生命 " + val(data.hp), "资金 " + val(data.money),
    "等级 " + val(data.level), "升级 " + val(data.upgrade_cost), "刷新 " + val(data.refresh_cost),
    "剩余可放 " + val(data.remaining_deploy), data.promo ? "晋升选牌" : "", data.frozen ? "已冻结" : "",
  ].filter(Boolean).join("   ·   ");
  return data;
}

function slotReadout(item, slot) {
  if (!item || !slot) return;
  let text = slot.selected ? "已选中" : (slot.name || (slot.uncertain ? "待核对" : "—"));
  if (!slot.selected && slot.name) {
    text += slot.price == null ? " · 价格未知" : " · " + slot.price + " 金";
    if (slot.uncertain) text += " · 待核对";
  }
  addRoiValue(item, text, !slot.selected && (slot.uncertain || Boolean(slot.name && slot.price == null)));
}

function addRoiValue(item, text, warning) {
  const result = document.createElement("strong");
  result.textContent = text;
  result.title = text === "—" ? "未读到商品" : text;
  result.className = "roi-read-value";
  result.classList.toggle("is-warning", Boolean(warning));
  item.appendChild(result);
}

function renderRoiGuides() {
  const info = roiState.classic;
  const layer = document.getElementById("roiGuides");
  const detail = document.getElementById("roiDetails");
  const crops = document.getElementById("roiCrops");
  if (!layer || !detail || !crops) return;
  const mode = roiState.guide;
  const focused = mode !== "all" && info && info.cards;
  const image = document.getElementById("roiStageImg");
  const hasImage = image && image.complete && image.naturalWidth === roiState.frameW
    && image.naturalHeight === roiState.frameH && roiState.hasScreenshot && image.dataset.frame === roiState.frameId;
  document.getElementById("roiThemeHint").textContent = info && info.detected
    ? "经典 · " + Math.round(info.scale * 100) + "%" : "经典参考";
  document.querySelectorAll("#roiGuideBar [data-guide]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.guide === mode));
  });
  layer.replaceChildren();
  crops.replaceChildren();
  detail.hidden = !(focused && hasImage);
  crops.dataset.layout = mode;
  const reading = renderRoiReadout(hasImage, mode);
  if (!focused) return;
  const key = ROI_GUIDE_KEYS[mode];
  const parent = roiState.effective[key];
  const live = roiPixels(_getRoiRect(key));
  const original = parent ? roiPixels(parent) : live;
  const project = (r) => {
    if (!r || !original[2] || !original[3]) return r;
    return r.map((v,i) => {
      const axis = i % 2;
      const scale = live[axis + 2] / original[axis + 2];
      return Math.round(i < 2 ? live[axis] + (v - original[axis]) * scale : v * scale);
    });
  };
  const outline = (r, name, label) => {
    const [x,y,w,h] = project(r);
    const div = document.createElement("span");
    div.className = "roi-guide-" + name;
    div.style.left = (100 * x / roiState.frameW) + "%";
    div.style.top = (100 * y / roiState.frameH) + "%";
    div.style.width = (100 * w / roiState.frameW) + "%";
    div.style.height = (100 * h / roiState.frameH) + "%";
    if (label) div.textContent = label;
    layer.appendChild(div);
  };
  const crop = (r, name) => {
    const [x, y, w, h] = project(r);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, w);
    canvas.height = Math.max(1, h);
    canvas.className = "roi-preview-" + name;
    canvas.title = x + ", " + y + " · " + w + " × " + h + " px";
    if (hasImage) canvas.getContext("2d").drawImage(image, x, y, w, h, 0, 0, w, h);
    return canvas;
  };
  const add = (label, pairs) => {
    if (!hasImage) return;
    const item = document.createElement("div");
    const tag = document.createElement("span");
    tag.textContent = label;
    item.appendChild(tag);
    for (const [rect, name] of pairs) item.appendChild(crop(rect, name));
    crops.appendChild(item);
    return item;
  };
  const title = document.getElementById("roiDetailTitle");
  const hint = document.getElementById("roiDetailHint");
  if (mode === "ai") {
    title.textContent = "AI 校准 · 本地试读";
    hint.textContent = "拖动六卡区域，或在左侧选择右下资金数字，调整后点 AI 试读。";
    for (const c of info.cards) {
      const slot = reading?.slots[c.slot];
      const label = "#" + c.slot;
      const face = slot?.face || c.card;
      outline(face, "name", label);
      const item = add(label, [[face, "face"]]);
      if (slot && item) {
        addRoiValue(item, slot.name ? slot.name + " " + Math.round(slot.confidence * 100) + "%" : "—", false);
      }
    }
    if (reading?.money_box) {
      outline(reading.money_box, "price");
      add("资金", [[reading.money_box, "number"]]);
    }
    return;
  }
  if (mode === "board") {
    const cells = roiState.guides?.board || [];
    drawBoardRoi(layer, cells, project, reading?.board, reading?.board_overlaps);
    detail.hidden = false;
    title.textContent = cells.length ? "棋盘 · 7 列 × 4 行" : "棋盘超出画面，请检查主框";
    hint.textContent = roiState.shopExpanded
      ? "白线为透视格边界，青框为占用取样区。坐标按列、行显示。"
      : "收起态仅供位置对照，展开商店后可调整。";
    return;
  }
  if (mode === "hand" || mode === "equip") {
    const slots = roiState.guides?.[mode] || [];
    title.textContent = mode === "hand" ? "整备区 · 10 格" : "装备区 · 5 格";
    hint.textContent = roiState.shopExpanded ? "按从左到右的实际槽位裁切" : "收起态仅供位置对照，展开商店后可调整。";
    for (const [index, rect] of slots.entries()) {
      outline(rect, "slot", "#" + index);
      const item = add("#" + index, [[rect, "slot"]]);
      const state = reading?.[mode]?.[index];
      if (item && state) {
        const value = {occupied:"占用", occluded:"遮挡", none:"未检出"}[state];
        addRoiValue(item, value, state === "occluded");
      }
    }
    return;
  }
  const isControls = mode === "controls";
  document.getElementById("roiDetailTitle").textContent = isControls ? "右侧数字" :
    mode === "confirm" ? "确认购买区域" : "价签与卡名";
  document.getElementById("roiDetailHint").textContent = isControls
    ? "核对小圆圈内的费用与人数尾数" : "原图裁切 · 槽位固定，低等级左侧可为空";
  if (isControls) {
    outline(info.refresh_cost, "price");
    outline(info.remaining_deploy, "name");
    add("刷新费", [[info.refresh_cost, "price"]]);
    add("剩余人数", [[info.remaining_deploy, "number"]]);
    return;
  }
  for (const c of info.cards) {
    const label = "#" + c.slot;
    outline(c.card, "card", label);
    const confirm = mode === "confirm";
    if (!confirm) outline(c.price, "price");
    outline(confirm ? c.confirm : c.name, "name");
    const item = add(label, confirm ? [[c.confirm, "name"]] : [[c.price, "price"], [c.name, "name"]]);
    slotReadout(item, reading?.slots[c.slot]);
  }
}
