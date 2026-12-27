// This view never sends paths or arbitrary download URLs to the local server.
const refreshModelLibrary = (() => {
  const panel = byId("modelLibrary");
  const rows = byId("libraryRows");
  const notice = byId("libraryNotice");
  const search = byId("librarySearch");
  const filters = byId("libraryFilters");
  const sync = byId("librarySync");
  let models = [], filter = "all", timer = null, generation = 0;

  function element(tag, text, cls) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text) node.textContent = text;
    return node;
  }

  function button(text, onClick, primary = false) {
    const node = element("button", text, "btn btn-xs" + (primary ? " btn-primary" : ""));
    node.type = "button";
    node.onclick = onClick;
    return node;
  }

  function say(text, failed = false) {
    notice.textContent = text;
    notice.classList.toggle("failed", failed);
  }

  function busy(value) {
    panel.setAttribute("aria-busy", String(value));
    sync.disabled = value;
    for (const node of rows.querySelectorAll("button")) node.disabled = value;
  }

  function choose(id) {
    byId("selBrain").value = "onnx";
    syncCustomSelect(byId("selBrain"));
    setBrainZone(brainZone, id);
    onModelChange();
    renderCoopModels();
    byId("utilityDock").close();
    showToast("已选用该模型，下次启动任务时生效");
  }

  function render() {
    rows.replaceChildren();
    const term = search.value.trim().toLowerCase();
    for (const model of models) {
      const {id, name, description, adapter, installed, published, version, present} = model;
      const upgrade = published && installed && installed !== version;
      if (filter === "local" && !present || filter === "updates" && !upgrade) continue;
      if (![name, description, adapter, id].join(" ").toLowerCase().includes(term)) continue;
      const row = element("article", "", "library-row");
      row.dataset.modelId = id;
      const summary = element("div", "", "library-text");
      const header = element("div", "", "library-name");
      const badge = upgrade ? "可更新" : installed ? "已安装" : present ? "本机已有" : "未安装";
      header.append(element("strong", name), element("span", badge, present ? "local" : ""));
      const size = model.download_bytes;
      const amount = size > 100000 ? (size / 1e6).toFixed(1) + " MB" : Math.ceil(size / 1000) + " KB";
      const info = [adapter === "onnx" ? "ONNX" : "AlphaArk", id,
                    upgrade ? installed + " → " + version : (installed || version)];
      const signature = model.interface;
      if (installed && signature) {
        info.push(`${signature.encoder} · ${signature.obs_dim} 维 / ${signature.num_actions} 动作`);
        info.push("掩码 " + signature.mask_dtype);
      }
      if (published && (!present || upgrade)) info.push(size ? "需下载 " + amount : "已有缓存");
      summary.append(header, element("p", description), element("small", info.join("  ·  ")));
      const actions = element("div", "", "library-actions");
      if (published && (!installed || upgrade)) {
        actions.append(button(upgrade ? "更新" : present ? "核验并登记" : "安装",
                              () => submit("install", id), true));
      }
      if (installed) {
        actions.append(button("校验", () => submit("verify", id)));
      }
      for (const previous of model.versions.filter(v => v !== installed)) {
        actions.append(button("切换至 " + previous, () => submit("use", id, previous)));
      }
      if (present) {
        for (const profile of model.profiles || []) {
          if (!availableModels.some(m => m.id === profile.id)) continue;
          actions.append(button(profile.label, () => choose(profile.id)));
        }
      }
      row.append(summary, actions);
      rows.append(row);
    }
    if (models.length && !rows.childElementCount) {
      rows.append(element("p", filter === "updates" ? "当前没有匹配的更新。" : "没有匹配的模型。"));
    }
    busy(panel.getAttribute("aria-busy") === "true");
  }

  async function refresh(afterChange = false) {
    clearTimeout(timer);
    const token = ++generation;
    try {
      const response = await fetch("/api/model-library", { cache: "no-store" });
      if (!response.ok) throw Error("无法读取模型库，请使用本机工作台。");
      const state = await response.json();
      if (token !== generation) return;
      busy(state.busy);
      say(state.message || "点击「检查更新」从 GitHub 获取模型目录。已安装的模型可离线使用。", state.failed);
      if (state.busy) {
        timer = setTimeout(() => refresh(true), 500);
        return;
      }
      if (afterChange && !state.failed) await loadMeta();
      if (token !== generation) return;
      models = state.models || [];
      byId("libraryTools").hidden = !models.length;
      byId("libraryCount").textContent = models.length
        ? "本机 " + models.filter(m => m.present).length + " / " + models.length + " 个模型包  ·  游戏 2.8.01"
        : "按需安装，共享组件自动复用";
      render();
    } catch (err) {
      if (token === generation) { busy(false); say(err.message, true); }
    }
  }

  async function submit(action, id = "", version = "") {
    ++generation;
    clearTimeout(timer);
    busy(true);
    say("正在提交请求…");
    try {
      const response = await fetch("/api/model-library", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, id, version }),
      });
      const result = await response.json();
      if (!response.ok) throw Error(result.message || result.error || "无法执行模型库操作");
      await refresh(true);
    } catch (err) { busy(false); say(err.message, true); }
  }

  sync.onclick = () => submit("sync");
  search.oninput = render;
  filters.onclick = event => {
    if (!event.target.dataset.filter) return;
    filter = event.target.dataset.filter;
    for (const item of filters.children) item.setAttribute("aria-pressed", String(item.dataset.filter === filter));
    render();
  };
  return refresh;
})();
