// This view never sends paths or arbitrary download URLs to the local server.
const refreshModelLibrary = (() => {
  const panel = byId("modelLibrary");
  const rows = byId("libraryRows");
  const notice = byId("libraryNotice");
  const search = byId("librarySearch");
  const filters = byId("libraryFilters");
  const sync = byId("librarySync");
  const openImport = byId("libraryImport");
  const importer = byId("libraryImportPanel");
  const files = byId("libraryFile");
  const preview = byId("libraryPreview");
  const fields = byId("libraryFields");
  const confirm = byId("libraryConfirm");
  const slug = byId("librarySlug");
  const version = byId("libraryVersion");
  const nameField = byId("libraryName");
  const playMode = byId("libraryMode");
  const modes = {both: "单人和联机", solo: "仅单人", coop: "仅联机"};
  let selection = null;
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
    sync.disabled = openImport.disabled = value;
    for (const input of importer.querySelectorAll("input, select, button")) input.disabled = value;
    confirm.disabled = value || !selection;
    for (const node of rows.querySelectorAll("button")) node.disabled = value;
  }

  function choose(id, zone) {
    byId("selBrain").value = "onnx";
    syncCustomSelect(byId("selBrain"));
    if (zone === "solo") byId("selBrain").dataset.solo = "onnx";
    setBrainZone(zone, id);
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
      if (![name, description, adapter, id, model.author].join(" ").toLowerCase().includes(term)) continue;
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
      if (model.author) info.push("作者 " + model.author);
      if (model.play_mode && model.play_mode !== "both") info.push(modes[model.play_mode]);
      if (model.facing) info.push("自主朝向");
      if (model.items) info.push("检索采购");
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
          const zone = model.play_mode === "solo" || model.play_mode === "coop" ? model.play_mode : brainZone;
          const options = zone === "coop" ? coopModels : availableModels;
          if (!options.some(m => m.id === profile.id)) continue;
          const label = zone === brainZone ? profile.label : (zone === "coop" ? "联机选用" : "单人选用");
          actions.append(button(label, () => choose(profile.id, zone)));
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
      openImport.hidden = state.allow_import === false;
      if (openImport.hidden) setImportOpen(false);
      updateTarget();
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

  function setImportOpen(open) {
    openImport.setAttribute("aria-expanded", String(open));
    importer.hidden = !open;
    fields.hidden = true;
    files.value = "";
    selection = null;
    preview.replaceChildren();
    updateTarget();
    confirm.disabled = true;
    if (open) files.focus();
  }

  function updateTarget() {
    const id = selection?.id || "local_" + slug.value.trim();
    const current = models.find(m => m.id === id)?.installed;
    byId("libraryTarget").textContent = !selection ? "" : (current
      ? id + " 当前版本为 " + current + "。导入新版本后仍可切回。"
      : "安装为 " + id);
  }

  async function sendFiles(action, header, parts) {
    // Fixed slots and local file contents only. No filesystem paths or remote uploads.
    const body = new Blob([JSON.stringify(header) + "\n", ...parts],
                          { type: "application/x-stronghold-model" });
    const response = await fetch("/api/model-library/" + action, { method: "POST", body });
    const result = await response.json();
    if (!response.ok) throw Error(result.error || result.message || "无法导入模型");
    return result;
  }

  async function previewFiles() {
    const picked = Array.from(files.files);
    preview.replaceChildren();
    selection = null;
    fields.hidden = true;
    updateTarget();
    busy(true);
    try {
      if (!picked.length) return;
      if (picked.some(file => !file.size)) throw Error("选择的文件为空，请重新选择。");
      const pack = picked.find(file => file.name.endsWith(".shmodel"));
      if (pack) {
        if (picked.length !== 1) throw Error("一次请选择一个 .shmodel 模型包。");
        if (pack.size > 513 * 1024 * 1024) throw Error("模型包超过 513 MiB。");
        say("正在读取文件清单和 SHA-256…");
        const info = await sendFiles("preview", { kind: "package" }, [pack]);
        selection = { id: info.id, header: { kind: "package", sha256: info.sha256 }, parts: [pack] };
        preview.append(
          element("strong", info.name + " · " + info.version + (info.author ? " · 作者 " + info.author : "")),
          element("div", (modes[info.play_mode] || modes.both) + " · " + info.description),
          element("div", info.files.join(" · ")),
          element("code", "SHA-256 " + info.sha256)
        );
        say("已读取清单，请与作者提供的摘要核对。确认导入后将校验文件并试运行。");
      } else {
        const policy = picked.find(file => file.name.endsWith(".onnx"));
        if (!policy) throw Error("请选择 ONNX 主模型或 .shmodel 模型包。");
        const stem = policy.name.slice(0, -5);
        const slots = [".onnx", ".facing.npz", ".item.npz"].map(s => picked.find(f => f.name === stem + s));
        const parts = slots.filter(Boolean);
        if (parts.some(file => file.size > 256 * 1024 * 1024)
            || parts.reduce((sum, file) => sum + file.size, 0) > 512 * 1024 * 1024) {
          throw Error("模型单文件上限 256 MiB，合计上限 512 MiB。");
        }
        if (parts.length !== picked.length || (slots[2] && !slots[1])) {
          throw Error("附属网络须与唯一的 ONNX 同名，采购网络还需要朝向网络。");
        }
        fields.hidden = false;
        slug.value = stem.toLowerCase().replace(/^local_/, "").replace(/[^a-z0-9_-]+/g, "_")
                         .replace(/^[^a-z0-9]+|_+$/g, "").slice(0, 46);
        nameField.value = stem.slice(0, 80);
        version.value = "1";
        playMode.value = "both";
        selection = { header: { kind: "onnx", sizes: slots.map(f => f?.size || 0) }, parts };
        preview.textContent = parts.map(f => f.name).join(" · ");
        say("请核对名称、ID 和版本号。同一 ID 的新权重需要使用新版本号。");
      }
      updateTarget();
    } catch (err) { say(err.message, true); }
    finally { busy(false); }
  }

  async function importFiles() {
    if (!selection) return;
    const header = { ...selection.header };
    if (header.kind === "onnx") {
      header.id = slug.value.trim();
      header.name = nameField.value.trim();
      header.version = version.value.trim();
      header.play_mode = playMode.value;
      if (!/^[a-z0-9][a-z0-9_-]{0,45}$/.test(header.id)) {
        say("请输入模型 ID，首位为小写字母或数字，可使用下划线和连字符。", true);
        slug.focus();
        return;
      }
      if (!header.version) { say("请填写版本号。", true); version.focus(); return; }
    }
    const id = selection.id || "local_" + header.id;
    ++generation;
    clearTimeout(timer);
    busy(true);
    say("正在本机校验文件并检查推理接口…");
    try {
      await sendFiles("import", header, selection.parts);
      setImportOpen(false);
      search.value = id;
      filters.querySelector('[data-filter="all"]').click();
      await refresh(true);
    } catch (err) { busy(false); say(err.message, true); }
  }

  openImport.onclick = () => setImportOpen(importer.hidden);
  byId("libraryCancel").onclick = () => setImportOpen(false);
  files.onchange = previewFiles;
  slug.oninput = updateTarget;
  confirm.onclick = importFiles;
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
