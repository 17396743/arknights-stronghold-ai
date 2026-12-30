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
  let selection = null;
  let models = [], filter = "all", timer = null, generation = 0;

  const cloud = byId("libraryCloud");
  const cloudStatus = byId("libraryCloudStatus");
  const seen = byId("librarySeen");
  const filterBy = key => filters.querySelector('[data-filter="' + key + '"]');
  const modesCommunity = {
    alphaark_native_compat: "原生权重",
    alphaark_custom_rust_runtime: "需要专用引擎",
    alphaark_cond_runtime: "需要条件模型引擎",
    onnx_maa_classify: "视觉识别",
    pytorch_checkpoint: "PyTorch 权重",
    js_bundle: "需要 JS 运行环境",
  };
  const communityStatusBadges = {
    ready_selectable: ["已就绪", "local"],
    installed_weights_only: ["权重已落盘", "local"],
    reusable_local: ["可零下载复用", "local"],
    unlicensed_blocked: ["未声明许可", "blocked"],
    verify_failed: ["校验异常", "warn"],
  };
  const formatMB = bytes => (Number(bytes || 0) / 1e6).toFixed(1) + " MB";
  function communitySizeSummary(p) {
    if (p.status === "ready_selectable" || p.status === "installed_weights_only") return "已校验落盘";
    if (p.status === "reusable_local") return "可零下载复用 " + formatMB(p.reusable_bytes || p.size);
    if (p.status === "unlicensed_blocked" || !p.installable) return formatMB(p.size);
    if ((p.reusable_bytes || 0) > 0) {
      return "可复用 " + formatMB(p.reusable_bytes) + " / 需下载 " + formatMB(p.download_bytes);
    }
    return "需下载 " + formatMB(p.download_bytes || p.size);
  }
  let feeds = {}, sequence = 0, checking = false, posting = false;
  let actionMessage = "", actionFailed = false, previewing = false;
  let nextCheck = 0, autoTimer = null;
  const updates = m => !m.incomplete && m.published && m.installed && m.installed !== m.version;
  const additions = () => models.filter(m => !m.incomplete && !m.installed && (feeds.added || []).includes(m.id));
  const community = () => feeds.community || [];
  const section = () => filter === "community" ? "community" : "official";

  function displayCloud() {
    const changes = community().filter(p => p.change).length;
    const changed = models.filter(updates).length;
    const added = additions().length;
    const hints = [];
    if (changed) hints.push(changed + " 个模型可更新");
    if (added) hints.push(added + " 个新模型");
    if (changes) hints.push("社区 " + changes + " 条新动态");
    for (const node of document.querySelectorAll(".library-open, #dtabModel")) {
      node.classList.toggle("library-unread", hints.length > 0);
      node.title = hints.join("，") || "模型库";
      node.setAttribute("aria-label", hints.length ? "模型库，" + node.title : "模型库");
    }
    filterBy("updates").textContent = changed ? "可更新 " + changed : "可更新";
    const tab = filterBy("community");
    tab.hidden = !community().length && !feeds.checked?.community && !feeds.errors?.community;
    tab.textContent = "社区" + (community().length ? " " + community().length : "");
    tab.classList.toggle("library-unread", changes > 0);
    filterBy("all").classList.toggle("library-unread", added > 0);
    const info = [];
    const time = date => {
      const t = new Date(date * 1000);
      return (t.getMonth() + 1) + "/" + t.getDate() + " " +
        String(t.getHours()).padStart(2, "0") + ":" + String(t.getMinutes()).padStart(2, "0");
    };
    const failed = Object.keys(feeds.errors || {}).length > 0;
    if (checking) info.push("正在检查 GitHub 模型目录…");
    if (sequence) info.push("正式目录 R" + sequence);
    if (failed) {
      const last = source => feeds.checked?.[source] ? time(feeds.checked[source]) : "";
      const {official, community} = feeds.errors;
      if (official && official === community && last("official") === last("community")) {
        info.push(official);
        if (last("official")) info.push("上次成功 " + last("official"));
      } else {
        for (const [source, name] of [["official", "正式目录"], ["community", "社区清单"]]) {
          const error = feeds.errors[source];
          if (error) info.push(name + (last(source) ? "（上次成功 " + last(source) + "）" : "") + " " + error);
        }
      }
      if (feeds.automatic) info.push("每 5 分钟重试");
    } else if (!checking && feeds.checked?.official) {
      info.push("上次检查 " + time(Math.max(...Object.values(feeds.checked))));
    }
    if (hints.length) info.push(hints.join("，"));
    else if (!checking && !failed && feeds.checked?.official && feeds.automatic) info.push("已是最新");
    cloud.hidden = !info.length;
    cloudStatus.textContent = info.join("  ·  ");
    cloud.classList.toggle("failed", failed);
    seen.hidden = checking || !(filter === "community" ? changes : filter === "all" && added);
    seen.textContent = filter === "community" ? "社区动态标为已读" : "新模型标为已读";
    search.placeholder = filter === "community" ? "搜索社区模型、项目或类型" : "搜索系列、名称、引擎或 ID";
    byId("libraryTools").hidden = !models.length && tab.hidden;
    if (!importer.hidden) return;
    say(actionMessage || (filter === "community"
      ? "社区模型支持零重复复用本机已验证权重、在线安装与完整性校验；未声明许可的包禁止安装。"
      : (feeds.automatic === false ? "点击「检查更新」获取目录。" : "自动检查仅同步目录，每 30 分钟一次，也可点击「检查更新」。") +
        "已安装的模型可离线使用。"), actionFailed);
  }

  // Only a local, digest-checked overlay can enable a reranker. The cloud
  // inventory may contain other checkpoints from the same upstream project.
  function localRerankers() {
    return weightIndex.economy.filter(w => w.base === "*" && w.path);
  }

  function attachEconomy(actions, item) {
    const current = byId("selModel").value;
    const base = weightIndex.bases[current] ? current : Object.keys(weightIndex.bases)[0];
    if (!base || !isValidModelId(base)) {
      actions.append(element("span", "请先安装原生基础模型"));
      return;
    }
    const label = base === current ? "搭配当前模型" : "搭配 " + weightIndex.bases[base].label.split("（")[0];
    actions.append(button(label, () => choose(base, item.id)));
  }

  function matchesModel(model, term, ...fields) {
    const family = modelFamily(model);
    // 直接搜索系列名时，避免把共用同一引擎的其他系列也列出来。
    if (modelFamilies.some(([known]) => known.toLowerCase() === term)) {
      return family.toLowerCase() === term;
    }
    return [family, model.name, model.id, ...fields].join(" ").toLowerCase().includes(term);
  }

  function arrangeRows() {
    const groups = groupModels(rows.children, row => row.dataset.family);
    const content = document.createDocumentFragment();
    for (const {label, items} of groups) {
      const title = element("h3", label, "model-family");
      title.append(element("span", String(items.length)));
      items[0].prepend(title);
      content.append(...items);
    }
    rows.replaceChildren(content);
  }

  function showLocalAdapters(term) {
    const entries = [
      ...availableModels.filter(m => m.bundled).map(m => ({
        id: m.id, name: m.display_name, info: m.desc, detail: m.arch_label, select: () => choose(m.id),
      })),
      ...localRerankers().map(w => ({
        id: w.id, name: w.name, detail: w.path, weight: w,
        info: "重排基础模型的可执行经济动作。摆位使用你选的权重，局面不完整时沿用原排序。",
      })),
    ];
    for (const entry of entries) {
      if (!matchesModel(entry, term, entry.info, entry.detail)) continue;
      const row = element("article", "", "library-row");
      row.dataset.family = modelFamily(entry);
      row.dataset.modelId = entry.id;
      const summary = element("div", "", "library-text");
      const header = element("div", "", "library-name");
      header.append(element("strong", entry.name), element("span", "随包已装", "local"));
      summary.append(header, element("p", entry.info), element("small", entry.detail));
      const actions = element("div", "", "library-actions");
      if (entry.weight) attachEconomy(actions, entry.weight);
      else actions.append(button("选用", entry.select));
      row.append(summary, actions);
      rows.append(row);
    }
  }

  function showCommunity(term) {
    const packs = [...community()].sort((a, b) => Number(!!b.change) - Number(!!a.change));
    for (const p of packs) {
      const type = p.status === "ready_selectable" ? "原生模型" : modesCommunity[p.mode] || "需另行适配";
      if (!matchesModel(p, term, type, p.mode, p.repo, p.version, p.notes, p.status_label)) continue;
      const row = element("article", "", "library-row");
      row.dataset.family = modelFamily(p);
      row.dataset.communityId = p.id;
      const summary = element("div", "", "library-text");
      const header = element("div", "", "library-name");
      header.append(element("strong", p.name), element("span", type));
      if (p.change) header.append(element("span", p.change === "new" ? "新收录" : "有变化", "fresh"));
      const badge = communityStatusBadges[p.status];
      if (badge) header.append(element("span", badge[0], badge[1]));
      const local = models.find(m => m.id === p.matches && m.installed && !m.incomplete);
      if (local) header.append(element("span", "已有同源权重", "local"));
      summary.append(header, element("p", p.notes), element("small", [
        p.repo, p.version, communitySizeSummary(p), p.license,
      ].join("  ·  ")));
      const actions = element("div", "", "library-actions");
      const installed = localRerankers().find(item => item.pack === p.id);
      if (installed) {
        summary.append(element("p", "本机已装 " + installed.name + "。其他上游文件需另行适配。"));
        attachEconomy(actions, installed);
      }
      if (p.status === "ready_selectable") {
        if (isValidModelId(p.selectable_profile_id)) {
          actions.append(button("选用", () => choose(p.selectable_profile_id)));
        }
        actions.append(button("校验", () => submit("community_verify", p.id)));
      } else if (p.status === "installed_weights_only") {
        actions.append(button("校验", () => submit("community_verify", p.id)));
      } else if (p.status === "reusable_local" && p.installable && p.status !== "unlicensed_blocked") {
        actions.append(button("复用并登记", () => submit("community_install", p.id), true));
      } else if (p.installable && p.status !== "unlicensed_blocked") {
        actions.append(button("安装", () => submit("community_install", p.id), true));
      }
      if (local) actions.append(button("查看本机模型", () => {
        search.value = local.name;
        filterBy("local").click();
      }));
      actions.append(button("复制项目地址", async () => {
        const link = "https://github.com/" + p.repo;
        try {
          await navigator.clipboard.writeText(link);
          showToast("已复制项目地址");
        } catch (_) { say(link); }
      }));
      row.append(summary, actions);
      rows.append(row);
    }
    arrangeRows();
    if (!rows.childElementCount) rows.append(element("p", term ? "没有匹配的社区模型。" : "暂无社区清单。"));
  }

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
    value = value || previewing;
    panel.setAttribute("aria-busy", String(value));
    sync.disabled = value || posting || checking;
    openImport.disabled = value;
    for (const input of importer.querySelectorAll("input, select, button")) input.disabled = value;
    confirm.disabled = value || !selection;
    for (const node of rows.querySelectorAll("button")) node.disabled = value;
  }

  function choose(id, economy) {
    byId("selBrain").value = "onnx";
    syncCustomSelect(byId("selBrain"));
    byId("selBrain").dataset.solo = "onnx";
    setBrainZone(brainZone, id);
    onModelChange();
    if (economy) {
      const sel = byId("selEconomy");
      if (byId("selModel").value !== id || !Array.from(sel.options).some(opt => opt.value === economy)) {
        say("经济权重暂不可用，请刷新模型库。", true);
        return;
      }
      sel.value = economy;
      syncCustomSelect(sel);
      weightChoiceChanged();
    }
    saveLaunchChoices();
    renderCoopModels();
    byId("utilityDock").close();
    showToast("已选用该模型，下次启动任务时生效");
  }

  function render() {
    rows.replaceChildren();
    displayCloud();
    const term = search.value.trim().toLowerCase();
    if (filter === "community") {
      showCommunity(term);
      busy(panel.getAttribute("aria-busy") === "true");
      return;
    }
    if (filter === "all" || filter === "local") showLocalAdapters(term);
    for (const model of models) {
      const {id, name, description, adapter, installed, published, version, present, incomplete} = model;
      const registered = incomplete ? model.active_version : installed;
      const upgrade = updates(model);
      if (filter === "local" && !present && !incomplete || filter === "updates" && !upgrade) continue;
      if (!matchesModel(model, term, description, adapter, model.author)) continue;
      const row = element("article", "", "library-row");
      row.dataset.family = modelFamily(model);
      row.dataset.modelId = id;
      const summary = element("div", "", "library-text");
      const header = element("div", "", "library-name");
      const badge = incomplete ? "文件不完整" : upgrade ? "可更新" : installed ? "已安装" : present ? "本机已有" : "未安装";
      const tone = incomplete ? "warn" : upgrade ? "fresh" : present ? "local" : "";
      header.append(element("strong", name), element("span", badge, tone));
      if (!incomplete && !installed && feeds.added?.includes(id)) header.append(element("span", "新上架", "fresh"));
      const size = model.download_bytes;
      const amount = size > 100000 ? (size / 1e6).toFixed(1) + " MB" : Math.ceil(size / 1000) + " KB";
      const info = [adapter === "onnx" ? "ONNX" : "AlphaArk", id,
                    upgrade ? installed + " → " + version : (registered || version)];
      if (model.author) info.push("作者 " + model.author);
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
      if (incomplete && registered && model.versions.includes(registered)) {
        actions.append(button("从缓存恢复 " + registered, () => submit("use", id, registered), true));
      }
      if (published && (incomplete ? !registered || registered === version : !installed || upgrade)) {
        actions.append(button(incomplete ? "重新安装" : upgrade ? "更新" : present ? "核验并登记" : "安装",
                              () => submit("install", id, version), true));
      }
      if (incomplete && !published && !openImport.hidden) {
        actions.append(button("重新导入", () => setImportOpen(true), true));
      }
      if (registered) {
        actions.append(button(incomplete ? "重新校验" : "校验", () => submit("verify", id)));
      }
      for (const previous of incomplete ? [] : model.versions.filter(v => v !== installed)) {
        actions.append(button("切换至 " + previous, () => submit("use", id, previous)));
      }
      if (present && !incomplete) {
        for (const profile of model.profiles || []) {
          if (!isValidModelId(profile.id)) continue;
          actions.append(button(profile.label, () => choose(profile.id)));
        }
      }
      row.append(summary, actions);
      rows.append(row);
    }
    arrangeRows();
    if ((models.length || term) && !rows.childElementCount) {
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
      if (state.busy) {
        busy(true);
        say(state.message, state.failed);
        timer = setTimeout(() => refresh(true), 500);
        return;
      }
      if (afterChange && !state.failed) await loadMeta();
      if (token !== generation) return;
      const {next_ms, ...next} = state.feeds || {};
      const changed = JSON.stringify(state.models) !== JSON.stringify(models) ||
        JSON.stringify(next) !== JSON.stringify(feeds);
      feeds = next;
      checking = !!feeds.checking;
      if (afterChange || !state.models) {
        actionMessage = state.message;
        actionFailed = state.failed;
      }
      // 页面恢复或轮询晚到时，0 表示已经到期，仍需安排下一次检查。
      if (!checking && Number.isFinite(next_ms) && next_ms >= 0) schedule(next_ms + 100);
      models = state.models || [];
      sequence = state.sequence || 0;
      openImport.hidden = state.allow_import === false;
      if (openImport.hidden) setImportOpen(false);
      updateTarget();
      const extra = availableModels.filter(m => m.bundled).length + localRerankers().length;
      const count = models.length ? "本机 " + models.filter(m => m.present && !m.incomplete).length + " / " + models.length + " 个模型包"
        : "按需安装，共享组件自动复用";
      byId("libraryCount").textContent = count + (extra ? " · 另含 " + extra + " 个随包组件" : "") + " · 游戏 2.8.01";
      busy(false);
      if (changed || !checking) render();
      if (checking) timer = setTimeout(() => refresh(), 750);
    } catch (err) {
      if (token === generation) {
        checking = false;
        busy(false);
        say(err.message, true);
        schedule(60000);
      }
    }
  }

  function schedule(delay) {
    clearTimeout(autoTimer);
    if (feeds.automatic === false) return;
    nextCheck = Date.now() + delay;
    autoTimer = setTimeout(() => { nextCheck = 0; check(); }, delay);
  }

  async function check(automatic = true) {
    if (automatic && (document.hidden || feeds.automatic === false || Date.now() < nextCheck)) return;
    if (posting || checking || panel.getAttribute("aria-busy") === "true") {
      if (automatic) schedule(60000);
      return;
    }
    if (!automatic) { actionMessage = ""; actionFailed = false; }
    posting = true;
    sync.disabled = true;
    try {
      const response = await fetch("/api/model-library", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({action: "check", automatic}),
      });
      if (!response.ok) throw Error("目录检查未启动，请使用本机工作台。");
      if (panel.getAttribute("aria-busy") !== "true") await refresh();
      else schedule(60000);
    } catch (err) {
      schedule(60000);
      if (!automatic) say(err.message, true);
    } finally {
      posting = false;
      sync.disabled = checking || panel.getAttribute("aria-busy") === "true";
    }
  }

  async function markRead() {
    const source = section();
    const token = feeds.tokens?.[source];
    if (!token) return;
    seen.disabled = true;
    try {
      const response = await fetch("/api/model-library", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({action: "seen", source, token}),
      });
      await refresh();
      if (!response.ok) say("目录有变化，请重新确认动态。", true);
    } catch (_) { say("暂时无法标记为已读，请稍后重试。", true); }
    finally { seen.disabled = false; }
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
    else displayCloud();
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
    previewing = true;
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
          element("div", "单人和联机通用 · " + info.description),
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
        selection = { header: { kind: "onnx", sizes: slots.map(f => f?.size || 0) }, parts };
        preview.textContent = parts.map(f => f.name).join(" · ");
        say("请核对名称、ID 和版本号。同一 ID 的新权重需要使用新版本号。");
      }
      updateTarget();
    } catch (err) { say(err.message, true); }
    finally { previewing = false; busy(false); }
  }

  async function importFiles() {
    if (!selection) return;
    const header = { ...selection.header };
    if (header.kind === "onnx") {
      header.id = slug.value.trim();
      header.name = nameField.value.trim();
      header.version = version.value.trim();
      header.play_mode = "both";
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

  const solo20File = byId("solo20File");
  const solo20Import = byId("solo20Import");
  const solo20Feedback = byId("solo20Feedback");
  if (solo20File && solo20Import) {
    solo20File.onchange = () => {
      solo20Import.disabled = !solo20File.files.length;
      solo20Feedback.textContent = "";
    };
    solo20Import.onclick = async () => {
      const file = solo20File.files[0];
      if (!file) return;
      const ext = file.name.split(".").pop().toLowerCase();
      if (!["zip", "onnx"].includes(ext)) {
        solo20Feedback.textContent = "请选择 ZIP 或 ONNX 文件。";
        return;
      }
      solo20Import.disabled = solo20File.disabled = true;
      solo20Feedback.textContent = "正在本机校验文件和推理接口…";
      try {
        const response = await fetch("/api/solo20/import", {
          method: "POST", headers: { "Content-Type": "application/octet-stream", "X-Solo20-Format": ext },
          body: file,
        });
        const result = await response.json();
        if (!response.ok || !result.ok) throw Error(result.error || "导入失败");
        solo20File.value = "";
        await loadMeta();
        solo20Feedback.textContent = "已导入 " + result.imported.map(row => row.bond_name).join("、");
      } catch (err) {
        solo20Feedback.textContent = err.message;
      } finally {
        solo20File.disabled = false;
        solo20Import.disabled = !solo20File.files.length;
      }
    };
  }

  openImport.onclick = () => setImportOpen(importer.hidden);
  byId("libraryCancel").onclick = () => setImportOpen(false);
  files.onchange = previewFiles;
  slug.oninput = updateTarget;
  confirm.onclick = importFiles;
  sync.onclick = () => check(false);
  seen.onclick = markRead;
  search.oninput = render;
  filters.onclick = event => {
    if (!event.target.dataset.filter) return;
    filter = event.target.dataset.filter;
    actionMessage = "";
    actionFailed = false;
    for (const item of filters.children) item.setAttribute("aria-pressed", String(item.dataset.filter === filter));
    render();
  };
  const checkWhenVisible = () => { if (!document.hidden) check(); };
  window.addEventListener("load", checkWhenVisible, {once: true});
  document.addEventListener("visibilitychange", checkWhenVisible);
  window.addEventListener("online", checkWhenVisible);
  return () => { refresh(); checkWhenVisible(); };
})();
