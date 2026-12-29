// Connection details stay out of launch snapshots, the URL and local storage.
let externalProvider = "mcp";
let externalProfile = null;
let externalInstructions = {};
let externalRequest = null;
const externalDialog = byId("externalDialog");

function extMessage(text, error = false) {
  byId("extMessage").textContent = text;
  byId("extMessage").dataset.error = String(error);
}

function externalTab(provider) {
  const api = provider === "api";
  byId("extMcpPanel").hidden = api;
  byId("extApiPanel").hidden = !api;
  byId("extMcpTab").setAttribute("aria-pressed", String(!api));
  byId("extApiTab").setAttribute("aria-pressed", String(api));
  extMessage("");
}

function showMcpSetup() {
  const key = byId("extClient").value;
  byId("extSnippet").value = externalInstructions[key] || "";
  byId("extSnippet").rows = key === "antigravity" ? 7 : 3;
  byId("extInstructions").textContent = key === "antigravity"
    ? "打开 MCP 配置（%USERPROFILE%\\.gemini\\config\\mcp_config.json），把 stronghold-ai 合并到现有 mcpServers，保留其他服务。"
    : "在 PowerShell 中执行下方命令。移动便携包后需要更新路径。";
}

async function externalRequestData(action, payload = {}) {
  const controller = new AbortController();
  externalRequest = controller;
  const timer = setTimeout(() => controller.abort(), ((payload.timeout || 15) + 5) * 1000);
  try {
    const response = await fetch("/api/external", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({action, ...payload}), signal:controller.signal,
    });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || "无法连接工作台");
    return data;
  } finally {
    clearTimeout(timer);
    if (externalRequest === controller) externalRequest = null;
  }
}

function showExternalSummary() {
  const info = externalProfile;
  const brief = info ? info.model + " · " + info.host + " · " + info.timeout + " 秒" : "请测试并连接 API";
  byId("extProfile").textContent = info ? "已通过测试 · " + brief : "尚未连接 API";
  byId("extForget").hidden = byId("extUseApi").hidden = !info;
  const api = externalProvider === "api";
  for (const id of ["btnCopyMcpPrompt","btnImportMcpGuides","mcpCopyStatus"]) byId(id).hidden = api;
  if (api) {
    byId("mcpPromptFallback").hidden = true;
    byId("mcpStatusBadge").textContent = info ? "API 已验证" : "API 未连接";
    byId("mcpGuideCountTag").textContent = brief;
  }
}

async function openExternalDialog() {
  if (externalDialog.open) return;
  externalTab(externalProvider);
  externalDialog.showModal();
  showMcpSetup();
  refreshMcpStatus();
  try {
    const data = await externalRequestData("describe");
    externalInstructions = data.instructions;
    externalProfile = data.api;
    showMcpSetup();
    showExternalSummary();
  } catch (error) {
    extMessage(error.message, true);
  }
}

externalDialog.addEventListener("close", () => {
  byId("extKey").value = "";
  if (externalRequest) externalRequest.abort();
});

async function copySetup() {
  const text = byId("extSnippet").value;
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    extMessage("已复制本机配置");
  } catch (_) {
    byId("extSnippet").select();
    extMessage(document.execCommand("copy") ? "已复制本机配置" : "请按 Ctrl+C 复制所选配置");
  }
}

async function checkMcpSetup() {
  byId("extTestMcp").disabled = true;
  byId("extLocal").textContent = "正在检查 stdio 连接…";
  try {
    const data = await externalRequestData("test_mcp");
    byId("extLocal").textContent = "本机自检通过 · " + data.tools + " 个工具";
    await refreshMcpStatus();
  } catch (error) {
    byId("extLocal").textContent = "本机自检未通过";
    extMessage(error.message, true);
  } finally {
    byId("extTestMcp").disabled = false;
  }
}

function useExternal(provider) {
  if (provider === "api" && !externalProfile) return;
  externalProvider = provider;
  byId("selBrain").value = "mcp";
  syncCustomSelect(byId("selBrain"));
  onBrainChange();
  showExternalSummary();
  syncControls();
  saveLaunchChoices();
  externalDialog.close();
  showToast(provider === "api" ? "API 已启用" : "已启用 MCP，请让客户端接入");
}

async function apiOperation(action) {
  const buttons = ["extTestApi", "extUseApi", "extList", "extForget"].map(id => byId(id));
  if (externalRequest) return;
  buttons.forEach(b => b.disabled = true);
  extMessage(action === "disconnect" ? "正在断开…" : "正在请求服务…");
  try {
    const data = await externalRequestData(action, action === "disconnect" ? {} : {
      base:byId("extBase").value.trim(), key:byId("extKey").value, model:byId("extModel").value.trim(),
      timeout:byId("extTimeout").valueAsNumber,
    });
    if (action === "models") {
      byId("extModels").replaceChildren(...data.models.map(id => new Option(id, id)));
      if (data.models.length && !byId("extModel").value) byId("extModel").value = data.models[0];
      extMessage("读取到 " + data.models.length + " 个模型，也可以直接填写");
    } else {
      externalProfile = data.api;
      byId("extKey").value = "";
      showExternalSummary();
      if (action === "disconnect") extMessage("已断开，密钥已清除");
      else if (externalDialog.open) useExternal("api");
    }
  } catch (error) {
    extMessage(error.message, true);
  } finally {
    buttons.forEach(b => b.disabled = false);
  }
}
