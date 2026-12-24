# 作战台前端

运行时，浏览器、桌面端的 Qt WebEngine 和 Android 的 WebView 共用 [ui](../ui/) 目录。安装包自带编译好的文件，本地服务负责静态资源和 API。使用者无需 Node.js、额外端口或外部 CDN。

## 开发

本目录使用 Node.js 22.18 和 npm 验证。在 `stronghold_maa/frontend` 运行以下命令。

```powershell
npm ci
npm test
npm run build
npm run check
```

- `npm test` 测试增量日志合并、重连、搜索、结算记录和状态读数。
- `npm run build` 先做类型检查，再把组件编译为 `../ui/workbench.js` 和 `../ui/workbench.css`。保留目录内其他文件。
- `npm run check` 在内存中重新构建并比对上述文件。改动源码后，请把两个生成文件与源码一起提交，避免直接编辑产物。
- `npm run dev` 监听源码变动并自动编译。保留本地控制台服务，刷新网页即可查看改动。

从仓库根目录启动本地服务。

```powershell
python -X utf8 stronghold_maa/web_ui.py --port 8765
```

## 文件分工

| 修改目标 | 文件 |
| --- | --- |
| 日志布局、筛选、跟随与复制 | [LogConsole.vue](src/LogConsole.vue)、[LogLine.vue](src/LogLine.vue)、[workbench.css](src/workbench.css) |
| 增量读取、会话切换、搜索及清屏恢复 | [logs.ts](src/logs.ts)、[store.ts](src/store.ts) |
| 对局状态、演练、结算记录 | [SessionStatus.vue](src/SessionStatus.vue)、[status.ts](src/status.ts) |
| 组件挂载与现有脚本之间的调用 | [index.ts](src/index.ts) |
| 任务启停、设备、连打与手选策略 | [console.js](../ui/console.js)、[models.js](../ui/models.js) |
| 页面导航、预设、校准与纠错 | [selects.js](../ui/selects.js)、[presets.js](../ui/presets.js)、[calibration.js](../ui/calibration.js)、[editor.js](../ui/editor.js) |
| 实机画面、阵容与库存详情 | [board.js](../ui/board.js) |

页面入口为 [index.html](../ui/index.html)。`console.js` 按轮询节奏调用 `Workbench.readStatus`，确认期间没有提交新任务后才调用 `acceptStatus`。组件共用一次状态读取。服务重启时会根据 `log_session` 重新取得服务端保留的日志。日志始终当作文本显示，浏览器最多保留 800 条。清屏和筛选只作用于当前窗口。

## 离线回归

安装项目 Python 测试依赖及 PySide6 后，从仓库根目录运行。测试使用本地临时服务和离屏页面，拦截设备与任务启动。

```powershell
$env:STRONGHOLD_TEST_NO_DEVICES = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
python -B -X utf8 -m pytest -q stronghold_maa/tests/e2e/test_workbench.py stronghold_maa/tests/e2e/test_console_status.py stronghold_maa/tests/e2e/test_coop_fallbacks.py
```

Windows 便携版直接复制 `ui/`。Android 重建前按既有流程运行 `stronghold_android/scripts/sync_android_bundle.py`，同步脚本会检查两份生成文件是否齐全。
