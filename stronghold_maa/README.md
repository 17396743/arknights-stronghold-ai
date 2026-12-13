# StrongholdMAA — 卫戍协议 V8/V7 (2.8.01) 实机自动化代理

本项目基于 **MaaFramework**、**ONNX Runtime** 与 **PySide6** 构建《明日方舟》「卫戍协议：盟约」实机自动化代理，完整适配 **V8（2119 维 96-Token 观测 / 56 维逐格选位动作）**、**V7（1227 维 / 56 动作）** 与 **2.8.01 (`act3autochess@V3_1_1`) 官方数据**（向下兼容 V6 `879/28` 与纯规则专家引擎），并与任何第三方参考仓库完全解耦、100% 自包含可独立运行。

## 作战台

选择「自动托管」后，程序会连续买牌、部署和就绪。启动新托管任务会关闭上次的「每回合摆完暂停」。运行过程中仍可主动暂停、停止或重新勾选该选项。

从个人模拟首页自动开局时，程序选择右下角的「独立模拟」，沿用游戏里已选的规程等级。开启「局末自动开下一局」后，每局都按相同流程进入。未识别到独立模拟入口或当前规程等级时，程序会等待下一帧复核。

只跑一局时，取消勾选「局末自动开下一局」，或使用 `python -X utf8 run_live.py --mode auto --device adb --no-auto-next`。启动时若识别到活动首页或开局准备界面，程序会自动开局。若已在对局中，则接管当前对局。结算后保留胜负报告并退出任务。

晋升选卡中断后，程序会检查两帧是否选中了同一张卡，确认仍在同一回合后取消残留选中，再读三张卡。若干员立绘同时覆盖落点和正上方格，程序会检查整备槽和剩余部署人数，再通过详情核对干员姓名。关闭「点击查名」时，程序不会主动打开详情核对。

自动托管遇到卡面变化会复读，连续变化则跳过该卡。地图暂时无法锁定时，只尝试所有地图均允许该干员部署的空格，不做换人和前压。若交易、落格或模型出现异常，程序不会重复提交不确定的操作。它会重新检查画面，在连续两帧确认可以就绪后继续战斗，下回合恢复正常决策。遇到战斗、晋升或无法确认的遮罩时，主循环等待可识别的画面。日志中可搜索「托管恢复」。

- 首次使用建议从「画面自检」开始。右上角的设置按钮可以切换设备通道、调整 UI 缩放、选择避开的阵营以及关闭自动续局。
- 「演练预览」只读取一帧，使用独立副本推演。沙盘顶部显示实机读数，沙盘下方列出演练动作与预计余款。遇到刷新、晋升或升本会停止推演，等待下一张真实画面。
- 选择「单人兜底」下的「纯规则专家引擎」可直接按阵营运行。点击「最近决策」进入「局内详情」，查看规则理由和盟约。点棋盘格可打开「记忆纠错」。
- 「阵容编排」右侧可以按干员名或核心阵营快速选人。选中后点击合法格位放置，「保存并启用」返回作战台，启动任务仍需单独点击。单回合辅助与自动托管会向游戏发送操作。

## 核心能力
- **零本地 PyTorch 依赖**：通过 [`agent/onnx_brain.py`](agent/onnx_brain.py) 使用 `onnxruntime` 在 CPU 上毫秒级推理 V8/V7 通才、十阵营联机/单人专精模型与 `pivot_coop` 动态转型接力，未加载模型或切到 `rule` 模式时无缝使用 2.8.01 `RulePolicy / TeacherPolicy` 纯规则引擎；
- **完整适配 2.8.01 版本数据与召唤物处理**：内置全部官方干员、装备、盟约、地图、波次与 35 项召唤物档案（`stronghold_rl_ai/data/summons.json`），支持整备区召唤物自动识别、防误卖保护与回合末自动补摆；
- **回合末棋盘闭环复核与主动修复**：针对本回合操作过的棋盘格逐格核对实机干员名称，检出漏摆/换人失败/误摆后在有限预算内主动补摆或纠偏，防止影子状态与实机长期漂移；
- **默认不避开任何阵营**：`DEFAULT_AVOID_COVENANTS` 默认为空，需要避开特定核心阵营时可通过前端多选或 `--avoid-covenants` 按需配置；
- **MuMu 12 / PC 官服原生低延迟接入**：在 [`interface.json`](interface.json) 与 [`run_live.py`](run_live.py) 中支持 MuMu 12（ADB `EmulatorExtras`，约 10ms/帧）与 PC 官服桌面端（Win32 `FramePool + Seize`），内置 `D` 刷店 / `X` 卖牌快捷键与纯触控降级；
- **严格地形与站位规则 + 自定义预设 + AI 记忆热覆盖**：复用 `TacticalPlacer` 与单应矩阵投影（[`agent/geometry.py`](agent/geometry.py)），支持 [`agent/preset_store.py`](agent/preset_store.py) 预设锁位、[`agent/roi_store.py`](agent/roi_store.py) 自定义 ROI 与实时 AI 记忆热覆盖。

---

## 快速上手

### 1. 安装依赖
1. 双击 [`scripts/install_agent_deps.bat`](scripts/install_agent_deps.bat)（或执行 `pip install -r stronghold_maa/requirements.txt PySide6`）安装运行依赖；
2. 从 [GitHub Release `v8.0-2.8.01`](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v8.0-2.8.01) 下载 OCR 资源和所需的单人、联机权重包，直接解压到仓库根目录。单人模型位于 `models/`，联机专精位于 `models/coop/`。已有训练机的用户也可使用 [`scripts/sync_model_from_5090.bat`](scripts/sync_model_from_5090.bat) 同步权重。

从自己的训练机同步时，在本机 `config/model_source.local.txt` 中写一行 SSH 别名和 runs 目录的绝对路径，例如 `training-box:/srv/project/runs`。Windows 远端路径使用正斜杠。同步脚本和 Web 控制台优先读取环境变量 `STRONGHOLD_MODEL_SOURCE`。Git 已忽略这份本地配置，认证由 SSH 管理，请勿在地址中填写密码。从 Release 下载权重可跳过此配置。

### 2. 四种启动方式
- **独立桌面端（推荐）**：双击仓库根目录 `一键启动卫戍V7实机桌面端.bat`，或执行 `python -X utf8 stronghold_maa/desktop_app.py`；
- **本地 Web 控制台（[`web_ui.py`](web_ui.py) + [`ui/index.html`](ui/index.html)）**：`python -X utf8 stronghold_maa/web_ui.py --port 8765`；
- **命令行直连（[`run_live.py`](run_live.py)）**：
  ```powershell
  python -X utf8 stronghold_maa/run_live.py --mode check
  python -X utf8 stronghold_maa/run_live.py --mode dry --model auto
  python -X utf8 stronghold_maa/run_live.py --mode auto --model models/generalist_v7_2801.onnx
  ```
- **MFAAvalonia 外壳（[`interface.json`](interface.json)）**：将本目录接入 MFAAvalonia 启动任务。

### 通用 ADB

桌面端和 Web 控制台提供独立的「通用 ADB（安卓模拟器）」通道。支持本机通过标准 ADB 提供截图与输入的安卓模拟器，也可用于原生通道截图失败的情况。MuMu 的原生通道仍可用。

1. 在模拟器设置中开启**本地 ADB 调试**，启动游戏。如出现授权提示，请确认连接来自本机。
2. 打开「设备与偏好 → 设备连接」，选择「通用 ADB（安卓模拟器）」并重新扫描。单开可留空，多开点选对应实例。没有列出时，填写模拟器设置中显示的 ADB 端口。不要把 `emulator-5554` 的编号当作 TCP 端口。
3. 运行「画面自检」，核对截图是否来自目标实例，再开始托管。抓帧、校准和启动共用当前选择。连接或截屏失败时，脚本只对同一实例重试。通道切回「自动」后不再锁定手选实例。

从仓库根目录运行以下命令也可自检。第二条以 `emulator-5554` 为示例，按实际情况替换为实例序列号或本机端口。

```powershell
python -X utf8 stronghold_maa/run_live.py --mode check --device adb-generic
python -X utf8 stronghold_maa/run_live.py --mode check --device adb-generic --adb-address emulator-5554
```

通用通道仅列出在线的本地实例。它接受 `emulator-编号`、`127.0.0.1:端口`、`localhost:端口` 或端口号，不扫描未知端口。如果找不到 ADB，可将环境变量 `STRONGHOLD_ADB_PATH` 设为模拟器自带的 `adb.exe` 完整路径，再重启作战台。

MFAAvalonia 用户可在外壳内选择「通用 ADB / 安卓模拟器」和目标设备。该入口由外壳和 MaaFramework 负责设备发现、截图与输入方式选择。

## 目录结构
```text
stronghold_maa/
├── desktop_app.py                   # PySide6 独立桌面控制台外壳
├── web_ui.py                        # 本地 HTTP/JSON 控制服务与 REST API
├── run_live.py                      # MaaFramework 原生直连 CLI 启动器
├── interface.json                   # Project Interface V2（MFAAvalonia 菜单声明）
├── ui/
│   ├── index.html                   # 工作台、模型、阵容与记忆编辑器
│   ├── console.js                   # 任务、状态同步、快捷操作
│   ├── board.js                     # 沙盘、路径、干员和库存
│   ├── calibration.js               # 识别区域与比例校准
│   └── components.css / console.css # 通用组件与响应式布局
├── agent/
│   ├── main.py                      # AgentServer 入口、主控调度、召唤物处理与闭环修复
│   ├── geometry.py                  # 官方 16:9 透视单应矩阵投影 + 展开/收起镜头补偿
│   ├── vision.py                    # MaaFramework 原生 OCR + 商店/整备/装备/详情栏/地图识别
│   ├── actions.py                   # MaaFramework 原生原子触控与快捷键（支持 dry_run）
│   ├── onnx_brain.py                # onnxruntime V8/V7/V6 推理 + 影子环境同步 + 记忆热覆盖
│   ├── preset_store.py              # 自定义预设阵容读写与锁位映射
│   └── roi_store.py                 # 自定义 ROI 标定配置读写
├── data/operator_avatars/           # 自包含本地干员彩色头像（可选，已 gitignore）
├── resource/                        # Pipeline JSON、流程模板图、61 策略头像库、OCR 权重
├── models/                          # 通才与专精 ONNX 权重（不纳入 Git）
├── scripts/                         # 依赖安装、模型同步与离线策略头像库构建脚本
└── tests/                           # 全链路单元测试、对抗测试与 E2E 测试套件
```
