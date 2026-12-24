# Arknights Stronghold AI — 《明日方舟》卫戍协议 V8.2 (2.8.01) · AlphaArk 高胜率实机工作台与 RL 训练框架

> 基于 **AlphaArk 引擎实机适配 + PPO 强化学习 + 规则专家引擎 + MaaFramework + PySide6** 构建的《明日方舟》「卫戍协议：盟约」单人/联机实机全自动托管工作台与离线仿真训练框架，支持 **2.8.01（V3_1_1）** 版本数据。

---

## 首选推荐：AlphaArk 高胜率系列（开箱即用绿色便携版）

**强烈推荐单人 20 难直接优先使用本工作台内置的 AlphaArk 系列模型——经济决策与站位评分胜率极高，表现远超常规单人通才模型与纯规则脚本！**

### 1. 一键下载即用（无需安装 Python / CUDA / Rust）

直接在 **[GitHub Release `v8.2-2.8.01`](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v8.2-2.8.01)** 下载完整绿色便携压缩包：

| 附件文件名 | 内容说明 | 使用方式 |
| :--- | :--- | :--- |
| **`StrongholdAI-V8.2-AlphaArk-Portable-win64.zip`** | **V8.2 完整下载即用绿色便携包（强烈推荐）**：已内置隔离便携 Python 运行时、MaaFramework、ONNX Runtime、PP-OCRv4、干员彩色头像库、日志可视化回放台、**全部 5 款单人/联机通用 AI 模型（原版 AlphaArk + P2 速杀超叠新版血狼 + 3 款最新 3M 自主朝向/检索模型）**，以及奈奈与 Astra 纯规则脚本 | 完整解压到本地短路径目录 → 双击 **`启动实机控制台.bat`** 即可直接开跑（也可先双击 `离线自检.bat` 校验组件） |
| `StrongholdAI-V8.2-AlphaArk-Portable-win64.zip.sha256` | 绿色便携包 SHA-256 校验值 | 可选完整性核验 |

> **零配置开跑**：解压后请勿在压缩软件预览窗口内直接双击 `.bat`。本绿色便携版默认选中推荐的 AlphaArk 模型、默认开启「仅高危格回核·提速」与「关闭安全遮罩 · 遇障强制继续」（随时可在页面一键取消勾选）。选择模拟器设备（MuMu 12 / 雷电 9 / 通用 ADB / PC 官服）并执行一次「画面自检」，即可开始全自动托管。

### 2. AlphaArk 高胜率系列与 5 款通用模型亮点

本工作台将 **AlphaArk** 经济决策网络与站位生成/评分器完整接入实机自动化闭环，并统一为**单人 / 联机共享的 5 款最新通用 AI 模型**（下拉框一键切换）：

| 控制台模型标识 | 推荐场景与策略 | 胜率与实机表现说明 |
| :--- | :--- | :--- |
| **`alphaark`**<br>（原版 v0.3.2 · 推荐首选） | 单人 20 难 / 联机通用 · **已解除复奏锁定**（默认优先复奏 `band_bonus`，支持全策略） | 原版经济决策 `v0.3.2` + 站位生成 `v0.2.0` / 评分 `v0.1.0`（五阶自选池含莫菲丝/赤刃明霄陈）。沿用上游 V3_1_1 规则与战斗修正，实机默认跳过装备「投机骰子」；此前版本已完成多轮规程 20 难实机验收（含高难冰图 `m11`），v0.3.2 为新经济权重，实机表现以实际对局为准。 |
| **`alphaark_bloodwolf`**<br>（P2 速杀超叠新版 · 强力推荐） | 单人 20 难 / 联机通用 · **已解除复奏锁定**（原生直跑全策略，主打高叠层 + 速杀首领） | 升级至 **`p2_speedstack net_007` + P2 引擎**（解除 300 层观测硬截断至 999 层、屏蔽无效连携枚举、支持全策略直跑）。512 局配对盲测（真实摆位评分）：**R14 通关率 92.2% / R15 隐藏首领通关率 85.4% / 远见+奇迹双电表均值 209.7 层（P90 333 层、最高 525 层）**。 |
| **`solo20_junge_tiny3.onnx`**<br>**`solo20_tiny3_recruit.onnx`**<br>**`solo20_tiny3_facing.onnx`** | 单人 20 难 / 联机通用 · V8 3M 轻量自主朝向 / 检索采购模型 | 3 款 3M 轻量通用 ONNX 模型（均配套自主朝向头，其中 `recruit` 额外支持通讯机/寻呼检索采购评估），CPU 毫秒级推理，同时兼容自定义「预设阵容」可视化锁位。 |

> 提示：离线盲测胜率基于同人复刻仿真环境测得，实机表现会受画面识别、触控延迟与自编/禁用组配置影响；AlphaArk 系列模型运行时严格遵循模型原序决策，请关闭自定义预设阵容。联机模式目前支持手动匹配进房后开启局内托管（含 4 人轮选备选链、6 选项动态悬赏识别与倒计时预算收口，尚不含自动匹配与自动连刷）。

### 3. AlphaArk 上游出处与开源许可声明

- **原始项目与推理权重出处**：**[Archettto / AlphaArk](https://github.com/Archettto/alpha-ark)**（固定基于 commit [`7fe74d65d6de1d714be5e34b2bdf54d84c04758b`](https://github.com/Archettto/alpha-ark/tree/7fe74d65d6de1d714be5e34b2bdf54d84c04758b)，原始推理权重来自 **[AlphaArk v0.3.2 Release](https://github.com/Archettto/alpha-ark/releases/tag/v0.3.2)**，站位生成器为 `placement-v0.2.0`、评分器为 `placement-scorer-v0.1.0.bin`），提供了核心游戏引擎、候选动作生成、经济决策网络、站位生成器与站位评分算法。上游 v0.3.2 只更新了经济模型 `econ-v0.3.2`，同时包含自 v0.3.1 起的引擎规则与战斗修正。
- **上游仿真规则与 V3_1_1 数据出处**：**[sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol/tree/3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa)**（搭配 AlphaArk 固定的 V3_1_1 数据补丁）。
- **许可证与非商业约定**：
  - AlphaArk 与 Stronghold-Protocol 的引擎代码按 **GPL-3.0-or-later** 提供；本仓库与绿色便携包均随附对应的修改后 Rust 源码包（`AlphaArk-source.zip` 及多策略扩展补丁源码）、`LICENSE`、`NOTICE.md`、`upstream-LICENSE` 与 `upstream-NOTICE.md`。
  - AlphaArk 原版模型权重（`econ-v0.3.2`、`placement-v0.2.0.genrs`、`placement-scorer-v0.1.0.bin` 等）及其评测报告采用 **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** 许可：**仅限个人免费学习与研究交流，严禁售卖、搭售、付费分发或用于任何商业/收费服务**，转发请完整保留原作者署名、许可证与两份 NOTICE。
  - 本实机适配由社区制作，未经 AlphaArk 原作者或游戏官方背书；游戏角色、立绘、文本与静态数据的权利归原权利人所有。
  - **投机骰子处置**：官方游戏中装备「投机骰子」会消耗该装备并要求三选一替换当前策略，上游经济网络只在少数策略上训练、无法代选，因此上游 v0.3.2 默认禁止装备它（`SH_EQUIP_BAN=chess_item_5_06:chess_`）。本工作台在引擎和策略层都做了同样的限制，实机流程会跳过装备该物品；是否购买仍由模型排序决定。

---

## 作战台与核心特性

桌面端与 Web 端共用同一套界面，任务配置、沙盘和实时日志集中在「作战台」，设备与触控偏好收在右上角设置里。「阵容编排」支持按干员名或阵营直接搜索、加入候补和落位。详见[作战台使用说明](stronghold_maa/README.md#作战台)。

使用[雷电 9](stronghold_maa/README.md#雷电-9) 时，开启本地 ADB 调试，在「设备与偏好 → 设备连接」选择「雷电 9（增强截图）」。多开时点选对应实例，再运行「画面自检」。夜神、蓝叠等模拟器可选择[通用 ADB](stronghold_maa/README.md#通用-adb)。

- **多引擎决策大脑（单人 / 联机通用，单页秒切）**
  - **AlphaArk 高胜率系列（强烈推荐）**：内置 `alphaark`（原版 v0.3.2）与 `alphaark_bloodwolf`（P2 速杀超叠新版），均已解除复奏锁定，纯 CPU 本地进程毫秒级推理。
  - **最新 V8 3M 通用 ONNX 与纯规则引擎**：内置 `solo20_junge_tiny3.onnx`、`solo20_tiny3_recruit.onnx`、`solo20_tiny3_facing.onnx`（自主朝向 / 检索采购），以及零权重依赖的 [gpt6.3Astra规则脚本](stronghold_maa/README.md#astra) 与[奈奈纯规则脚本](stronghold_maa/README.md#nana)。
  - **联机模式深度改造（体验态）**：支持 `mode_multi_abyss` 低延时管线、禁误进单人护栏、4 人轮选策略与有序备选顺位、6 选项动态悬赏/奖励布局聚类与置灰过滤，以及官方回合倒计时预算安全收口。
- **全自动实机闭环、高危格回核提速与锁策略保护**
  - **仅高危格回核·提速**：左侧「启动前重置记忆」旁新增一键开关（`board_verify_mode="high_risk"`），正常两帧确认或已现场核验的棋盘格跳过回合初重复点查，仅复核高危/异常格；回合初若 HUD 人口与场上记录不符则自动升级全量回核兜底。
  - **锁定人工策略刷**：勾选后人工指定开局策略优先级严格高于 AI / 备选顺位 / 强制继续，未刷到或被队友抢选即安全暂停，绝不私自改选。
  - 支持从结算页/大厅自动返回主页 → 独立模拟 → 开始模拟 → 禁用确认 → 自动选策 → R1–R15 隐藏首领全自动连打，内置跨日数据同步与今日配给弹窗自动处理；涵盖冰面低对比棋盘离场核验、干员查名顺手同步已穿戴装备与跨回合满装预拦截、被遮挡装备槽点查确认、首领关 `+0.5` 列透视偏移对齐、卖出触发免费选卡直通与状态自动对账自愈。
  - **遇障强制继续与安全遮罩开关**：控制台内置「关闭安全遮罩 · 遇障强制继续」开关（绿色便携版默认开启）与一键「强制继续（跳过卡点）」按钮，可在无人值守挂机遇到偶发遮罩或校验异常时自动清理残留弹窗/详情并继续推进或强制开打，同时随时支持切回严格安全暂停。
  - **抓包辅助信息源（可选 / 实验性）**：内置 `stronghold_maa/packet_sidecar` + `agent/packet_bridge.py` / `packet_adapter.py`，通过本机抓取游戏通信读取回合、金币、商店、手牌、棋盘与三选一协议状态；快照不可用/过期时自动回退视觉。纯视觉模式仍然是默认可用方式，无需 Node 或参考仓。
- **零卡顿纯代码实时战术沙盘与日志回放台**
  - 默认以 **60fps 纯 HTML/CSS/SVG** 渲染全部 10 张官方地图（`m01`–`m06`、`m09`–`m12`），展示高台 `H` / 地面 `G` / 封锁地面 `S` / 障碍 `X`、蓝门/红门、敌军路线、特殊地形、干员头像、朝向、精锐星标 `★`、装备与商店高亮。
  - 内置 `live_log_visualizer` 本地日志可视化演示台，可实时追踪或导入历史 `.log` 逐回合复盘。
- **自定义「预设阵容」可视化摆阵与免打字记忆纠错**
  - 支持多维分类干员库（217 名干员 + 70 件装备）、右侧候补池双向拖放、`assist`/`strict` 双模式锁位（适用于 ONNX / 规则引擎），以及底部 Dock 全可视化记忆纠错面板。
- **零本地 PyTorch 推理**
  - 实机端仅依赖轻量 CPU 推理（AlphaArk CPU 进程 + `onnxruntime`），支持 MuMu 12（ADB `EmulatorExtras`）、雷电 9（增强截图与分段触控）、通用 ADB 与 PC 官服（Win32 `FramePool + Seize`）。

---

## 目录结构

```text
arknights-stronghold-ai/
├── 一键启动卫戍V7实机桌面端.bat        # 源码运行入口：无黑框启动 PySide6 独立桌面控制台
├── 一键启动卫戍实机命令行.bat          # CLI 命令行交互直连入口
├── stronghold_maa/                    # 实机自动化代理 + Web 服务 + PRTS 桌面前端
│   ├── desktop_app.py                 # PySide6 (QMainWindow + QWebEngineView) 桌面外壳
│   ├── web_ui.py                      # 本地 HTTP/JSON 控制服务与 REST API
│   ├── run_live.py                    # MaaFramework 原生直连 CLI 启动器
│   ├── interface.json                 # MFAAvalonia Project Interface V2 声明
│   ├── ui/                            # 工作台页面、状态同步、沙盘、校准与样式
│   ├── agent/                         # main / alphaark_* / onnx_brain / classic_shop / vision / geometry / actions
│   │                                  # 以及抓包桥接 packet_bridge.py / packet_adapter.py
│   ├── packet_sidecar/                # 可选抓包 sidecar（TypeScript + Node，需按 README 自行构建；dist/ 与 bin/ak-cap.exe 不入库）
│   ├── alphaark/                      # AlphaArk Windows CPU 适配源码（alphaark_cpu.rs）与离线自检脚本
│   ├── resource/                      # Pipeline JSON、流程模板图、61 策略头像库、OCR 词表
│   ├── scripts/                       # 绿色便携包构建审计脚本（build_portable_release.py）、AlphaArk 构建脚本等
│   └── tests/                         # 单元测试、Tier 5 对抗测试与 E2E 测试
├── live_log_visualizer/               # 本地实机日志可视化与逐局回放 Web 服务
├── nana_placement/                    # 独立纯规则摆位器、血狼规则代理与 AlphaArk 多策略微调脚本
├── stronghold_rl_ai/                  # V3_1_1 (2.8.01) 离线仿真环境、RulePolicy 与 V7/V8 PPO 训练管线
└── third_party/                       # （本地可选，已 gitignore）第三方开源参考库物理隔离目录
```

---

## 开发者源码运行指南

如果你不下载绿色便携包、希望直接从源码运行或参与开发：

### 1. 克隆仓库并安装依赖（Python 3.11 到 3.14，无需 PyTorch）

```powershell
git clone https://github.com/bluenight258/arknights-stronghold-ai.git
cd arknights-stronghold-ai
pip install -r stronghold_maa/requirements.txt PySide6
```

### 2. 准备模型与 OCR 资源

- **最简方式（推荐）**：直接下载 **[GitHub Release `v8.2-2.8.01`](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v8.2-2.8.01)** 中的 `StrongholdAI-V8.2-AlphaArk-Portable-win64.zip`，解压后即可直接双击运行，也可将其中的 `stronghold_maa/models/` 与 `stronghold_maa/resource/base/model/ocr/` 复制到源码目录复用。
- **V8 完整 ONNX / 4 人叠层 Wave 22 权重**：可在历史 **[GitHub Release `v8.0-2.8.01`](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v8.0-2.8.01)** 按需下载 `models_solo_v8_2801.zip`、`models_coop_wave22.zip` 与 `ocr_resource_ppocrv4.zip` 解压至仓库根目录。
- **纯规则零权重启动**：无需下载模型，在控制台「推理引擎」直接选 **奈奈纯规则脚本** 或 **Astra 规则脚本** 即可运行。

### 3. 启动控制台或命令行

- **独立桌面窗口**：双击 `一键启动卫戍V7实机桌面端.bat`，或执行 `python -X utf8 stronghold_maa/desktop_app.py`
- **浏览器 Web 模式**：`python -X utf8 stronghold_maa/web_ui.py --port 8765`
- **命令行直连（推荐 AlphaArk）**：
  ```powershell
  python -X utf8 stronghold_maa/run_live.py --mode check
  python -X utf8 stronghold_maa/run_live.py --mode auto --brain onnx --model alphaark
  ```
- **自行打包绿色便携版（带隐私安全审计）**：
  ```powershell
  python -X utf8 stronghold_maa/scripts/build_portable_release.py --complete
  ```

### 4. 抓包模式（可选 / 实验性，仅 Windows）

实机托管默认走视觉识别；以下步骤仅在你需要启用「抓包辅助信息源」时才需要执行。

1. **准备参考仓**：克隆 `https://github.com/c-x-b/arknights-live`（v0.2.8，GPL-3.0-or-later）到本机任意目录，例如 `D:\arknights-live-ref`。抓包运行时需要其中的 `data/` 映射表，构建 sidecar 时需要其 `src/` 源码。
2. **构建 sidecar**（需要 Node.js 20+）：
   ```powershell
   cd stronghold_maa\packet_sidecar
   npm install
   $env:STRONGHOLD_REF_ROOT = "D:\arknights-live-ref"   # 改为你的参考仓目录
   npm run build                                        # 生成 dist/sidecar.cjs（不入库）
   ```
3. **准备 `ak-cap.exe`**：按上游 `arknights-live` 仓库 `native/ak-cap` 的说明编译（需管理员权限抓网卡流量），把 `ak-cap.exe` 放到 `stronghold_maa\packet_sidecar\bin\ak-cap.exe`（不入库）。
4. **启用**：以管理员身份启动控制台（抓包模式需要网卡权限）。控制台的「信息来源」默认是「自动（抓包新鲜时优先抓包，异常回退视觉）」，也可在命令行指定：
   ```powershell
   python -X utf8 stronghold_maa/run_live.py --mode auto --brain onnx --model alphaark --info-source auto --packet-ref-root D:\arknights-live-ref
   ```
   可选值：`auto` / `packet` / `vision`；`--packet-ref-root` 或环境变量 `STRONGHOLD_REF_ROOT` 指向参考仓。
5. **只读对拍排查**：`python -X utf8 stronghold_maa/scripts/dual_source_compare.py --once --show-json` 可在不点击游戏的情况下并排比较视觉与抓包读数。

> 抓包模块只读取本机与游戏服务器之间的流量用于自动化状态判断，不修改游戏客户端，也不采集其他程序流量；请遵守游戏及相关平台服务条款。不需要抓包时跳过本节即可，纯视觉模式不依赖 Node、参考仓或管理员权限。

---

## 离线自检与单元测试

- **AlphaArk 离线自检**（无需连接模拟器）：
  ```powershell
  python -X utf8 stronghold_maa/alphaark/selfcheck.py
  ```
- **桌面端无头冷启动自检**：
  ```powershell
  python -X utf8 stronghold_maa/desktop_app.py --headless --port 0
  ```
- **运行实机代理全量单元测试**：
  ```powershell
  cd stronghold_maa
  python -X utf8 -m unittest discover -s tests -p "test_*.py" -q
  ```

---

## 许可证与声明

- 本仓库代码按 **[GPL-3.0-or-later](LICENSE)** 发布；模型权重与评测报告按 CC BY-NC 4.0 提供；游戏数据与素材不在代码许可范围内，版权归原权利人所有。
- 完整声明见 [NOTICE.md](NOTICE.md) 与 [upstream-NOTICE.md](upstream-NOTICE.md)；抓包模块另有 [stronghold_maa/packet_sidecar/NOTICE.md](stronghold_maa/packet_sidecar/NOTICE.md) 与 [LICENSE](stronghold_maa/packet_sidecar/LICENSE)。
- 本项目是非官方同人作品，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方没有任何关系，未获其授权或认可；仅供个人学习研究与技术交流，禁止商业使用。

## 致谢与声明

- **AlphaArk 引擎与原始权重**：致谢 **[Archettto / AlphaArk](https://github.com/Archettto/alpha-ark)**（v0.3.2，代码 GPL-3.0-or-later，模型权重 CC BY-NC 4.0）与 **[sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol)**（GPL-3.0-or-later）；
- **抓包 sidecar 上游**：致谢 **[c-x-b / arknights-live](https://github.com/c-x-b/arknights-live)**（v0.2.8，GPL-3.0-or-later）；
- **实机底层与识别**：基于 [MaaFramework](https://github.com/MaaXYZ/MaaFramework)、[MaaAgentBinary](https://github.com/MaaXYZ/MaaAgentBinary) 与 PP-OCRv4（Apache License 2.0）；
- **静态游戏数据参考**：2.8.01 静态游戏数据参考自上游社区项目（StrongholdAssistant / ASP Assistant / ArknightsGameData），本仓库不包含任何第三方完整仓库副本；
- 本项目仅限个人免费学习与强化学习算法研究交流使用，禁止商业用途，请遵守游戏及相关平台服务条款。
