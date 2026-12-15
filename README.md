# Arknights Stronghold AI — 《明日方舟》卫戍协议 V8 (2.8.01) RL 训练与实机桌面端

> 基于 **PPO 强化学习 + 规则专家引擎 + MaaFramework + PySide6** 构建的《明日方舟》「卫戍协议：盟约」离线仿真与实机托管工作台。支持 **2.8.01 版本数据**与 **V8（2119 维观测 / 56 维动作）** 模型，并兼容 V7 与旧版兜底模型。

---

## 作战台与阵容编排

桌面端与 Web 端共用同一套界面，原有启动入口保持不变。任务配置、沙盘和实时日志集中在「作战台」，设备与触控偏好收在右上角设置里。「阵容编排」支持按干员名或阵营直接搜索、加入候补和落位。详见[作战台使用说明](stronghold_maa/README.md#作战台)。

雷电、夜神、蓝叠等本机安卓模拟器可使用[通用 ADB](stronghold_maa/README.md#通用-adb)。开启模拟器的本地 ADB 调试后，在「设备与偏好 → 设备连接」选择「通用 ADB（安卓模拟器）」。单开可留空自动选择，多开请点选对应实例，再运行「画面自检」。

纯规则决策会记录动作与理由。购买前根据可出售的整备位、实际返金和剩余步数计算能否凑够资金。演练结果单独显示，不会改写实机余额或部署位。

## 核心特性

- **双分区决策大脑（单页秒切，互不干扰）**
  - **单人兜底（13 个 ONNX 模型 + 3 个纯规则引擎）** 包含 V8 单人 20 难通才、9 个 V8 阵营专精、卡西米尔 V7 专精和 2 个旧版兜底模型。在「推理引擎」可选纯规则专家引擎、[gpt6.3Astra规则脚本](stronghold_maa/README.md#astra) 或[奈奈纯规则脚本](stronghold_maa/README.md#nana)。
  - **4 人叠层（Wave 22 · 10 个 ONNX 模型）** 提供十阵营的 V8 联机专精模型，可在「模型库」查看各阵营指标。
- **零卡顿纯代码实时战术沙盘**
  - 默认以 **60fps 纯 HTML/CSS/SVG** 渲染全部 10 张官方地图（`m01`–`m06`、`m09`–`m12`），展示高台 `H` / 地面 `G` / 封锁地面 `S` / 障碍 `X`、蓝门/红门、敌军行进路线、特殊地形（`源石`/`加速`/`沼泽`/`隐匿`）、干员头像、朝向、精锐星标 `★`、装备、悬停真实旋转攻击范围与商店高亮，**彻底取消持续全屏 PNG 轮询卡顿**。
  - 需要核对实机画面时可一键切至 **`实机画面`**，按需拉取轻量 JPEG 预览（`/api/screenshot?fmt=jpeg&q=78`）与 AR 识别叠层。
- **自定义「预设阵容」可视化摆阵与 AI 联动**
  - **虚拟底图摆阵**：支持点击画笔、HTML5 拖拽互换、右键移除、键盘 `R` 旋转朝向 / `Delete` 移除 / `Esc` 取消、地形冲突检测与一键修正、从当前实机导入、实时 1 档 / 2 档官方盟约激活计算。
  - **多维分类干员库（217 名，绝不混堆）**：支持按 **核心阵营 / 职业 / 费用阶数 / 次要盟约** 4 维分组，叠加定位、阶数、卡池（常规 142 / 5 阶自选 75）与实时搜索。
  - **右侧候补池双向拖放**：下方支持「点卡入候补」批量选人 + 居中悬浮 `↑ 回到棋盘拖放` 胶囊，可直接把右侧候补卡片拖进左侧棋盘（替换时原干员自动退回候补池），也可把棋盘干员拖回候补暂存。
  - **AI 实时买牌、防卖与精确锁位**：支持 `智能辅助 (assist)` 与 `严格搜牌 (strict)` 双模式，覆盖普通商店与晋升三选一，支持禁卖保护、腾位自动卖弱卡、精确 `(col, row, facing)` 锁位与满员换人撤回占位干员；预设存储在 `stronghold_maa/presets/custom_presets.json`（与 `debug/` 隔离，清理缓存不会误删）。
- **伊桑动态阵营即买即卖 + 预设守门保护**
  - 常规/联机对局中支持伊桑动态等效阵营即买即卖抽体系卡；若当前启用的预设阵容把 **伊桑** 摆上了棋盘，则自动暂停即买即卖防误卖。
- **启动自动重置旧记忆 + 免打字可视化 AI 记忆纠错**
  - 勾选「启动前重置记忆」时，启动任务前自动清空上次残留的 `ai_memory_state.json` 与 `memory_override.json`（保留预设阵容与偏好开关；局中续跑可取消勾选）。
  - 底部 Dock「记忆纠错」内置 `7×4` 虚拟网格、10 格整备、5 格装备、6 格商店（自动填官方费用）、10 核心盟约层数快选胶囊（`+1` / `Shift+10` / 右键清零），以及 **217 干员 + 70 装备** 分类点选与拖拽库，全程免打字。
- **零本地 PyTorch 推理**
  - 实机端仅依赖 `onnxruntime` CPU 毫秒级推理，原生支持 MuMu 12（ADB `EmulatorExtras`）与 PC 官服（Win32 `FramePool + Seize`），兼容 `D` 刷店 / `X` 卖牌快捷键与纯触控降级。

---

## 目录结构

```text
arknights-stronghold-ai/
├── 一键启动卫戍V7实机桌面端.bat        # 推荐入口：无黑框启动 PySide6 独立桌面控制台
├── 一键启动卫戍实机命令行.bat          # CLI 命令行交互直连入口
├── stronghold_maa/                    # 实机自动化代理 + Web 服务 + PRTS 桌面前端（100% 自包含可运行）
│   ├── desktop_app.py                 # PySide6 (QMainWindow + QWebEngineView) 桌面外壳
│   ├── web_ui.py                      # 本地 HTTP/JSON 控制服务与 REST API
│   ├── run_live.py                    # MaaFramework 原生直连 CLI 启动器
│   ├── interface.json                 # MFAAvalonia Project Interface V2 声明
│   ├── ui/                            # 工作台页面、状态同步、沙盘、校准与样式
│   ├── agent/                         # main / onnx_brain / preset_store / roi_store / vision / geometry / actions
│   ├── data/operator_avatars/         # 可选本地自包含干员彩色头像（运行时不依赖任何第三方目录）
│   ├── resource/                      # Pipeline JSON、流程模板图、61 策略头像库、OCR 词表
│   ├── scripts/                       # 依赖安装、训练机模型同步与离线头像库构建工具
│   └── tests/                         # 单元测试、Tier 5 对抗测试与 E2E 浏览器测试
├── stronghold_rl_ai/                  # V3_1_1 (2.8.01) 离线仿真环境、RulePolicy 规则老师与 V7/V8 PPO 训练管线
│   ├── env.py / combat_sim.py         # 卫戍协议仿真环境与战斗模拟器
│   ├── rule_policy.py / teacher.py    # 2.8.01 纯规则专家策略与老师策略
│   ├── pivot_policy.py                # 联机/单人动态转型与多专精接力决策器
│   ├── model.py / v8_algo.py / train.py # V7/V8 Entity Transformer、Round-GAE/HL-Gauss/SIL 与 PPO 训练
│   ├── batch_train_factions.py        # 多阵营批量训练与 ONNX 导出脚本
│   ├── distill_teachers.py / distill_pivot_generalist.py # 多专精离线蒸馏与通才训练
│   ├── eval_policy.py / eval_pivot_hybrid.py / replay_match.py # 离线评测与逐局复盘工具
│   ├── data/                          # 自包含 2.8.01 官方干员、装备、盟约、召唤物、地图与波次数据
│   └── test_*.py                      # 仿真、Pivot 策略与 V8 架构单元测试
└── third_party/                       # （本地可选，已 gitignore）第三方开源参考库物理隔离目录，与可运行代码完全解耦
```

---

## 快速开始（实机桌面端）

### 1. 克隆仓库并安装依赖（Python 3.11 到 3.14，无需 PyTorch）

```powershell
git clone --branch v8.0-2.8.01 --depth 1 https://github.com/bluenight258/arknights-stronghold-ai.git
cd arknights-stronghold-ai
pip install -r stronghold_maa/requirements.txt PySide6
```

### 2. 下载模型权重与 OCR 资源（GitHub Release）

请在 **[GitHub Release `v8.0-2.8.01`](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v8.0-2.8.01)** 下载与本版配套的附件。为兼容现有配置，V8 权重沿用原来的 `*_v7_*.onnx` 文件名，无需改名。

| 附件文件名 | 内容说明 | 解压后位置 |
| :--- | :--- | :--- |
| `models_solo_v8_2801.zip` | 13 个单人模型，含 `generalist_v7_2801.onnx`、十阵营专精和两个兜底模型 | `stronghold_maa/models/*.onnx` |
| `models_coop_wave22.zip` | 10 个 4 人叠层 Wave 22 模型（`*_v7_sb.onnx`） | `stronghold_maa/models/coop/*.onnx` |
| `ocr_resource_ppocrv4.zip` | PP-OCRv4 识别模型（`det.onnx` / `rec.onnx` / `keys.txt`） | `stronghold_maa/resource/base/model/ocr/` |
| `SHA256SUMS.txt` | 3 个压缩包、23 个策略模型、2 个 OCR 模型和字典的 SHA-256 校验值 | 可选核验 |

将下载的压缩包放在**仓库根目录**，按需执行以下解压命令。升级前请备份同名的自训练权重。

```powershell
python -m zipfile -e ocr_resource_ppocrv4.zip .
python -m zipfile -e models_solo_v8_2801.zip .
python -m zipfile -e models_coop_wave22.zip .
```

> **提示**：不下载 `.onnx` 模型时，也可以在「单人兜底」分区切换推理引擎为 **纯规则专家引擎** 免模型运行；若希望在前端显示干员彩色头像，可将干员 PNG 头像放入 `stronghold_maa/data/operator_avatars/`（或通过环境变量 `STRONGHOLD_AVATAR_DIR` 指定路径；未放入时自动降级为哑光职业文字徽章，运行时绝不依赖任何外部参考仓库）。

### 3. 启动控制台

- **推荐（独立桌面窗口）**：双击 `一键启动卫戍V7实机桌面端.bat`，或执行：
  ```powershell
  python -X utf8 stronghold_maa/desktop_app.py
  ```
- **浏览器 Web 模式**：
  ```powershell
  python -X utf8 stronghold_maa/web_ui.py --port 8765
  ```
- **命令行直连（支持 `check` / `dry` / `single` / `auto`）**：双击 `一键启动卫戍实机命令行.bat`，或执行：
  ```powershell
  python -X utf8 stronghold_maa/run_live.py --mode check
  python -X utf8 stronghold_maa/run_live.py --mode auto --model models/generalist_v7_2801.onnx
  ```

---

## 离线训练与自检测试

- **桌面端无头冷启动自检**（无需连接模拟器）：
  ```powershell
  python -X utf8 stronghold_maa/desktop_app.py --headless --port 0
  ```
- **运行实机代理单元测试**：
  ```powershell
  cd stronghold_maa
  python -X utf8 -m unittest discover -s tests -p "test_*.py" -q
  ```
- **运行仿真环境单元测试**（训练需另行安装 GPU 版 PyTorch）：
  ```powershell
  cd stronghold_rl_ai
  python -X utf8 -m unittest test_env_and_model.py -q
  ```

---

## 致谢与声明

- 实机底层基于 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 与 PP-OCRv4；
- 2.8.01 静态游戏数据参考自上游社区项目（StrongholdAssistant / ArknightsGameData），本仓库不包含任何第三方完整仓库副本；
- 仅限个人学习与强化学习算法研究交流使用，请遵守游戏相关服务条款。
