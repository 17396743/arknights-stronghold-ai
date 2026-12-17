# 《明日方舟·卫戍协议 V3_1_1》离线仿真与 V8/V7 强化学习训练工程（stronghold_rl_ai）

本项目是基于 CN 2.8.01（`act3autochess@V3_1_1`）官方解包数据构建的**离线高速高保真仿真器与强化学习训练工程**，所有静态数据自包含在 [`data/`](data/) 目录内，Python 依赖见 [requirements.txt](requirements.txt)。

## 3M 自主朝向与检索消耗品

V8 主模型继续输出原有的 56 个动作。可选的 [朝向网络](facing_policy.py) 在整队落格后一次评分四个方向，按干员更新普攻和技能覆盖。传给 `StrongholdRLEnv` 的 `facing_policy` 默认为空，旧权重仍可直接使用。配套权重只接受训练时绑定的 ONNX 文件。日常推理需要 NumPy 和 ONNX Runtime，训练另需 PyTorch。

在本目录用 PowerShell 做同开局对照。两个输出目录需保持独立，重复执行只复用签名及种子完全一致的分块。

```powershell
$env:PYTHONHASHSEED = "0"
$base = "../stronghold_maa/models/solo20_tiny3_facing.onnx"
$head = "../stronghold_maa/models/solo20_tiny3_facing.facing.npz"
python facing_rollout.py --base $base --out runs/check_base --first 764000000 --count 64 --workers 4
python facing_rollout.py --base $base --policy $head --out runs/check_facing --first 764000000 --count 64 --workers 4
```

要重新训练，先用 `--collect` 对同一局面试验其他朝向，再从完整对局中划分训练和验证集。下例使用当前目录的环境和数据。环境或数据更新后需换新的输出目录。主测使用回合公开预览，`--raw` 仅用于检查已知敌方波次的情形。

```powershell
python facing_rollout.py --base $base --collect --out runs/direction_samples --first 761000000 --count 4096 --block 32 --workers 8
python train_facing.py --base $base --data runs/direction_samples --out runs/direction_heads --device cuda --validation 256
```

[检索目标排序](recruitment.py) 由训练环境和工作台共用。简易通讯机随机赠卡，寻呼模块复用免费选卡动作，人事部记录刷新付费商店。三者依据接收干员的第一盟约，伊桑按出售后人数最多的盟约结算。训练环境可从已拥有干员中选择，工作台只对已确认的场上目标操作。目标排序仍由规则决定。启用 `external_recruitment` 后，影子环境等待真实画面更新。可显式把 `band_jesica` 加进候选策略，以测试集结指示赠送寻呼模块时的行为。

### 可选的购买时机网络

[item_policy.py](item_policy.py) 在原策略将要刷新或结束时检查道具、冻结状态、合法动作、资金和可用目标。[item_head.py](item_head.py) 按当前局面给买入动作评分，正分时才替换原动作。实际启用的道具由训练样本量决定。采购网络同时校验主模型和朝向模型，不能与其他两份权重交叉搭配。

[train_items.py](train_items.py) 用同一开局、同一操作前缀下的买入与跳过两条分支训练。每一行 JSONL 只记录一次分歧，`seed` 为开局号，`event` 保存 `item, rnd, level, money, price, count, action`，`base` 与 `other` 分别保存保留原动作和单次改买后整局的 `r14, r15, r14_dmg`。原动作取被替换前的真实合法动作。使用完整种子划分训练与验证，选模和复核需另外使用未参与训练的开局。完整对局允许多次采购，其收益需按整局重新测量。

```powershell
python train_items.py --data train_items.jsonl --base $base --facing $head --out runs/item_heads --device cuda
```

## 核心架构与特性
- **官方 V3_1_1 / 2.8.01 全量仿真引擎（[`env.py`](env.py) + [`combat_sim.py`](combat_sim.py)）**：
  - 支持单人高难（`mode_single_20`，通关判定 R14 终局 Boss、R15 隐秘核心为奖励波次）与联机终极模拟（`mode_multi_abyss` / 4 人叠层 Boss）；
  - 完整对齐官方 10 核心 + 16 次要盟约、61 种策略（含 15 种纯被动 AI 可选策略）、217 名干员技能与召唤物档案（[`data/summons.json`](data/summons.json)）、70 种装备及精锐二合一、10 张官方地图与 4 种特殊地形。
- **V8 96-Token Entity Transformer 架构（[`model.py`](model.py) + [`v8_algo.py`](v8_algo.py)）**：
  - V8 观测 `2119` 维（96 枚语义实体 Token，前 1227 维沿用 V7 布局，支持从 V7 权重热启动，迁移后需重新评测），56 维严格掩码动作空间（开局选策 + 商店/经济/装备 + 28 格逐格选位）；
  - 集成 Round-Level GAE、CRN 同种子分组降噪、Phase-Balanced 阶段权重、无偏 Symlog HL-Gauss 分布价值头、Adaptive Boss Curriculum、Elite Trajectory SIL 优先回放与锚点 KL 约束。
- **规则专家、动态转型与多教师蒸馏管线**：
  - [`rule_policy.py`](rule_policy.py) 与 [`teacher.py`](teacher.py)：高胜率 2.8.01 纯规则专家策略与行为克隆教师；
  - [`pivot_policy.py`](pivot_policy.py) + [`eval_pivot_hybrid.py`](eval_pivot_hybrid.py)：基于发牌与 Ban 表的动态阵营转型与多专精接力评测；
  - [`distill_teachers.py`](distill_teachers.py) + [`distill_pivot_generalist.py`](distill_pivot_generalist.py)：十阵营专精离线轨迹采集与全能通才蒸馏。

## 目录结构
```text
stronghold_rl_ai/
├── env.py                       # 卫戍协议 V3_1_1 强化学习环境与观测/动作编码
├── combat_sim.py                # 官方地形 TacticalPlacer、局部前瞻搜索与波次战斗仿真器
├── model.py                     # V7/V8 Entity Transformer 网络与 ONNX (opset 17) 导出
├── v8_algo.py                   # Round-GAE、CRN、HL-Gauss、自适应课程与 SIL 精英回放
├── rule_policy.py / teacher.py  # 2.8.01 纯规则专家策略与 Dream-BC 规则教师
├── pivot_policy.py              # 动态转型与多专精接力决策器
├── train.py                     # Dream-BC + 多进程并行 PPO 主训练入口
├── dream_bc.py                  # 高分胜局筛选与行为克隆冷启动模块
├── batch_train_factions.py      # 十阵营批量编排训练与 ONNX 导出
├── distill_teachers.py          # 十专精教师离线蒸馏工具
├── distill_pivot_generalist.py  # Pivot 通才混合蒸馏与微调管线
├── eval_policy.py               # 单模型 / 规则对比评测脚本
├── eval_pivot_hybrid.py         # Pivot 动态接力评测脚本
├── replay_match.py              # 同种子 100 局复盘与逐回合战报生成
├── export_onnx.py               # 离线 .pt 到 .onnx 转换脚本
├── run_v8_ablation_5090.py      # V8 核心算法同种子 A/B 消融实验脚本
├── data/                        # 自包含 2.8.01 官方静态数据（含 summons.json）
├── SIMULATOR_RULES.md           # 模拟器规则核对文档
├── test_env_and_model.py        # 仿真环境、规则与模型单元测试
├── test_pivot_policy.py         # Pivot 转型决策单元测试
├── test_training_regressions.py # 续训、折扣、蒸馏、评测与实机配置回归测试
└── test_v8_nextgen.py           # V8 观测、算法与消融契约单元测试
```

## 常用命令

单人 20 难的 [V8 小模型训练与评测](COMPACT.md) 支持 3.13M 和 7.96M 两种学生模型。两者都保留 96 个实体、逐格选位和 56 个动作，FP32 ONNX 分别约 12.62 MB 和 31.95 MB。文档包含蒸馏、相同步数的 PPO 微调和同种子复测命令。训练使用 CUDA，导出后可用 CPU 和 ONNX Runtime 评测。

```powershell
# 1. 运行离线单元测试（无 PyTorch 环境自动跳过 Torch 专项并完成全量环境/算法校验）
python -X utf8 -m unittest discover -s stronghold_rl_ai -p "test_*.py" -q

# 2. 在 GPU 训练机启动 V8 自主择阵单人 20 难 PPO 训练
python -X utf8 stronghold_rl_ai/train.py --enable-v8-obs --difficulty-mode mode_single_20 --stack-boss-reward --negative-hp-penalty --r14-primary-clear --out-dir runs/v8_solo20

# 3. 批量训练十阵营专精或导出 ONNX
python -X utf8 stronghold_rl_ai/batch_train_factions.py --help
python -X utf8 stronghold_rl_ai/export_onnx.py --ckpt runs/v8_solo20/checkpoints/best.pt
```

## 续训与实验复现

从项目根目录运行。新训练可用 `--seed 42` 固定初始化和训练采样种子。每次评测后，`latest.pt` 保存模型、优化器、采样环境、课程、SIL 轨迹和随机数状态。`--snapshot-interval 50` 会每 50 轮额外保存轻量里程碑 `upd_XXXX.pt`（如需让里程碑快照也携带完整续训状态，可附加 `--snapshot-full-state`）。

```powershell
python -X utf8 stronghold_rl_ai/train.py --resume runs/v8_solo20/checkpoints/latest.pt
```

使用原来的并行环境数和进程数续训。`--ppo-updates` 表示总目标轮数，改变这个值也会改变后续的学习率曲线。旧断点和 `best.pt`、`best_clear.pt` 不包含完整对局状态。更换训练环境或迁移架构时用 `--init-from` 并选择新的输出目录。

同种子消融实验按批次分别写日志。正式运行需要可用的 V7 热启动权重，找不到默认候选时用 `--init-from` 指定。V8 回合折扣蒸馏无法复用只有逐步回报的旧缓存，请移除 `--reuse-dataset` 重新采集。
