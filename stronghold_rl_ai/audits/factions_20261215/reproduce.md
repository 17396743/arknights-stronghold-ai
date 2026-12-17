# 复核方法

完整结论见[主报告](README.md)，规则证据见[逐项对照](rules.md)。以下命令便于复核，无需操作游戏。建议从本目录在 PowerShell 中执行。依赖项目已有的 Python 环境、NumPy 和 ONNX Runtime，版本和哈希见 [results.json](results.json)。

## 优先看这些文件

| 文件 | 每行的含义 |
|---|---|
| [games.csv](games.csv) | 一局有模型决策的完整模拟。用 faction、pool、mode、seed 共同定位。队名来自模型，roster14 中星号代表精锐。 |
| [holdout.csv](holdout.csv) | 另取 100 个种子，维多利亚、叙拉古基准和叙拉古本人击杀各跑 100 局。joint 和 joint_ot 使用与 combined.csv 相同的定义。 |
| [battles.csv](battles.csv) | 专精池该种子的某个 R14 对照。未进入 R14 的记录保留作分母，reached=0，伤害、击杀时刻留空。 |
| [credits.csv](credits.csv) | 原局 R1–13、叙拉古激活时的单人击杀类叠层事件。witness 和 direct 是范围内击杀数与本人击杀数。granted 和 direct_only 为考虑当场上限后的叙拉古层数，未加算精准。 |
| [strength.csv](strength.csv) | 保持首领战阵容不变，特意关闭一个正常的盟约加成，衡量对它的依赖程度。仅用于机制归因。 |
| [status.csv](status.csv) | 裁度六人局的 8 组异常种类抽样。每个种子在每组出现一次，不能将重复试验当作新增对局。 |
| [cutoff.csv](cutoff.csv) | 各关时限下，从结算中排除未来刷怪的对照。unspawned 按原 time 测试记录，new_clear 和 new_with_ot 为排除后的结果。 |
| [ordinary.csv](ordinary.csv) | 每个基准普通波固定起点的时限检查。base_loss 为扣血原值经每轮 10 点封顶的结果，capped_loss 为按时限截断再封顶，excluding_future 额外排除尚未登场的敌人。未超时的波次沿用原结果。与整局重新决策的 cutoff.csv 分开。 |
| [combined.csv](combined.csv) | 七策略基准和本人击杀对照各自带入首领战的单局结果。joint 是组合规则，joint_ot 在相同组合上再计超时。 |
| [actions.jsonl](actions.jsonl) | 专精池基准的 400 局动作轨迹，每行一批 10 局，actions 为每步一个字节的动作编号经 Base64 编码。 |
| [reference.json](reference.json) | 国服数据镜像固定提交、源文件 SHA-256、阵营与策略参数、20 名常规干员、装备和 R14 免疫。 |
| [results.json](results.json) | 各组汇总、开局策略、各首领分组、配对转负与转胜、数值版本和输出哈希。 |

各局的 clear 表示在 R14 击杀首领且仍有目标生命，kill14 和 kill15 只记录对应首领的击杀。six_end 记录终局六人档，不能替代 R14 开战时的 n。lay 为常驻层数，装备临时层数可以另计。true 是叙拉古特殊真伤的全波累计量，包含随从与可能的溢出，不能直接除以首领血量。hp_loss 是原始战斗漏怪扣血。kill_at 是战斗循环实际记录的首领死亡时刻，duration 为整波用时。累计最终伤害的峰值 peak 把同一击附带的多个分量合并，仅用于排查量级。

## 配置与对照

- 两份权重位于 `stronghold_maa/models`，文件名为 `victoria_v7_grid.onnx`、`siracusa_v7_grid.onnx`。模型文件名虽然带 V7，实际输入为 2,119 维的 V8 观测，56 个动作。CPU 推理使用掩码内最高分的动作。相同游戏使用同一随机种子，每批 10 局，单个推理会话只用一个线程。
- 固定 `mode_single_20`、逐格摆位、首领血量倍率 1、R14 为主目标，关闭三种锁血或兜底选项。升级精锐门控开启。保留环境内置自动组队和穿装，不开启实机识别、纠错或额外规则接管。详见 [evaluate.py](evaluate.py)。训练奖励权重不等于评估时人为抬高胜率。
- `seven` 依据[维多利亚](../../batch_train_factions.py#L1740)和[叙拉古](../../batch_train_factions.py#L1804)的候选策略列表。`all` 使用[默认 15 个被动策略](../../env.py#L1005)。两组都抽 3 个候选，都[保护专精阵营免于随机禁用](../../env.py#L1530)。默认池同样没有覆盖客户端全部主动及变换策略。客户端可先看简报并选择可用核心组，见[赛季规则](https://prts.wiki/w/卫戍协议·规程)。
- 按[现有评测种子](../../distill_ban_oracle.py#L568)使用 90000–90099、202600–202699。两段都属于项目既有区间，未把第二段当作新的独立盲测。results.json 中的 Wilson 95% 区间只描述单组 200 局比例在独立同分布假设下的抽样尺度，不能覆盖模型选择、模拟器误差或实机差异。配对比较直接报告转负和转胜。
- [额外复核](holdout.py)在看到上述结果之后一次性指定取样方法。以固定报告日期、代码版本和 0～99 的序号构造 SHA-256，取前 4 字节映射到 1 亿至 19 亿以下，不与主样本重叠。三个条件共用这一批种子，沿用七策略池和原权重。未知历史训练时见过哪些种子，所以只用于检验结果是否依赖当前两段评测区间。
- [工作台说明](../../../stronghold_maa/web_ui.py#L484)只保留展示指标。模型元数据不足以确定原评测全部参数。复测数字以当前权重和代码为准，没有挑选恰好能复刻标签的一组参数。

## 如何复跑

### 只核对导出文件

在本目录执行 `python -X utf8 verify.py`。只用 Python 标准库，对照 results.json 中的文件哈希，检查计数、每局存活判定、动作范围和超时结算。哈希针对生成时的文件字节，Git 改动换行也会触发差异提示。此操作不启动模型。

### 只重放 400 条基准轨迹

不需要重新推理 ONNX。每步检查动作是否合法，按原始环境回放至 R14，并核对存活通关、原始削血比例、到达轮次。R14 另做一次完全不改行为的战斗复算，要求整个 CombatResult 对象相等。改变源代码后如果探针找不到唯一目标，会明确报错。

~~~powershell
$env:PYTHONHASHSEED = '0'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$out = Join-Path $env:TEMP ('factions-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
python -X utf8 checks.py
python -X utf8 replay.py --traces actions.jsonl --output "$out/replays" --workers 2
python -X utf8 strength.py --traces actions.jsonl --cache "$out/strength" --output "$out/strength.csv" --workers 2
python -X utf8 status_trials.py --traces actions.jsonl --replays "$out/replays" --cache "$out/status" --output "$out/status.csv" --workers 2
~~~

### 从 ONNX 重建全部对照

另建空目录运行，保留本报告。七策略基准另跑一次 capture，要求 400 局逐局、逐波记录与 base 一致。权重在本地独立存放，缺少时仍可使用上面的动作轨迹复核首领战。程序都使用本地进程内的替换，结束即恢复。

~~~powershell
$env:PYTHONHASHSEED = '0'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$out = Join-Path $env:TEMP ('factions-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
python -X utf8 evaluate.py --pool all --mode base --detail --output $out
python -X utf8 evaluate.py --pool seven --mode base --detail --output $out
python -X utf8 evaluate.py --pool seven --mode capture --detail --output "$out/traces"
python -X utf8 evaluate.py --pool seven --mode time --detail --output $out
python -X utf8 evaluate.py --pool seven --mode own --factions siracusa --detail --output $out
python -X utf8 evaluate.py --pool seven --mode front --factions siracusa --detail --output $out
python -X utf8 replay.py --traces "$out/traces" --output "$out/replays" --workers 2
New-Item -ItemType Directory -Path "$out/reports" | Out-Null
python -X utf8 strength.py --traces "$out/traces" --cache "$out/strength" --output "$out/reports/strength.csv" --workers 2
python -X utf8 status_trials.py --traces "$out/traces" --replays "$out/replays" --cache "$out/status" --output "$out/reports/status.csv" --workers 2
python -X utf8 cutoff.py --root $out --output "$out/reports/cutoff.csv" --workers 2
python -X utf8 combined.py --root $out --output "$out/reports/combined.csv" --workers 2
python -X utf8 holdout.py --output "$out/reports/holdout.csv" --workers 2
python -X utf8 summarize.py --root $out --replays "$out/replays" --output "$out/reports" --workers 2
~~~

若要重新核对国服镜像，需要联网下载固定版本。使用[上一份规则审查](../regulation_20261215/audit.py)的逐文件哈希和本次技能表哈希。新提取文件与目录中的 reference.json 可按 JSON 结构比较，避免因平台换行产生差异。

~~~powershell
New-Item -ItemType Directory -Path "$out/client" | Out-Null
python -X utf8 reference.py --cache "$out/client" --download --out "$out/reference.json"
~~~

## 试验字典与限制

### 从开局重新决策的模式

| mode | 唯一改变的部分 |
|---|---|
| base | 不改模拟器。换候选策略池时，后续随机抽取和禁用也可能变化。 |
| time | 仅将 R1–13 改为各关时间上限。当前环境仍把截止时尚未刷出的敌人也计作漏怪。unspawned 列记录数量，不能将结果解释成现网胜率。 |
| own | 伺夜、普通荒芜拉普兰德改取本人击杀计数，保留当前加成和上限。真实召唤物归属、最后一击来源等仍受模拟器限制。 |
| front | 铃兰只从身前对应格选符合条件的单位，基于实际摆位和朝向。重名且同精锐度时按出现顺序映射，其他获得时效果沿用现有代码。 |

每个改动都从原基准单独出发。若调整后提前阵亡，后面的波次不会继续补打。另取这些新对局的实际轨迹计算 with_ot，保留它们自己的血量和击杀时刻。

[cutoff.py](cutoff.py) 另做一次普通波时限对照。对于 time 模式中有未来刷怪的局，从第一轮重新推理，将该轮截止后才会出现的敌人从波次中移除。检查第一次发生差异前的各波记录，以及该波开战时的装备、阵容和生命。其余局的行为没有变化，直接沿用 time 结果。这个办法能分离出模拟器[把未登场敌人也当成漏怪](../../combat_sim.py#L4021)的影响，仍保留现有的刷怪速度和数量误差。

普通波以返回的 duration 大于时限作为初筛，覆盖刚好在时限上结束的边界情况。[循环结束前](../../combat_sim.py#L4019)会先加一个步长，故实际最后一帧 last_tick 取 duration 减 0.5 秒。恰好在边界结束的维多利亚 20 波、叙拉古 25 波均复核未多扣，主报告只计严格超时。首领战直接使用击杀时刻，不需要减步长。

### 仅更改 R14 的探针

所有早亡局始终计负。对进入首领战的局，固定地图、敌人、干员、装备、生命、层数、朝向和初始随机种子。分支改变后的随机消耗顺序仍可能分岔。具体代码见 [variants.py](variants.py) 和 [replay.py](replay.py)。

| variant | 试验内容 |
|---|---|
| base | 通过回放复原的基线。with_ot 在击杀时间超过 120 秒后按完整秒数每秒另扣 1 点，ot_ceil 以向上取整作边界检查。未改首领路径、随从、原有其他扣血和 165 秒最大模拟窗口。 |
| immune | 对十个首领应用对应的恐惧、晕眩、冻结免疫，保留常规叙拉古真伤。 |
| attack_scale | 全队攻击统一乘 1.10 / 1.45，保留精锐等其他系数。属于压力试验，不是对客户端面板的推定。 |
| finer | 步长改成 0.25 秒，保留原始机制。它同时影响双方的时间离散和随机调用。 |
| jess_stun、jess_delay | 分别移除涤火杰西卡的反复随机晕、补 0.6 秒攻击间隔。未实现盾牌炮弹或弹药消耗。 |
| add | 维娜、涤火杰西卡、白铁、酒神的模拟技能加攻改为与面板上其他百分比攻击加成相加，保留模拟器技能数值。 |
| brigid、sweep | brigid 只将水灯心技能明示的 20% / 35% 攻击加成按相加处理，其余倍率按比例保留。sweep 对 add 四人和水灯心全部模拟倍率做相加处理，后者混有额外斩击补偿，只作极端压力试验。 |
| share、hammer | 分别不让同源洛洛共享计时在有效期内刷新，或对重锤的麻痹和缴械近似效果检查首领对应免疫。 |
| fear、lap_stun | 分别仅关闭免疫目标上的常规六叙拉古恐惧，或关闭免疫恐惧的首领所受荒芜拉普兰德技能模拟晕眩。 |
| prd | 保留当前触发来源，改用全阵营共享的每波保底计数器。 |
| types | 裁度随机异常按 6 种抽样，独立记录到期时刻并检查免疫、地面缚地限制、冻结归于寒冷。每秒检查不同种类。此项仅测真伤门槛，没有重建所有异常的移动、麻痹消耗、抗性和技能打断。 |
| stop | 限制安洁莉娜与铃兰的普通攻击时段。未重建铃兰真实的持续治疗和减速，当前的命中回血也会受影响。 |
| add_immune、stop_immune | 对应的单项叠加三种免疫。 |
| linked | 维多利亚取 add、两项杰西卡、share、hammer 和 immune。叙拉古取 prd、types、stop、lap_stun 和 immune。没有合入整局的 own、front 或 time。仅作敏感性对照。 |

[combined.py](combined.py) 的 joint 使用更少的改动。维多利亚仅对 add 四人及 brigid 明示加攻相加。叙拉古对普通六人使用 fear，裁度六人用 types，这两个分支互斥。分别用基准轨迹和本人击杀叠层的轨迹重打首领。summarize.py 校验叙拉古基准组合逐局与对应单项一致。

### 正常盟约强度

[strength.py](strength.py) 仅动最后一战。维多利亚的 flat_growth 把带装伤害保留在 1.25 倍，去掉随层数增长的部分。另一列移除常规六人装备数量加攻，保留洛洛分支。叙拉古的 flat_growth 保留固定 25 攻速以及本来持续时间，仅去掉随层数增长的攻速。另一列关闭六人效果，保留三人攻速。该组测试故意撤销正常机制，只回答模型有多依赖这些加成。
