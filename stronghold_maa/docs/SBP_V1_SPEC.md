# 工作台决策协议 SBP v1

工作台负责观察、校验、决定触控位置并核对回执。决策方只给候选动作。普通玩家无需安装插件。切换 Rust 规则只需在「设备与偏好 → Rust 推理引擎」切换「使用旧版兼容规则」，下次启动托管生效。

## 本地连接

每行一条 UTF-8 JSON 消息，用换行结尾，包含换行在内最多 256 KiB。只用标准输入和标准输出，不能把日志写到标准输出。消息必须带 `protocol="sbp:1"`、字符串 `request_id` 和 `type`。响应原样返回请求编号。每局消息还须原样返回临时 `match_id`，决策和回执须带整数 `state_seq`。相同的局面在新请求中也要递增编号。每次只处理一个请求。

| 请求 | 回复 | 主要内容 |
| --- | --- | --- |
| `hello` | `hello_ack` | 返回 `engine_id`、`engine_version`、`game_versions`、`capabilities` 和 `supports_strategy_skill` |
| `session_start` | `session_ack` | `match_id`、`mode`、`strategy_id` 以及已知的难度、禁用盟约、自选池和种子。序号归零 |
| `decide` | `decision` | 请求带 `snapshot`、`phase`、`state_seq`、`timeout_ms`。回复带按优先级排列的 `candidates`，最多 512 个。空列表表示无建议 |
| `action_feedback` | `feedback_ack` | `decision_id` 关联决策请求，`action_index` 按原始候选表从 0 计数，`ok` 和 `reason_code` 表示核验结果。未采用的候选不保证有回执 |
| `session_end` | `session_ended` | 清空本局状态。后续可再开一局 |
| `shutdown` | `shutdown_ack` | 结束进程。 stdin 关闭时也应退出 |

`game_versions` 当前需包含 `v3_1_1`。`capabilities` 只能声明 `economy`、`placement`、`reward`。实机对插件开放经济、晋升与整盘摆位建议，联机选奖仍由内置流程接管。独立协议测试和统一 Rust 引擎支持 `reward`。插件的自报信任等级不能授予权限。

## 局面

- `phase` 为 `prep`、`promo`、`placement` 或 `reward`。`mode` 为 `solo` 或 `coop`。`game_version`、`map_id`、`boss_id`、`round`、`level`、`hp`、`money`、`deploy_cap`、`upgrade_cost`、`free_refreshes`、`shop_locked` 描述版本、回合和资源。未知字段可能是 `null`，不能当成零。
- `board`、`bench`、`equip_bag` 使用本局实体 `uid`。`name` 用于标准棋子推理，`display_name` 用于还原画面。能确认时提供官方编号 `id` 与 `chess_id`。`items` 为已装备道具。`bonds` 的键为盟约编号。另有 `bond_names`、`banned_bonds`、`bond_counts` 和 `bond_stages`。
- `shop_slots` 是从内部列序到屏幕物理卡位的映射。`shop` 和 `promo_choices` 的 `slot` 已是物理编号，`reward_choices` 保留原始 `index`。编号从 0 开始，可能有空洞。剩下第 1、3、6 张时只能返回 0、2、5。不能再按压缩后的列表下标选取。
- `strategy.skill` 包含 `ready`、`interaction`、`command_id`、`left` 和 `limit`。点击技能不传目标，拖拽技能须指定可核实的目标。活动令牌随新回合或指令刷新失效。
- `tiles` 给出可用格，`unknown_regions` 标记未核实区域。`legal_actions` 只含本轮已通过本机预检的动作。实机若有此表，插件只能对表内候选排序。不得返回脚本、路径、屏幕像素或触控指令。

## 动作

每项必须有 `kind`，可带有限数值 `score`。优先级按返回顺序决定。格子由 `col`（0 到 6）、`row`（0 到 3）和 `dir`（`left`、`right`、`up`、`down`）表示。

| `kind` | 参数 |
| --- | --- |
| `buy_shop` | `slot` |
| `refresh_shop`、`toggle_lock_shop`、`level_up`、`end_prep` | 无 |
| `deploy` | `uid`。可带完整的格子和朝向，必须与本机入场规划一致 |
| `move_or_swap` | `uid`、`col`、`row`、`dir` |
| `retreat_to_bench`、`sell` | `uid` |
| `equip` | `item_uid`、`target_uid` |
| `link` | `uid`、`target_uid` |
| `choose_reward` | `index`。晋升用原始 `slot`，联机奖励用原始 `index` |
| `use_strategy_skill` | 仅 `drag_target` 时带 `target_uid` |
| `set_formation` | `placements` 为 `{uid, col, row, dir}` 列表。每个单位和格子只出现一次，须覆盖目标单位集合 |

## 实机与测试

示例见 [最小适配器](../examples/sbp_minimal.py)。它原样返回本机已核对的候选。程序按 UTF-8 字节计算摘要，普通权限启动后才可在模型库确认已有的 `stronghold_maa/brain_plugins/local/brain.py`。只对下一次受支持的托管任务生效。脚本修改后必须重新确认。管理员启动和专用版禁用插件。脚本以当前用户权限独立运行，进程生命周期限制无法阻止其自行访问文件或联网。只可使用自己审核过的代码。

工作台丢弃已过期、超时、越界、引用失效或局面已变化的建议。默认单次决策时限为 1500 毫秒，最终以请求的 `timeout_ms` 为准。超时或进程异常时会关闭插件，重新观察后交回内置引擎。只有实际执行并取得证据的动作可以记为实机成功。历史回放只验证候选合法性，无从确定换一种操作后的真实胜率。

在带开发工具和校验过模型的源码副本中运行以下命令。只在本地读取已获授权的回放，公开报告请去掉账号、原始包、目录和身份信息。

```powershell
python scripts/verify_stronghold_engine.py --models old/models --engine bin/stronghold_engine_cpu.exe --protocol --output check.json
python scripts/export_sbp_replay.py --file events.jsonl --epoch 1 --output observed.jsonl
python scripts/benchmark_brains.py --input observed.jsonl --profile alphaark --output decisions.json
```

可加 `--legacy` 对照兼容规则，也可给最后一条命令提供 `--garrison` 和已校验的本地试点 ONNX。异构试点只用于离线对照，文件不随预览包分发。
