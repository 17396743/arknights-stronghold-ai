# 单人规程 20 普通怪血量校正

适用于 V3_1_1 的 `mode_single_20`。原表只列出了联机模式，单人 20 级因此采用了联机终极的普通怪倍率。此处补齐一张独立表，联机、其他单人等级的回退行为、独立首领血池、攻速和移动速度均保持原状。

## 数据来源与复核方式

使用 [AlphaArk 的单人 20 级逐回合增益记录](https://github.com/Archettto/alpha-ark/blob/393a6cae23bc9e83455260c50568ac8325348459/training/econ/full/enemy_buffs_single20.json)。作者记录了 5 张地图上的 20 局，列出每回合已经生效的效果编号。每行是累计列表，重复出现的效果也要相乘，不能再乘一遍上回合的结果。

从 [ArknightsGameData 的中文客户端活动表](https://github.com/Kengxxiao/ArknightsGameData/blob/9aeb1e8b025ba6719a299dd915161b92a989af3e/zh_CN/gamedata/excel/activity_table.json) 取 `activity.AUTOCHESS.act3autochess.V3_1_1.effectBuffInfoDataDict`。使用同目录 `sha256.json` 已记录的快照校验值。按效果的 `enemy_attribute_mul` 将攻击和最大生命的倍率逐项相乘，缺项按 1 计算。遇到 `enemy_exclude` 列出的敌人时跳过这一项。最后保留六位小数。

逐回合核对 [Stronghold-Protocol 的单人 20 级配置](https://github.com/sganggs/Stronghold-Protocol/blob/8772b8fc778f38d7cbeb5e588c0f8bd5d81d22d4/data/versions/act3autochess-v3_1_1/config.json)，15 行的常规攻击、生命倍率一致。两个项目可能共享观测来源。当前结论限于这组数据，尚未在用户账号逐波复测。

| 回合 | 原普通怪血量倍率 | 更新后 | 原倍率偏高 |
|---|---:|---:|---:|
| 1–2 | 1.20 至 1.44 | 1.20 至 1.44 | 0 |
| 3–7 | 1.5552 至 3.224863 | 1.44 至 2.985984 | 约 8% |
| 8–15 | 3.482852 至 11.192754 | 2.985984 至 9.595982 | 约 16.64% |

本地 227 种敌人中有 8 种会排除部分最大生命增益，单独保存在 `enemy_hp_overrides`。例如木制瑞印第 5 回合倍率为 1.728，普通敌人为 2.0736。有独立首领血池的 16 个模板仍优先读取血池。训练前后若跨过此修改，需要在同一个版本里重跑双方的权重。同一权重跨版本的差异只度量环境变化。

两个回归测试位于 `test_regulation_fixes.py`，分别覆盖单人及联机倍率、独立首领血量和例外单位。旧版试验目录的仿真器及哈希清单保持不变。
