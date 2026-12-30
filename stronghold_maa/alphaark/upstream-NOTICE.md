# 上游项目声明（upstream-NOTICE）

本文件汇总 AlphaArk 与 Stronghold-Protocol 的上游声明要点。完整原文请以仓库内固定 commit 的 NOTICE 为准。

## 1. Archettto / AlphaArk

标准引擎固定在 v0.4.0 提交 `74913c77c39fb62aa1d7f22954b843c08bc1e6d1`，旧版 v0.3.2 对应 `7fe74d65d6de1d714be5e34b2bdf54d84c04758b`。

上游地址：https://github.com/Archettto/alpha-ark

- 本项目是玩家自制的非官方同人作品，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方没有任何关系，未获其授权或认可。
- 《明日方舟》及「卫戍协议」相关的名称、角色、文本与数据，版权归原权利人所有。
- 上游自己编写的代码（`engine/`、`training/`、`scripts/` 中的源码）按 GPL-3.0-or-later 发布。
- 模型权重（Releases）与评估报告按 CC BY-NC 4.0 发布。
- 游戏数据及由其生成的数据：`data/` 下的模拟数据、装备与自选池、对上游数据的补丁、`engine/` 下的数据表、`training/econ/` 下的数值表、`training/econ/full/enemy_buffs_single20.json`、`enemy_buffs_multi_abyss.json` 和 `enemy_buffs_multi_abyss_1212.json` 等，不适用以上任何许可，版权归原权利人。
- 上游规则实现、数据格式和战斗模拟移植自 Stronghold-Protocol（https://github.com/sganggs/Stronghold-Protocol ，GPL-3.0-or-later）。
- 上游声明中的使用限制：仅供学习交流与个人非商业使用，严禁任何形式的盈利；按现状提供、不提供担保。

## 2. sganggs / Stronghold-Protocol（固定 commit 3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa）

上游地址：https://github.com/sganggs/Stronghold-Protocol

- 卫戍协议：盟约 · Stronghold Protocol 是《明日方舟》限时玩法「卫戍协议：盟约」的非官方同人复刻，与 Hypergryph、Yostar 及其关联方没有任何关联，也未获得其授权或认可。
- 上游自己编写的源代码与文档文字以 GPL-3.0-or-later 发布；全文见上游 LICENSE。
- 例外：`tools/local-extract/aklz4.py` 来自 isHarryh/Ark-Unpacker，保持 BSD-3-Clause 许可；npm 第三方库与字体保留各自许可证。
- 《明日方舟》及「卫戍协议」相关的全部名称、角色、美术、Spine 模型、界面图、音乐音效、文本与游戏数据，版权归上海鹰角网络科技有限公司及其授权方所有，不属 GPL 授权范围。
- 附加许可（GPL-3.0 第 7 条）：允许与 pixi-spine 中的 Spine Runtimes 组合后分发；Spine Runtimes 本身仍受其自身许可证约束。
