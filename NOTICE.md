# NOTICE / 版权与开源声明

## 非官方作品

本项目是玩家自制的非官方同人工具，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方没有任何关系，未获其授权或认可。
《明日方舟》及「卫戍协议」相关的名称、角色、立绘、文本、音频、贴图、模型与游戏数据，版权归原权利人所有。

## 组件许可与署名

- [YifanHere 的 PR #16](https://github.com/bluenight258/arknights-stronghold-ai/pull/16) 提供了 Node.js 辅助程序、Python 适配与多项实机修复。保留该贡献随附的 [GPL-3.0-or-later 许可文本](stronghold_maa/packet_sidecar/LICENSE)。本次集成修改了后端选择、生命周期、快照有效性和模型版本兼容逻辑。
- AlphaArk 及 Stronghold-Protocol 的引擎代码见 [AlphaArk 许可](stronghold_maa/alphaark/LICENSE) 与[上游声明](upstream-NOTICE.md)。AlphaArk 原版模型权重和评测报告适用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，请勿用于商业用途。
- 游戏数据及由其生成的数据表、头像、图片等素材由各自权利人保留权利。
- 以上记录各组件的来源和随附声明。本次合并未对仓库内其他原创代码另行作出统一授权。对外分发组合程序前需核对适用的许可及对应源码。

## 上游与第三方项目

- **Archettto / AlphaArk**（https://github.com/Archettto/alpha-ark ，新版提交 48cda56，兼容旧版 393a6ca）：提供游戏引擎、候选生成、经济决策网络、站位生成器与评分器。代码按 GPL-3.0-or-later 提供；原模型权重与评测报告按 CC BY-NC 4.0 提供。本仓库包含其 Windows CPU 适配源码 `stronghold_maa/alphaark/alphaark_cpu.rs` 及基于其引擎的修改代码。
- **sganggs / Stronghold-Protocol**（https://github.com/sganggs/Stronghold-Protocol ，固定 commit `3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa`）：提供卫戍协议规则实现与数据格式，代码按 GPL-3.0-or-later 提供；其仓库中的游戏数据与素材同样归原权利人所有。
- **c-x-b / arknights-live**（https://github.com/c-x-b/arknights-live ，v0.2.8）：`stronghold_maa/packet_sidecar` 抓包模块的改编与集成来源，遵循 GPL-3.0-or-later；详见 `stronghold_maa/packet_sidecar/NOTICE.md` 与 `stronghold_maa/packet_sidecar/LICENSE`。
- **MaaFramework / MaaAgentBinary / MaaTouch / PP-OCRv4（PaddleOCR）/ ONNX Runtime / PySide6** 等第三方组件：各自保留上游许可证；绿色便携包内随附对应许可文本与源码附件。
- 干员、装备、地图及识别参考数据来自 **StrongholdAssistant、ASP Assistant、ArknightsGameData** 等社区项目，保留其上游声明与许可；角色图片与游戏数据受原权利人权利约束。

## 使用限制与免责

- 本项目仅供个人学习、强化学习算法研究与技术交流使用；原模型权重（CC BY-NC 4.0）及上游声明禁止商业使用。
- 本项目按「现状」提供，不提供任何明示或默示担保，使用风险自负；请遵守游戏及相关平台的服务条款。
- 权利人如认为本项目侵犯其合法权益，请通过 Issue 联系，我们会立即处理。
