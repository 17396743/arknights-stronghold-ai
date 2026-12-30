# NOTICE / 版权与开源声明

## 非官方作品

本项目是玩家自制的非官方同人工具，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方没有任何关系，未获其授权或认可。
《明日方舟》及「卫戍协议」相关的名称、角色、立绘、文本、音频、贴图、模型与游戏数据，版权归原权利人所有。

## AlphaArk 组件许可

- 此目录中的 AlphaArk 和 Stronghold-Protocol 引擎代码按 [GPL-3.0-or-later](LICENSE) 提供。上游来源及改动见 [README](README.md) 和[上游声明](upstream-NOTICE.md)。
- 原版模型权重与评测报告适用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，请勿用于商业用途。
- 统一引擎的标准分支基于 [AlphaArk v0.4.0](https://github.com/Archettto/alpha-ark/tree/74913c77c39fb62aa1d7f22954b843c08bc1e6d1)，支持新版经济、叠层表与摆位权重。
- 适配层同时支持原版 v0.3.2、v0.3.1 和 v0.3.0。低换位版支持与原版配套的 v0.3.2 或 v0.3.0 组件，血狼与变形者沿用旧版摆位器和评分器。文件以对应版本的 manifest.json 为准。

## 上游与第三方项目

- **Archettto / AlphaArk**（https://github.com/Archettto/alpha-ark ，新版提交 7fe74d6，兼容旧版 48cda56 和 393a6ca）：提供游戏引擎、候选生成、经济决策网络、站位生成器与评分器。代码按 GPL-3.0-or-later 提供；原模型权重与评测报告按 CC BY-NC 4.0 提供。本仓库包含其 Windows CPU 适配源码 `stronghold_maa/alphaark/alphaark_cpu.rs` 及基于其引擎的修改代码。
- **sganggs / Stronghold-Protocol**（https://github.com/sganggs/Stronghold-Protocol ，固定 commit `3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa`）：提供卫戍协议规则实现与数据格式，代码按 GPL-3.0-or-later 提供；其仓库中的游戏数据与素材同样归原权利人所有。
- **c-x-b / arknights-live**（https://github.com/c-x-b/arknights-live ，v0.2.8）：`stronghold_maa/packet_sidecar` 抓包模块的改编与集成来源，遵循 GPL-3.0-or-later；详见 `stronghold_maa/packet_sidecar/NOTICE.md` 与 `stronghold_maa/packet_sidecar/LICENSE`。
- **MaaFramework / MaaAgentBinary / MaaTouch / PP-OCRv4（PaddleOCR）/ ONNX Runtime / PySide6** 等第三方组件：各自保留上游许可证；绿色便携包内随附对应许可文本与源码附件。
- 干员、装备、地图及识别参考数据来自 **StrongholdAssistant、ASP Assistant、ArknightsGameData** 等社区项目，保留其上游声明与许可；角色图片与游戏数据受原权利人权利约束。

## 使用限制与免责

- AlphaArk 原模型权重和评测报告按 CC BY-NC 4.0 提供，未经另行授权不得商用。这一限制不适用于按 GPL 授权的引擎代码。
- 本项目按「现状」提供，不提供任何明示或默示担保，使用风险自负；请遵守游戏及相关平台的服务条款。
- 权利人如认为本项目侵犯其合法权益，请通过 Issue 联系，我们会立即处理。
