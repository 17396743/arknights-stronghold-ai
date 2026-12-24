# NOTICE / 版权与开源声明

## 非官方作品

本项目是玩家自制的非官方同人工具，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方没有任何关系，未获其授权或认可。
《明日方舟》及「卫戍协议」相关的名称、角色、立绘、文本、音频、贴图、模型与游戏数据，版权归原权利人所有。

## 本仓库的许可

- 本仓库自行编写的代码（除文件中另有声明外）按 **GPL-3.0-or-later** 发布，详见 [LICENSE](LICENSE)。
- 模型权重（Releases 中分发的 ONNX / Rust 权重等）与评测报告来自上游或基于上游架构的微调，按 **CC BY-NC 4.0**（https://creativecommons.org/licenses/by-nc/4.0/ ）提供：仅限个人免费学习、研究与交流，严禁售卖、搭售、付费分发或用于任何商业/收费服务。
- 游戏数据及由其生成的数据表、头像、图片等素材不在上述代码许可范围内，本仓库也无权就这些内容向任何人授权，权利人保留所有权利。

## 上游与第三方项目

- **Archettto / AlphaArk**（https://github.com/Archettto/alpha-ark ，固定 commit `7fe74d65d6de1d714be5e34b2bdf54d84c04758b`，v0.3.2）：提供游戏引擎、候选生成、经济决策网络、站位生成器与评分器。代码按 GPL-3.0-or-later 提供；原模型权重与评测报告按 CC BY-NC 4.0 提供。本仓库包含其 Windows CPU 适配源码 `stronghold_maa/alphaark/alphaark_cpu.rs` 及基于其引擎的修改代码。
- **sganggs / Stronghold-Protocol**（https://github.com/sganggs/Stronghold-Protocol ，固定 commit `3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa`）：提供卫戍协议规则实现与数据格式，代码按 GPL-3.0-or-later 提供；其仓库中的游戏数据与素材同样归原权利人所有。
- **c-x-b / arknights-live**（https://github.com/c-x-b/arknights-live ，v0.2.8）：`stronghold_maa/packet_sidecar` 抓包模块的改编与集成来源，遵循 GPL-3.0-or-later；详见 `stronghold_maa/packet_sidecar/NOTICE.md` 与 `stronghold_maa/packet_sidecar/LICENSE`。
- **MaaFramework / MaaAgentBinary / MaaTouch / PP-OCRv4（PaddleOCR）/ ONNX Runtime / PySide6** 等第三方组件：各自保留上游许可证；绿色便携包内随附对应许可文本与源码附件。
- 干员、装备、地图及识别参考数据来自 **StrongholdAssistant、ASP Assistant、ArknightsGameData** 等社区项目，保留其上游声明与许可；角色图片与游戏数据受原权利人权利约束。

## 使用限制与免责

- 本项目仅供个人学习、强化学习算法研究与技术交流使用；原模型权重（CC BY-NC 4.0）及上游声明禁止商业使用。
- 本项目按「现状」提供，不提供任何明示或默示担保，使用风险自负；请遵守游戏及相关平台的服务条款。
- 权利人如认为本项目侵犯其合法权益，请通过 Issue 联系，我们会立即处理。
