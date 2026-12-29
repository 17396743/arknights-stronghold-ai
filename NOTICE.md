# Arknights Stronghold AI 许可与署名

## 项目原创代码

Copyright © 2026 Arknights Stronghold AI contributors

自本版本起，项目权利人有权独立授权的原创程序代码（包括自动化脚本、Web 前端、桌面端和训练代码）采用 **GNU Affero General Public License, version 3 only**（`AGPL-3.0-only`）。完整条款见 [LICENSE](LICENSE)。本声明不改变先前版本已授予的权利。

- 在许可条件下可以使用、修改、收费和再分发。本项目免费提供，无需购买激活码。此提醒不限制协议允许的收费行为。
- 分发修改版时应保留适用的版权及许可声明，注明修改和日期。分发可执行形式时须按第 6 条向接收者提供对应源码，包括必要的构建和安装脚本。
- 修改后如允许用户通过网络远程交互，须按第 13 条向所有此类用户显著提供免费获取该运行版本对应源码的途径。
- 与 GPLv3 代码组合时，各部分保留各自许可。第 13 条规定的网络交互要求适用于组合程序。接收者不能据此在两种许可间任选。

## 另有许可的组件

下列代码和资源依各自的许可及权利声明使用。混合文件中的上游贡献保留原许可。根目录的 AGPL 不替代这些许可，也不对 GPL 代码附加非商业限制。[GPLv3 全文](LICENSES/GPL-3.0.txt) 随附。

- [Archettto / AlphaArk](https://github.com/Archettto/alpha-ark) 和 [sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) 的引擎、规则实现及相关衍生代码按 `GPL-3.0-or-later` 提供。AlphaArk 原模型权重及评测报告按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 提供，未经另行授权不得商用。其他模型以各自随附的声明为准。
- [ArkStrongholdRL / ArkHarness v0.7.0](https://github.com/ArkStrongholdRL/ArkHarness/tree/d5f25458b1e2362fb7bc5deabaa892a97b1fa637) 采用 GPL-3.0-only。2026-12-29 在 `stronghold_maa/agent/solo20_adapter.py` 和 `solo20_worker.py` 中适配其 Solo20 候选编码、单人 20 难度敌方倍率和指令筛选规则，来源见上游 `harness/adapters/solo20.py`、`harness/engine.py` 与 `harness/planning/rules.py`。这些上游部分保留原许可，全文见 [GPLv3](LICENSES/GPL-3.0.txt)。
- 用户自行导入便携包时，作战台提取 [ArkGuardRL-Core](https://github.com/ArkStrongholdRL/ArkGuardRL-Core) 0.4.3（GPL-3.0-or-later）、所需数据与相应的 LICENSE 和 NOTICE，调用其原版 LiveEngine。根据 [ArkHarness 的资源声明](https://github.com/ArkStrongholdRL/ArkHarness/blob/d5f25458b1e2362fb7bc5deabaa892a97b1fa637/NOTICE)，七份 Solo20 权重仅供非商业使用，其中叙拉古权重蒸馏自 [JayziLi / siracusa-ai V23](https://github.com/JayziLi/siracusa-ai/tree/6986f281a7aa353094e86222c20dd75c385112a0/model)，适用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。此源码仓库不附带这些权重或运行库。
- [bmryggdrasil / AlphaStronghold](https://github.com/bmryggdrasil/AlphaStronghold/tree/7847ac20f547b8d2d8e9d9efd186c699499883c0) 的 v440 Actor、词表和可见局面编码器采用 MIT 许可。2026-12-29 添加单席位 ONNX 转换和经济动作映射，保留原作者声明。可选的 [QuickJS-NG](https://github.com/quickjs-ng/quickjs) 和 [quickjs-ng Python 绑定](https://pypi.org/project/quickjs-ng/) 依各自 MIT 许可提供，打包时随附声明。
- [CarlosDJY / garrison-rl v0.1](https://github.com/CarlosDJY/garrison-rl/tree/v0.1) 提供 SP3 经济模型及其实现。转换和适配保留上游 GPLv3 声明。可选权重与运行时二进制未提交至本仓库。
- 可选视觉模型来自 HarcoChen 的 [ArkHarness-ShopRecognition](https://www.modelscope.cn/models/HarcoChen/ArkHarness-ShopRecognition) 和 [ark-field](https://www.modelscope.cn/models/HarcoChen/ark-field)，数字 OCR 资源来自 [MaaCommonAssets](https://github.com/MaaXYZ/MaaCommonAssets)。请保留各自的资源声明。
- [c-x-b / arknights-live](https://github.com/c-x-b/arknights-live) 提供抓包与解析逻辑。原生采集器 `stronghold_maa/native/stronghold_cap/ak-cap.c` 及基于上游实现的 `stronghold_maa/agent/stronghold_proto.py` 等代码保留 `GPL-3.0-or-later`。
- YifanHere 在 PR #16 中贡献的 Node.js 辅助程序、Python 适配及实机修复保留 `GPL-3.0-or-later`。其中 `stronghold_maa/packet_sidecar` 基于 arknights-live v0.2.8。集成时调整了后端选择、生命周期、快照有效性和模型版本兼容逻辑。详情见该组件随附的 LICENSE 和 NOTICE.md。
- Vue、Pinia、MaaFramework、MaaAgentBinary、MaaTouch、PP-OCRv4、ONNX Runtime、PySide6 等组件保留各自许可。请一并保留适用的依赖和生成文件中的许可声明。
- 干员、装备、地图及识别参考数据来自 StrongholdAssistant、ASP Assistant、ArknightsGameData 等社区项目。游戏数据、生成的数据表、角色、图片、文字、音频及其他素材归各自权利人所有，不在上述软件授权范围内。

## 非官方作品与免责

本项目是玩家制作的非官方工具，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方无隶属关系，未获其授权或背书。请遵守游戏和相关平台的服务条款。

程序按现状提供。在适用法律允许的范围内不提供担保。权利人如有疑问，可通过项目 Issue 联系维护者。
