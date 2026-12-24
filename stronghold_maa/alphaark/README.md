# AlphaArk 单人 20 难实机适配

此版本供个人免费学习和交流。请保留原作者署名、模型许可、源码和两份 NOTICE。包含原模型权重的版本不得出售、搭售、付费分发或用于收费服务。此适配由社区制作，未经原作者或游戏官方背书。

## 来源与变更

- [Archettto / AlphaArk](https://github.com/Archettto/alpha-ark/tree/7fe74d65d6de1d714be5e34b2bdf54d84c04758b) 提供游戏引擎、候选生成、经济网络、站位生成及评分算法。[v0.3.2 发布页](https://github.com/Archettto/alpha-ark/releases/tag/v0.3.2) 提供原始推理权重（本次更新 `econ-v0.3.2`；站位生成器仍为 `placement-v0.2.0`，评分器仍为 `placement-scorer-v0.1.0.bin`）。作者的测试基于同人复刻环境，无法据此推断本适配在实机的胜率。
- 上游规则与数据来自 [sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol/tree/3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa)，使用 AlphaArk 固定的 V3_1_1 数据补丁。作品与鹰角网络、Yostar 及关联方无关。游戏名称、角色、立绘、文本、素材和游戏数据的权利归原权利人所有。
- 2026-12-16 的实机适配增加 Windows CPU 进程、逐帧观测转换、目标格定位、动作回执和工作台入口。Rust 运行路径改为本地相对目录，禁用 Unix 推理套接字，增加通过标准输入和输出通信的 alphaark_cpu。
- 2026-12-24 升级到 AlphaArk v0.3.2：引擎源码由 `48cda56` 更新到 `7fe74d6`（包含 v0.3.1 起新增的战斗规则、敌人时序与友方合作规则修正、v0.3.2 的终极模拟敌人数值表等），经济模型替换为 `econ-v0.3.2`。构建会将两份终极模拟敌人数值表列入校验清单，实机适配器未设置 `SH_ENEMY_BUFFS` 来加载这些表。默认规则沿用适配器配置（`SH_REAL_FIXES=all` 对应实机移除了单人急行军速度加成；训练与正式评测用 `all,-solomove`）。按上游 v0.3.2 要求，实机默认跳过装备「投机骰子」（`SH_EQUIP_BAN=chess_item_5_06:chess_`）；官方游戏中该装备会替换当前策略，而模型尚未覆盖所有策略的技能操作。
- AlphaArk 与 Stronghold-Protocol 的代码分别按 GPL-3.0-or-later 提供。适配后的 Rust 代码和离线依赖在同目录 AlphaArk-source.zip，编译方法见包内 BUILD.txt。工作台适配层以 Python 源码随包提供。查看 [LICENSE](LICENSE)、[NOTICE](NOTICE.md)、[上游许可证](upstream-LICENSE) 和 [上游声明](upstream-NOTICE.md)。
- AlphaArk 的模型权重和评测报告采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。游戏数据及衍生内容不在这些许可范围内。各依赖保留各自许可证。

## 运行方式

开局前在游戏里核对「单人 20 难」和「二重奏（复奏）」。作者的训练只覆盖复奏，五阶自选候选为莫菲丝和赤刃明霄陈。请按自己的解锁情况设置自编与禁用组。两个候选都支持识别和摆位，模型会根据局面决定是否上场。技能和模组沿用作者表内的固定配置，本程序不会更改客户端配置。

原版经济网络对可执行的买卖、升级、刷新、冻结、上下场、装备、关联和选牌动作排序。模型为每个目标分别打分。普通回合用站位生成器采样 16 次，结合原版候选去重并评分。自 v0.3.2 起，实机不会把「投机骰子」作为穿戴候选；工作台策略层也会再次拦截，防止误穿。首领回合按原版配置贪心摆位。每次执行前由工作台核对画面和人工控制开关，失败时停止，绝不自动换成其他模型或套用阵容脚本。

工作台会在引擎返回普通回合候选阵型时，把当前实际棋盘也加入候选并作为比较基准，与引擎候选逐一带入战斗推演，按当前回合的预测胜率、预计漏怪数、预计掉血、首领剩余血量、预计干员阵亡数和击杀比例排序。初始候选全部评分后，再以其中最优方案为基础做局部搜索：先尝试把其他候选里各干员已经出现过的位置和朝向逐个替换进来，再尝试交换两名干员的格子（各自朝向不变）、原地改朝向，以及把单名干员移到任意合法格并任选朝向；局部搜索默认总预算为 400 次推演、约 10 秒，达到完美预测、没有改进或预算用完时停止。只要首轮搜索提前收敛（`local_optimum`）、尚未达到完美预测且仍有预算剩余，工作台就会把本轮得到的最优阵型视为新的当前棋盘，换种子让引擎再采一批候选，同时保留旧候选和已经搜过的改进方案，并在剩余预算内继续搜索；默认最多 2 轮，某一轮没有继续提升、预算用尽、达到完美预测或达到轮数上限就停止。只有最终严格优于真实当前棋盘时才会换阵，预测失败或旧引擎未返回候选时自动保留原版结果。日志会同时打印当前阵、搜索前最优、首轮最优（发生递归时）和最终结果的预测指标。该重排目前仅用于标准原版 AlphaArk，首领回合及低换位、血狼、变形者等衍生版仍使用各自的原有摆位逻辑。

默认通过识别屏幕获取信息，也可选择本机抓包辅助。程序无法读取隐藏敌人、未来波次或游戏内部状态。局中接管时，资金、阵营层数、已穿装备或干员身份可能缺失。未支持的自选干员不会进入模型，身份不明的占用格会保留。确认页信息不足、切换场景、地图不符、重复交易风险或无法复核时请人工接管。召唤物会预留位置，特殊主动技能与未映射弹窗可能需要手动操作。轮换位置缺少合法空格时会保留原位。原版并未提供直接操作客户端的接口，本包通过工作台现有的截图、点按、拖动与验证功能执行。

## 工作台组件与数据

- 截图、识别及触控使用 [MaaFramework v5.16.1](https://github.com/MaaXYZ/MaaFramework/releases/tag/v5.16.1) 的动态库。对应的引擎源码压缩包在 licenses/MaaFramework-5.16.1-source.zip。运行环境里的 MaaAgentBinary 1.0.1 文件与 [MaaXYZ 公开版本](https://github.com/MaaXYZ/MaaAgentBinary/tree/bd83c0fdd8c33040a7845f2bf6801e532842ee39) 对应。其中 MaaTouch 的源码在 licenses/MaaTouch-1.1.0-source.zip，其他上游地址见 runtime/python/Lib/site-packages/MaaAgentBinary/README.md。
- Python 及第三方依赖的许可证保留于 runtime/python 和各库目录。识别使用 PP-OCRv4。PaddleOCR 与 FlatBuffers 采用 Apache License 2.0，协议全文可见 licenses/StrongholdAssistant/LICENSE。
- 工作台内的干员、装备、地图及识别参考数据来自 StrongholdAssistant、ASP Assistant、ArknightsGameData 等项目。保留上游的 [声明](licenses/StrongholdAssistant/NOTICE) 和许可证。角色图片与游戏数据受原权利人权利约束。

## 版本兼容

原版可使用 [v0.3.2](https://github.com/Archettto/alpha-ark/releases/tag/v0.3.2) 的经济 v0.3.2 与摆位 v0.2.0，兼容 [v0.3.1](https://github.com/Archettto/alpha-ark/releases/tag/v0.3.1) 的经济 v0.3.1 与摆位 v0.2.0，也可沿用 [v0.3.0](https://github.com/Archettto/alpha-ark/releases/tag/v0.3.0) 的经济 v0.3.0 与摆位 v0.1.0。程序按清单提交号核对文件名、内容和启动后的引擎版本。升级时请整体替换原版目录，勿混用文件。低换位、血狼和变形者仍使用旧版组件。

## v0.3.2 原始文件 SHA-256

| 文件 | SHA-256 |
| --- | --- |
| econ-v0.3.2 | 2e51dfd217980aad5158dc97c5221c68218aa0aa0d561cb1267a8db8915aa41c |
| econ-v0.3.2.json | b64b91aad4e715c2234b2abe6691124f7758ac757077980a92ee06dbd1fc7de6 |
| placement-v0.2.0.genrs | f97cef538b69e0e194a7924ef482cf2c3ec282c14700ec036704024c09bfa82a |
| placement-scorer-v0.1.0.bin | 34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d5a070465d60f4 |

SHA256SUMS 是作者的完整发布清单。实机推理无需其中的 PyTorch 训练文件。manifest.json 记录本包实际加载的组件。
