NOTICE / 第三方来源说明

本目录（stronghold_maa/packet_sidecar）包含 GPL-3.0-or-later 授权的开源改编/集成代码。
上游项目：arknights-live（https://github.com/c-x-b/arknights-live ，v0.2.8）
许可证：GNU General Public License v3.0 or later（全文见同目录 LICENSE 或上游仓库 LICENSE）。

构建方式：
  本目录 src/core.ts、src/index.ts 在构建时由 build.cjs 通过 esbuild 直接引用
  本地参考仓源码（可用 STRONGHOLD_REF_ROOT 或构建参数指定），
  打包生成 dist/sidecar.cjs。本仓库不修改参考仓文件，也不随仓库分发鹰角游戏版权 data/*.json。
  运行时读取 STRONGHOLD_REF_ROOT 下的 data/ 或此目录下的 data/。

ak-cap.exe（bin/ak-cap.exe）编译自上述参考仓 native/ak-cap 源码，未修改源码，不入 Git 版本库。

构建与运行前提：
  1. 克隆 arknights-live 参考仓到本机任意目录（含 src/、data/、native/ak-cap）；
  2. 本目录执行 npm ci 后，设置环境变量 STRONGHOLD_REF_ROOT 指向参考仓并执行 npm run build，生成 dist/sidecar.cjs；
  3. 按参考仓 native/ak-cap 的构建说明编译 ak-cap.exe 并放到 bin/ 目录；
  4. 运行时需要 Node.js 20+。ETW 需要管理员权限。显式选择 Npcap 时，如果驱动允许普通用户访问，可用普通权限启动。
  dist/、bin/ 与 node_modules/ 均为本机构建产物，不入 Git；参考仓源码与游戏数据也不随本仓库分发。

集成来源为 YifanHere 的 PR #16（提交 4c8448f7586bb2323b604552ab464cececb79f8c）。本次修改了导入路径、消息时效检查、结算清理、连续对局处理、Npcap 权限判断和本次临时抓包文件清理。原始上游版本为 [v0.2.8](https://github.com/c-x-b/arknights-live/tree/63375f884d2e2caddcffd923b1934e25c8174cbe)。
