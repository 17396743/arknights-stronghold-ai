NOTICE / 第三方来源说明

本目录（stronghold_maa/packet_sidecar）包含 GPL-3.0-or-later 授权的开源改编/集成代码。
上游项目：arknights-live（https://github.com/c-x-b/arknights-live ，v0.2.8）
许可证：GNU General Public License v3.0 or later（全文见同目录 LICENSE 或上游仓库 LICENSE）。

构建方式：
  本目录 src/core.ts、src/index.ts 在构建时由 build.cjs 通过 esbuild 直接引用
  本地参考仓源码（默认 D:\arknights-live-ref\src，可通过环境变量 STRONGHOLD_REF_ROOT 或参数覆盖），
  打包生成 dist/sidecar.cjs。本仓库不修改参考仓文件，也不随仓库分发鹰角游戏版权 data/*.json。
  运行时通过配置项 refRoot/dataRoot 指向本机参考仓目录加载 data/。

ak-cap.exe（bin/ak-cap.exe）编译自上述参考仓 native/ak-cap 源码，未修改源码，不入 Git 版本库。

构建与运行前提：
  1. 克隆 arknights-live 参考仓到本机任意目录（含 src/、data/、native/ak-cap）；
  2. 本目录执行 npm install 后，设置环境变量 STRONGHOLD_REF_ROOT 指向参考仓并执行 npm run build，生成 dist/sidecar.cjs；
  3. 按参考仓 native/ak-cap 的构建说明编译 ak-cap.exe 并放到 bin/ 目录；
  4. 运行时需要 Node.js 20+ 与管理员权限（抓网卡流量）。
  dist/、bin/ 与 node_modules/ 均为本机构建产物，不入 Git；参考仓源码与游戏数据也不随本仓库分发。
