# Windows DirectML 推理

在「设备与偏好 → GPU 推理加速」中打开总开关，选择设备与模块，保存并重新启动对局。总开关默认关闭。自动模式按 DXGI 独立显存大小选择支持 D3D12 的设备。性能测试使用独立进程和固定输入，执行一次预热后取七次中位数，不改变已保存的设置。

- Maa OCR 使用 Maa 的 DirectML 接口，资源加载失败后尝试 CPU。关闭时保持原有 Maa 资源初始化行为。
- ONNX 策略包括通用策略、Solo20、AlphaStronghold 和 Garrison SP3。视觉识别单独控制，默认关闭。小模型的显存传输开销可能超过推理收益。
- 原生经济网络支持 standard、conditional、ops15 的编码层。候选生成、摆位、模拟和排序仍在 Rust 中执行。测试页只抽取一个已导出的编码器，对比 ONNX Runtime 的 CPU 和 DirectML，不含进程通信。
- 运行时可把不支持的算子分配给 CPU。设备、运行库或模型不可用时检查当前对局状态和推理日志。通用 ONNX 会在 DirectML 运行异常时重建 CPU 会话并重试一次。

## 准备依赖

在单独的 Windows x64 Python 环境中使用项目依赖，将 CPU 版 onnxruntime 依赖替换为 onnxruntime-directml。两者共用 Python 模块名，避免在同一环境混装。本次验证使用 onnxruntime-directml 1.24.4。导出编码器还需要 numpy 和 onnx。只启用 Maa OCR 时无需导出编码器。

## 可选的原生经济网络

保留原有 CPU 引擎及其校验。从 stronghold_maa 目录运行下列 PowerShell 7 命令。需要已安装的 GNU Rust 工具链、PATH 中的 MinGW gcc、项目的三个源码归档和已校验的本地模型。

```powershell
$work = Join-Path $env:TEMP ("stronghold-gpu-" + (New-Guid))
$rust = Join-Path $HOME '.rustup\toolchains\stable-x86_64-pc-windows-gnu'
$gcc = (Get-Command gcc.exe -ErrorAction Stop).Source
python scripts/build_stronghold_engine.py --gpu-bridge --inputs alphaark/sources --work $work --toolchain $rust --gcc $gcc --dist gpu
if ($LASTEXITCODE -ne 0) { throw '构建失败' }
$weights = Get-ChildItem models -File -Recurse | Where-Object { $_.Name -match '^(econ-v[0-9.]+|cur|siracusa-v23\.bin|victoria-v1\.bin)$' }
if ($weights) { python scripts/export_gpu_encoder.py @($weights.FullName) }
```

构建脚本检查输入摘要和生成的程序，单独输出 gpu/stronghold_engine_gpu.exe 和 gpu/gpu-manifest.json。不同工具链可能生成不同摘要。发布者应复核来源、离线验证结果和二进制 SHA-256，确认后在 agent/gpu_native.py 中维护 BRIDGE_SHA256。摘要不符时继续使用 CPU。模型包不能指定程序路径或命令。

导出工具使用权重和 JSON 元数据的联合摘要命名图文件，保存在 gpu/encoders。仅使用可信本地导出结果。模型更新后需要重新导出。禁止把二进制或权重随源码提交。

桥接程序通过原有串行管道发送最多 128 个词元的浮点输入。首轮同时计算 CPU 与 GPU 输出，使用 CPU 结果。逐元素绝对误差不超过 0.002 加 CPU 值绝对值的 0.02% 时，后续请求才采用 GPU 结果。超长输入走 CPU，首轮不符或收到推理失败标志后本进程停用 GPU 编码。
