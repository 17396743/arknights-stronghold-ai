# 单人 20 难 V8 小模型

将 `solo20_tiny3.onnx`（3M）或 `solo20_mid8.onnx`（8M）放在 `stronghold_maa/models/`，刷新工作台模型列表，在单人分区选择对应名称。`_ppo` 表示继续强化训练的版本，`_int8` 表示压缩了权重。不同文件可并存，保留旧通才方便对照。训练权重 `.pt` 只供 PyTorch 使用。

## 三种训练配置

| 设计 | 窄模型 tiny | 中型模型 mid8 | 剪枝模型 pruned |
| --- | ---: | ---: | ---: |
| 参数量 | 3,133,213 | 7,964,957 | 14,279,133 |
| 隐藏维度 / 层数 | 192 / 4 | 320 / 4 | 512 / 4 |
| Transformer 前馈内宽 / 融合前馈内宽 | 768 / 384 | 1056 / 640 | 896 / 384 |
| 初始化 | 从头蒸馏 | 从头蒸馏 | 校准 V8.4 后微调 |
| FP32 ONNX 字节 | 12,623,413 | 31,949,889 | 57,205,851 |
| 主要权重存为 INT8 后的字节 | 未测 | 8,261,014 | 14,655,070 |

三个模型都接收 `obs[B,2119]`、`action_mask[B,56]`，返回 `logits[B,56]`、`value[B]`。策略保留 96 个实体、8 头注意力、选策、商店、整备与格位指针。蒸馏只在合法动作上匹配教师分布与首选动作，开局选策样本权重为 6，价值头拟合教师的标量估值。按整局种子留出约 5% 轨迹做验证，以验证损失最低的轮次导出。通关指标另用新种子独立测量。

剪枝时用每个通道的激活方差和输出权重选取保留通道，在中心化激活上用带正则的最小二乘拟合缺失通道的贡献，校正输出偏置，再进行蒸馏。压缩 ONNX 文件只改变常量权重的存储格式，实际延迟需要单独测量。

## 复现实验

在 `stronghold_rl_ai/` 下执行。采样和训练使用支持 BF16 的 CUDA 环境及本目录依赖。CPU 评测另需 `onnxruntime`。教师为 V8.4 单人通才，训练检查点的 SHA-256 为 `2f2767408575a1799820b7c595b8524acb1c3110db1b0fabaec04e7ed8c790b5`。命令中的输出目录应与现有训练记录分开。

```powershell
$teacher = 'runs/v84_push_limit/champions/generalist_solo20_v84_champ.pt'
$dir = 'runs/compact_reproduction'
python compact_rollout.py $teacher --record --out "$dir/data" --start 7101000 --groups 4 --episodes 128 --batch 96
python compact_distill.py $teacher --data "$dir/data" --kind pruned --out "$dir/slim" --epochs 3
python compact_quantize.py "$dir/slim/best.onnx" "$dir/solo20_compact14_int8.onnx"
python compact_rollout.py $teacher --record --out "$dir/data" --start 7101512 --groups 2 --episodes 128 --batch 96
python compact_distill.py $teacher --data "$dir/data" --kind tiny --out "$dir/tiny" --epochs 12
python compact_distill.py $teacher --data "$dir/data" --kind mid8 --out "$dir/mid8" --epochs 12 --batch 512 --seed 4217
python compact_quantize.py "$dir/mid8/best.onnx" "$dir/solo20_mid8_int8.onnx"
python compact_rollout.py "$dir/tiny/best.pt" --out "$dir/gpu" --start 8325100 --episodes 100 --batch 64
python compact_ort_eval.py "$dir/tiny/best.onnx" --out "$dir/cpu.json" --start 8325100 --episodes 100 --workers 5 --threads 1 --batch 10
python compact_ort_eval.py "$dir/tiny/best.onnx" --out "$dir/audit.json" --start 8961200 --episodes 200 --workers 5 --threads 1 --batch 10
```

GPU 浮点计算可能产生差异。实验中，剪枝版使用前 512 局，tiny 和 mid8 使用相同的 768 局。tiny 和 mid8 的权重以验证损失最低的轮次为准，训练 12 轮后分别选择第 9、10 轮。8M 表示参数量。权重压缩后运行时仍用 FP32 计算，压缩前后需要分别验证。

继续蒸馏可用 `--init` 指定同一结构的学生检查点，新轨迹可用 `compact_rollout.py 学生.pt --record --teacher 教师.pt` 并指定新的种子区间和输出目录。用 PPO 热启动时，按表格设置 `--hidden-dim`、`--num-blocks`、`--ffn-dim`、`--fusion-ffn-dim`，并启用 `--enable-v8-obs --hl-gauss-value`。蒸馏导出的权重不含 PPO 优化器和环境状态。

## 3M 和 8M 的同预算 PPO 对照

从各自的蒸馏检查点初始化并约束策略漂移。用同一批 96 个种子看训练趋势，每 16 轮保留一个快照。两个训练任务依次执行，避免相互抢占 GPU。每个模型共计 48 轮、786,432 个环境步，前三轮只训练价值头。以下命令承接上面的 `$dir`。

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$common = '--device cuda --enable-v8-obs --difficulty-mode mode_single_20 --r14-primary-clear --smooth-boss-reward --stage2-focus-weight 0.6 --upgrade-elite-gate --round-gae --hl-gauss-value --no-value-clip --phase-balance --amp-bf16 --no-boss-curriculum --num-envs 64 --env-workers 8 --steps-per-env 256 --ppo-updates 48 --ppo-epochs 2 --minibatch-size 512 --lr 1e-5 --clip-coef 0.12 --ent-coef-start 0.002 --ent-coef-end 0.0005 --target-kl 0.012 --anchor-kl-coef 0.1 --anchor-kl-end 0.035 --anchor-early-mult 0.7 --vf-warmup-updates 3 --eval-seed-base 9631000 --eval-episodes 96 --eval-batch-envs 64 --eval-interval 16 --snapshot-interval 16 --seed 37'.Split(' ')
foreach ($name in 'tiny','mid8') {
    $shape = if ($name -eq 'tiny') { 192, 768, 384 } else { 320, 1056, 640 }
    $init = "$dir/$name/best.pt"
    python train.py @common --hidden-dim $shape[0] --ffn-dim $shape[1] --fusion-ffn-dim $shape[2] --init-from $init --anchor-ckpt $init --out-dir "$dir/ppo_$name"
    if ($LASTEXITCODE) { throw "PPO failed for $name" }
}
```

各自的 `logs/metrics.jsonl` 中，`ppo_train` 记录带探索的训练窗口，`init_eval` 和 `ppo_eval` 记录固定种子的贪心策略成绩。`training_seconds` 累加采样和更新耗时，不含评测与导出。`ppo_optim_steps` 记录实际 PPO 优化器更新数。比较训练收益时，在新的相同种子上分别运行蒸馏权重和 `checkpoints/upd_0048.pt`，对比 `avg_reward`、`clear` 和 `r15`。同一局的回报保存在 `games[].episode_return`，为各步奖励的未折扣和。

先在 256 局独立验证集上按 R14 通关数选择快照，同分依次比较 R15 击杀数和平均回报，仍相同则保留较早的版本。再用其他 1,024 个种子比较相同步数的模型和事先选定的快照。下面的命令复现各阶段的评测，最后两个种子区间都和训练期的 96 局分开。

```powershell
foreach ($name in 'tiny','mid8') {
    foreach ($step in 0,16,32,48) {
        $file = if ($step) { "$dir/ppo_$name/checkpoints/upd_{0:D4}.pt" -f $step } else { "$dir/$name/best.pt" }
        python compact_rollout.py $file --out "$dir/validate/${name}_$step" --start 11430000 --episodes 256 --batch 64
        if ($LASTEXITCODE) { throw "Validation failed for $file" }
    }
}
foreach ($name in 'tiny','mid8') {
    $records = foreach ($step in 0,16,32,48) {
        $record = Get-Content -Raw "$dir/validate/${name}_$step/11430000.json" | ConvertFrom-Json
        [pscustomobject]@{ step=$step; clear=$record.clear; r15=$record.r15; reward=$record.avg_reward; early=-$step }
    }
    $best = ($records | Sort-Object clear,r15,reward,early -Descending | Select-Object -First 1).step
    foreach ($step in (0,48,$best | Select-Object -Unique)) {
        $file = if ($step) { "$dir/ppo_$name/checkpoints/upd_{0:D4}.pt" -f $step } else { "$dir/$name/best.pt" }
        python compact_rollout.py $file --out "$dir/test/${name}_$step" --start 12888000 --episodes 1024 --batch 64
        if ($LASTEXITCODE) { throw "Test failed for $file" }
    }
}
```

复验训练随机性时，保持初始权重与训练参数不变，分两次把 `--seed 37` 改为 `--seed 73` 和 `--seed 109`。每次使用独立的 PPO 输出目录和测试结果目录。复验固定看第 48 轮，不再重选快照。按训练种子分别计算 1,024 局成绩和相对初始版本的涨幅，再取三次的算术平均。相同的开局在多次训练间复用，对局样本量仍按 1,024 计算。

导出第 48 轮的 8M 策略，另测压缩权重对完整对局的影响。使用其他轮次时修改检查点路径。

```powershell
python export_onnx.py --ckpt "$dir/ppo_mid8/checkpoints/upd_0048.pt" --out "$dir/solo20_mid8_ppo.onnx"
python compact_quantize.py "$dir/solo20_mid8_ppo.onnx" "$dir/solo20_mid8_ppo_int8.onnx"
foreach ($model in 'solo20_mid8_ppo','solo20_mid8_ppo_int8') {
    python compact_ort_eval.py "$dir/$model.onnx" --out "$dir/${model}_cpu.json" --start 8325100 --episodes 100 --workers 5 --threads 1 --batch 10
    python compact_ort_eval.py "$dir/$model.onnx" --out "$dir/${model}_audit.json" --start 8961200 --episodes 200 --workers 5 --threads 1 --batch 10
}
```

## 同预算实测

2026 年 12 月 15 日，使用上述 V8.4 蒸馏权重和 RTX 5090，每种结构分别用 PPO 种子 37、73、109 训练。每次都用相同的 1,024 个测试开局。表中列的是每次通关数和三次的平均表现。

| 模型 | 蒸馏版 / 1,024 | PPO 37 | PPO 73 | PPO 109 | PPO 平均通关率 | 平均回报增量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.13M | 596 | 620 | 619 | 623 | 60.61% | +2.99 |
| 7.96M | 595 | 627 | 620 | 616 | 60.64% | +2.77 |

两个模型在这次预算下的通关率相近。8M 的蒸馏验证损失较低，PPO 后没有显示出稳定的通关优势。种子 37 的两组训练依次运行，仅计采样和优化耗时，3M 为 398.53 秒，8M 为 436.80 秒。种子 73 和 109 的任务并行运行，不用于计时。此处只改变了 PPO 种子，未重复蒸馏。

## 通关口径

所有模型使用同一套离线仿真器的单人 20 难、自然禁选、无指定阵营、完整候选策略、满血 Boss、不锁血。取合法动作中分数最高的动作。不开额外的规则接管或前瞻搜索。R14 取终局 `info["cleared"]`，需击杀首领并存活。R15 为额外首领击杀，均以全体开局数为分母。仿真器的波次时限、首领路线和随从存在近似，实机还受画面识别及操作耗时影响。
