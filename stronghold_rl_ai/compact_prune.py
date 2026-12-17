"""用真实观测校准 V8 前馈层，保留注意力、残差宽度和策略接口。"""
from __future__ import annotations

import math
from contextlib import ExitStack

import torch
from torch import nn

from model import StrongholdActorCritic


class _Moments:
    """分批合并 SiLU 后的均值和中心二阶矩，无需保存所有 token 的激活。"""

    def __init__(self, layer: nn.Linear):
        width = layer.in_features
        self.mean = layer.weight.new_zeros(width)
        self.scatter = layer.weight.new_zeros((width, width))
        self.count = 0

    def collect(self, layer: nn.Linear, args: tuple[torch.Tensor, ...]) -> None:
        x = args[0].reshape(-1, layer.in_features)
        n = x.size(0)
        avg = x.mean(0)
        centered = x - avg
        self.scatter.addmm_(centered.T, centered)
        total = self.count + n
        delta = avg - self.mean
        self.scatter.addr_(delta, delta, alpha=self.count * n / total)
        self.mean.add_(delta, alpha=n / total)
        self.count = total

    def fit(self, fc2: nn.Linear, width: int, ridge: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 选择输出贡献方差最大的通道。常数项由最后的偏置修正吸收。
        cov = self.scatter.double() / self.count
        w = fc2.weight.double()
        importance = cov.diagonal() * w.square().sum(dim=0)
        order = importance.argsort(descending=True, stable=True)
        keep, drop = order[:width], order[width:]
        # 用保留的通道拟合丢弃通道的输出。正则只约束增量，不衰减原有权重。
        rows = cov.index_select(0, keep)
        lhs = rows.index_select(1, keep)
        rhs = rows.index_select(1, drop) @ w.index_select(1, drop).T
        lhs.diagonal().add_(ridge * lhs.diagonal().mean().clamp_min(1e-12))
        fitted = w.index_select(1, keep) + torch.linalg.solve(lhs, rhs).T
        mean = self.mean.double()
        bias = fc2.bias.double() + w @ mean - fitted @ mean[keep]
        if not (torch.isfinite(fitted).all() and torch.isfinite(bias).all()):
            raise ValueError("前馈层校准产生了非有限权重")
        return keep, fitted.float(), bias.float()


@torch.inference_mode(False)
@torch.no_grad()
def prune(
    teacher: StrongholdActorCritic,
    obs: torch.Tensor,
    *,
    ffn_dim: int | None = None,
    fusion_ffn_dim: int | None = None,
    batch_size: int = 128,
    ridge: float = 1e-4,
) -> StrongholdActorCritic:
    """返回可继续训练的独立 eval 模型。512 维教师默认压至 1024 / 384 内宽。

    obs 是与教师同设备的 FP32 (N, 2119) 训练集观测。校准不需要动作或奖励。
    """
    if not teacher.is_v8 or teacher.training:
        raise ValueError("需要处于 eval 模式的 V8 教师")
    if obs.ndim != 2 or obs.shape[1] != teacher.obs_dim or not obs.shape[0]:
        raise ValueError(f"需要非空的 (N, {teacher.obs_dim}) 校准观测")
    if obs.device != teacher.type_emb.device or obs.dtype != torch.float32 or teacher.type_emb.dtype != torch.float32:
        raise ValueError("教师和校准观测必须位于同一设备，且使用 FP32")
    if batch_size < 1 or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("batch_size 和 ridge 必须为正")
    d = teacher.hidden_dim
    ffn_dim = 2 * d if ffn_dim is None else ffn_dim
    fusion_ffn_dim = 3 * d // 4 if fusion_ffn_dim is None else fusion_ffn_dim
    if not (0 < ffn_dim <= teacher.ffn_dim and 0 < fusion_ffn_dim <= teacher.fusion_ffn_dim):
        raise ValueError("目标前馈内宽必须为正且不能超过教师内宽")

    blocks = {f"layers.{i}": (b, ffn_dim) for i, b in enumerate(teacher.layers)}
    blocks.update({f"fusion_blocks.{i}": (b, fusion_ffn_dim) for i, b in enumerate(teacher.fusion_blocks)})
    moments = {}
    with ExitStack() as stack, torch.autocast(device_type=obs.device.type, enabled=False):
        for name, (block, width) in blocks.items():
            if width < block.fc2.in_features:
                moments[name] = _Moments(block.fc2)
                handle = block.fc2.register_forward_pre_hook(moments[name].collect)
                stack.callback(handle.remove)
        for batch in obs.split(batch_size):
            teacher._encode_trunk(batch)

    state = {k: v for k, v in teacher.state_dict().items() if not k.startswith("aux_head.")}
    for name, stats in moments.items():
        block, width = blocks[name]
        keep, weight, bias = stats.fit(block.fc2, width, ridge)
        state[f"{name}.fc1.weight"] = block.fc1.weight.index_select(0, keep)
        state[f"{name}.fc1.bias"] = block.fc1.bias.index_select(0, keep)
        state[f"{name}.fc2.weight"] = weight
        state[f"{name}.fc2.bias"] = bias

    # 所有参数均来自教师或回归解，跳过大矩阵随机正交初始化。
    with torch.device("meta"):
        student = StrongholdActorCritic(
            obs_dim=teacher.obs_dim, num_actions=teacher.num_actions,
            hidden_dim=d, num_blocks=teacher.num_blocks,
            ffn_dim=ffn_dim, fusion_ffn_dim=fusion_ffn_dim,
            use_hl_gauss_value=teacher.use_hl_gauss_value, hl_num_bins=teacher.hl_num_bins,
            hl_v_min=teacher.hl_v_min, hl_v_max=teacher.hl_v_max,
            use_aux_heads=False, use_simba_norm=teacher.use_simba_norm, use_sdpa=teacher.use_sdpa,
        )
    student.to_empty(device=obs.device)
    student.load_state_dict(state, strict=True)
    return student.eval()
