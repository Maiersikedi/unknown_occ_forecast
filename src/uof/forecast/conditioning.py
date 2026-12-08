"""uof.forecast.conditioning —— 条件构造与 FiLM 条件注入。

设计（对应论文核心：感知 vs 运动不确定性解耦）：
  每个区域的生成条件 c 由三类信息拼装：
    [percep_unc_mean, unknown_frac, 占位标量] + motion_feat (L,) + 潜自条件占位 (d_latent,)
  d_cond = 3 + L + d_latent。
  其中 d_latent 段为 v0 占位（全 0，保留位），未来可接入区域潜自条件 / 场景 embedding。

Conditioning 用单层线性把 c 映射为 FiLM 的 (gamma, beta)（逐维仿射），
供上层对 CFM 或解码特征做条件调制。
"""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np
import torch
from torch import nn

# 条件向量前 3 个标量的槽位个数（percep_unc_mean / unknown_frac / 占位）
COND_N_SCALAR = 3


def make_cond(
    percep_unc_mean: float,
    motion_feat: np.ndarray,
    unknown_frac: float,
    d_latent: int = 16,
) -> np.ndarray:
    """构造区域级条件向量 c，形状 (3 + L + d_latent,) = (d_cond,)。

    Args:
        percep_unc_mean: float，区域感知不确定性均值（裁剪到 [0,1]）。
        motion_feat: array (L,)，场景级运动特征（如历史帧差分统计）。
        unknown_frac: float，区域/场景未知占比（裁剪到 [0,1]）。
        d_latent: int，潜变量维度；条件向量末段为 d_latent 个 0（v0 占位，
            预留潜自条件位，d_cond = 3 + L + d_latent）。
    Returns:
        np.float32 (d_cond,)；槽位顺序：
            [unc, frac, 0.0, motion_feat[0:L], 0.*d_latent]。
    """
    motion = np.asarray(motion_feat, dtype=np.float32).reshape(-1)
    L = motion.shape[0]
    scalars = np.asarray(
        [
            float(np.clip(percep_unc_mean, 0.0, 1.0)),
            float(np.clip(unknown_frac, 0.0, 1.0)),
            0.0,  # 占位标量（v0 置 0，保留给未来 horizon / 其他标量条件）
        ],
        dtype=np.float32,
    )
    latent_placeholder = np.zeros(int(d_latent), dtype=np.float32)
    c = np.concatenate([scalars, motion, latent_placeholder])
    assert c.shape == (COND_N_SCALAR + L + int(d_latent),)
    return c


class Conditioning(nn.Module):
    """FiLM 条件注入：c -> (gamma, beta)，逐维仿射 y = gamma * x + beta。

    单区域输入 c (d_cond,) 时输出 (d_latent,)；
    批量输入 c (B, d_cond) 时输出 (B, d_latent)。
    """

    def __init__(self, d_latent: int, d_cond: int):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_cond = int(d_cond)
        self.film = nn.Linear(self.d_cond, 2 * self.d_latent)

    def forward(
        self, c: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """生成 FiLM 参数。

        Args:
            c: float (d_cond,) 或 (B, d_cond)，区域级/批量条件向量。
        Returns:
            gamma: float (d_latent,) 或 (B, d_latent)。
            beta: float (d_latent,) 或 (B, d_latent)。
        """
        out = self.film(c)                      # (..., 2*d_latent)
        gamma = out[..., : self.d_latent]
        beta = out[..., self.d_latent :]
        return gamma, beta