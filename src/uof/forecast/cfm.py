"""uof.forecast.cfm —— 条件流匹配网络（Conditional Flow Matching, CFM）。

训练目标（条件最优输运路径）：
    采样 s ~ U(0,1)，z_s = (1-s) z0 + s z1，v_target = z1 - z0，
    L = MSE(v_theta(z_s, s, c), v_target)。
推理：从 z0 ~ 先验出发，沿学到的速度场做 ODE 积分（见 sampler.py）。
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


class CFMNet(nn.Module):
    """条件流匹配网络：velocity(z, s, c) -> 速度场；loss_ot(z0, z1, c) -> 标量损失。

    网络为 MLP（SiLU，>= 3 层）：输入 [z; s; c]，输出与 z 同维的速度。
    """

    def __init__(self, d_latent: int, d_cond: int, d_hidden: int = 128, n_hidden: int = 3):
        """构造 CFM 网络。

        Args:
            d_latent: 潜变量维度（z / 输出速度维度）。
            d_cond: 条件向量维度（c）。
            d_hidden: 隐藏层宽度。
            n_hidden: 隐藏层层数（>= 3 保证整体 MLP >= 4 层，含输入/输出层）。
        """
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_cond = int(d_cond)
        self.d_hidden = int(d_hidden)
        self.n_hidden = max(3, int(n_hidden))

        layers: list[nn.Module] = []
        in_dim = self.d_latent + 1 + self.d_cond  # z + s + c
        for _ in range(self.n_hidden):
            layers += [nn.Linear(in_dim, self.d_hidden), nn.SiLU()]
            in_dim = self.d_hidden
        layers.append(nn.Linear(self.d_hidden, self.d_latent))
        self.mlp = nn.Sequential(*layers)

    def velocity(
        self, z: torch.Tensor, s: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        """计算 (z, s, c) 处的速度场。

        Args:
            z: float (B, d_latent)，当前时刻在潜空间的位置。
            s: float (B, 1)，流时间参数（0~1）；也接受 (B,) 自动补尾维。
            c: float (B, d_cond)，条件；也接受 (d_cond,) 自动广播。
        Returns:
            v: float (B, d_latent)。
        """
        if c.ndim == 1:
            c = c.unsqueeze(0).expand(z.shape[0], -1)
        if s.ndim == 1:
            s = s.unsqueeze(-1)  # (B,) -> (B, 1)
        x = torch.cat([z, s, c], dim=-1)  # (B, d_latent + 1 + d_cond)
        return self.mlp(x)

    def loss_ot(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        c: torch.Tensor,
        s: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """条件最优输运路径的流匹配损失（MSE）。

        Args:
            z0: float (B, d_latent)，起点（噪声先验采样）。
            z1: float (B, d_latent)，终点（区域级未来潜变量真值）。
            c: float (B, d_cond)，条件。
            s: 可选 float (B, 1) 时间参数；None 时内部采样 s ~ U(0,1)。
        Returns:
            标量损失。z_s = (1-s) z0 + s z1，v_target = z1 - z0，L = MSE(v_pred, v_target)。
        """
        B = z0.shape[0]
        if s is None:
            s = torch.rand(B, 1, device=z0.device, dtype=z0.dtype)
        z_s = (1.0 - s) * z0 + s * z1                    # (B, d_latent)
        v_pred = self.velocity(z_s, s, c)                # (B, d_latent)
        v_target = z1 - z0                                # (B, d_latent)
        return F.mse_loss(v_pred, v_target)