"""uof.forecast.sampler —— 流匹配 ODE 采样。

euler_sample：前向欧拉积分 dz/ds = v_theta(z, s, c)，s 从 0 走到 1。
sample_topk：从噪声先验 z0_dist 独立采样 k 个起点，各跑一条流得到 k 个
生成样本（多样性采样，供评测 coverage/diversity 使用）。

uniform_z0：有界噪声先验起点 z0 ~ U(-1,1)^d（S1 配方 1 配套）。RegionEncoder
z1_norm=True 时训练端 z0 取 U(-1,1)（train/losses.py）；评测端若沿用 N(0,1)
(gaussian) 先验会造成分布错配，启用 z1_norm 的训练/评测应改用本函数
（cli/eval.py 的 z0 = torch.randn(...) 与 sample_topk(z0_dist=None) 即为待改点）。
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import torch


def uniform_z0(shape, device=None, dtype=torch.float32):
    """有界噪声先验起点 z0 ~ U(-1,1)^d（§C3 配方 1 配套，评测端用）。

    Args:
        shape: 输出形状，如 (B, d_latent)。
        device: torch device（None 留默认）。
        dtype: torch dtype（默认 float32，与模型参数一致）。

    Returns:
        float 张量，每个元素独立均匀采样自 [-1, 1)。
    """
    z = torch.rand(*shape, dtype=dtype) * 2.0 - 1.0
    return z.to(device) if device is not None else z


def euler_sample(
    vnet: Any,
    z0: torch.Tensor,
    c: torch.Tensor,
    n_steps: int = 8,
) -> torch.Tensor:
    """前向欧拉积分速度场，从 z0 生成 z1。

    Args:
        vnet: 提供 velocity(z (B,d_latent), s (B,1), c (B,d_cond)) -> (B,d_latent)
            的网络（如 CFMNet）。
        z0: float (d_latent,) 或 (B, d_latent)，噪声先验采样起点。
        c: float (d_cond,) 或 (B, d_cond)，条件（1-D 时广播到 B）。
        n_steps: int，欧拉步数（默认 8，与 smoke.yaml flow_steps 一致）。
    Returns:
        与 z0 同形状的生成结果 z1 ≈ 流终点。
    """
    squeeze = z0.ndim == 1
    z = z0.unsqueeze(0) if squeeze else z0                # (B, d_latent)
    B = z.shape[0]
    if c.ndim == 1:
        c_b = c.unsqueeze(0).expand(B, -1)
    else:
        c_b = c

    dt = 1.0 / n_steps
    for i in range(n_steps):
        s = torch.full((B, 1), i * dt, device=z.device, dtype=z.dtype)
        z = z + dt * vnet.velocity(z, s, c_b)
    return z[0] if squeeze else z


def sample_topk(
    vnet: Any,
    z0_dist: Optional[Union[Callable, torch.distributions.Distribution]] = None,
    c: Optional[torch.Tensor] = None,
    k: int = 8,
    n_steps: int = 8,
) -> torch.Tensor:
    """从噪声先验采样 k 个起点，生成 k 个多样性样本。

    Args:
        vnet: 同 euler_sample（需有 d_latent / d_cond 属性）。
        z0_dist: 噪声先验。None -> 标准正态 randn；callable((k,d)) -> 起点；
            或 torch.distributions.Distribution（.sample((k,))）。
        c: float (d_cond,) 或 (k, d_cond)，条件；None -> 全 0 条件。
        k: int，样本数。
        n_steps: int，欧拉步数。
    Returns:
        z1: float (k, d_latent)，k 个生成样本。
    """
    d_latent = int(vnet.d_latent)
    d_cond = int(vnet.d_cond)
    k = int(k)

    if z0_dist is None:
        z0 = torch.randn(k, d_latent)
    elif callable(z0_dist):
        z0 = torch.as_tensor(z0_dist((k, d_latent)), dtype=torch.float32)
    else:
        z0 = z0_dist.sample((k,))                          # 已是 (k, d_latent)

    device = next(vnet.parameters()).device
    dtype = torch.float32
    try:
        dtype = next(vnet.parameters()).dtype
    except StopIteration:
        pass
    z0 = z0.to(device=device, dtype=dtype)

    if c is None:
        c_b = torch.zeros(k, d_cond, device=device, dtype=dtype)
    elif c.ndim == 1:
        c_b = c.unsqueeze(0).expand(k, -1)
    else:
        c_b = c
    return euler_sample(vnet, z0, c_b, n_steps=n_steps)