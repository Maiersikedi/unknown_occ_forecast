"""uof.forecast.encoder —— 区域级未来占据编码器（RegionEncoder，v0）。

职责（UOF CFM 训练链路，集成代理新增模块）：
把每个区域 bbox 内的未来占据真值（future_unknown_gt[k] 按 crops bbox 切片，
与 mask_local 求交）压缩为固定维潜变量 z1 (B, d_latent)，作为条件流匹配
（CFM）的终点真值（"未来占据的压缩表示"）。

v0 设计：
  - 输入：crops（extract_regions 产出，含 bbox/size/mask_local）+ 占据网格
    （bool (X,Y,Z)，如 future_unknown_gt[k]）。
  - 逐区域：bbox 切片 ∩ mask_local → 自适应最大池化（AdaptiveMaxPool3d）到
    固定 out_size³=64 维 → flatten → MLP → z (d_latent,)。
  - 输出 (B, d_latent)，行序与 crops 对齐；小区域（bbox 尺寸 < out_size）
    池化仍合法（输出格取区域内最大值）。
  - 当前时刻未知占据网格亦可编码（同接口，v0 只用于未来侧监督，接口预留）。
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
from torch import nn


class RegionEncoder(nn.Module):
    """区域级占据体素网格 -> 固定维潜变量 z1（CFM 目标端）。

    Args:
        d_latent: 潜变量维度（输出 z1 的维度，须与 CFMNet/Decoder 对齐）。
        out_size: 自适应池化后的边长（默认 4，得到 out_size³=64 维）。
        d_hidden: MLP 隐藏层宽度。
        n_hidden: MLP 隐藏层层数。
        z1_norm: 是否对输出 z1 逐维 tanh 归一化到 (-1,1)^d（默认 False = v0
            基线不归一化）。True 时 CFM 回归目标有界（设计文档 §C3 配方 1，
            修复 v0 探针的 fm 损失爆炸），训练端 z0 同步取 U(-1,1)
            （见 train/losses.py；评测端采样先验见 forecast/sampler.py）。
    """

    def __init__(
        self,
        d_latent: int,
        out_size: int = 4,
        d_hidden: int = 64,
        n_hidden: int = 2,
        z1_norm: bool = False,
    ) -> None:
        super().__init__()
        if d_latent <= 0 or out_size <= 0:
            raise ValueError(f"d_latent/out_size 必须为正，got ({d_latent}, {out_size})")
        self.d_latent = int(d_latent)
        self.out_size = int(out_size)
        self.z1_norm = bool(z1_norm)
        self.pool = nn.AdaptiveMaxPool3d(self.out_size)

        in_dim = int(out_size) ** 3
        layers: list[nn.Module] = []
        for _ in range(int(n_hidden)):
            layers += [nn.Linear(in_dim, int(d_hidden)), nn.SiLU()]
            in_dim = int(d_hidden)
        layers.append(nn.Linear(in_dim, self.d_latent))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        crops: List[Dict[str, Any]],
        occupancy: np.ndarray,
    ) -> torch.Tensor:
        """把每个区域 bbox 内的占据体素压缩为潜变量。

        Args:
            crops: list[dict]，extract_regions 产出；每项含 keys
                "bbox"（3 个 slice，轴序 X,Y,Z）/ "size" / "mask_local"。
            occupancy: bool (X,Y,Z) 占据网格（如 future_unknown_gt[k]、
                当前 unknown_gt）；与单个场景网格对齐。

        Returns:
            z1: float (B, d_latent)，行序与 crops 对齐；requires_grad=True
                （端到端可训练）。crops 为空时返回 (0, d_latent) 空张量。
                z1_norm=True 时输出 tanh(z1) ∈ (-1,1)^d（有界）；False 时
                为原始 MLP 输出（v0 基线，值域不定）。
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        zs = []
        for crop in crops:
            m = np.asarray(crop["mask_local"], dtype=bool)  # (sx,sy,sz)
            local = np.asarray(occupancy[crop["bbox"]], dtype=bool) & m
            x = torch.as_tensor(
                np.asarray(local, dtype=np.float32), device=device, dtype=dtype
            )  # (sx,sy,sz)
            pooled = self.pool(x[None, None]).reshape(-1)  # (out_size³,)
            zs.append(self.mlp(pooled))  # (d_latent,)
        if not zs:
            return torch.empty(0, self.d_latent, device=device, dtype=dtype)
        z1 = torch.stack(zs)  # (B, d_latent)
        if self.z1_norm:
            # 逐维 tanh：hard bound (-1,1)、保幅值结构、处处可微；配合 losses 里
            # z0 ~ U(-1,1)，CFM 回归目标 v_target = z1 - z0 ∈ (-2,2) 有界（§C3 配方 1）。
            z1 = torch.tanh(z1)
        return z1