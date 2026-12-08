"""uof.forecast.decoder —— 区域级潜变量解码器。

把每个区域的生成潜 z1 (d_latent,) 解码回其 bbox 内的体素占用 logits：
  - 共享 MLP（隐式函数式解码）：输入 [z1; 局部归一化坐标的位置编码]，逐体素出 logit；
  - 区域 bbox 外为 -inf；区域间重叠体素取 max（combine 方法）；
  - grid_cfg["mask_by_region"]=True 时用区域局部掩膜把 bbox 内非区域体素也置 -inf。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch import nn

# 位置编码：3 维原始坐标 + 每维 sin/cos 各 pos_enc_freqs 个频率
def _pos_enc_dim(pos_enc_freqs: int) -> int:
    return 3 * (1 + 2 * int(pos_enc_freqs))


class Decoder(nn.Module):
    """区域潜 -> 体素占用 logits。

    forward(z1 (B,d_latent), region_meta, grid_cfg) -> logits (B, X, Y, Z)。
    region_meta["crops"] 与 z1 行一一对应（crops[i] 对应 z1[i]）。
    """

    def __init__(
        self,
        d_latent: int,
        d_hidden: int = 64,
        n_hidden: int = 2,
        pos_enc_freqs: int = 3,
    ):
        """构造解码器。

        Args:
            d_latent: 区域潜变量维度。
            d_hidden: MLP 隐藏层宽度。
            n_hidden: MLP 隐藏层层数。
            pos_enc_freqs: 局部坐标位置编码的频率个数。
        """
        super().__init__()
        self.d_latent = int(d_latent)
        self.pos_enc_freqs = int(pos_enc_freqs)
        self.d_pos = _pos_enc_dim(self.pos_enc_freqs)

        layers: list[nn.Module] = []
        in_dim = self.d_latent + self.d_pos
        for _ in range(int(n_hidden)):
            layers += [nn.Linear(in_dim, int(d_hidden)), nn.SiLU()]
            in_dim = int(d_hidden)
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)  # (d_latent + d_pos,) -> (1,)

    def _pos_enc(self, coords: torch.Tensor) -> torch.Tensor:
        """局部坐标位置编码。

        Args:
            coords: float (N, 3)，归一化到 [-1, 1]。
        Returns:
            float (N, d_pos)。
        """
        freqs = 2 ** torch.arange(
            self.pos_enc_freqs, device=coords.device, dtype=coords.dtype
        )  # (F,)
        scaled = coords.unsqueeze(-1) * freqs * math.pi            # (N, 3, F)
        enc = torch.cat([scaled.sin(), scaled.cos()], dim=-1).flatten(1)  # (N, 6F)
        return torch.cat([coords, enc], dim=-1)                    # (N, 3 + 6F)

    def _decode_region(
        self, z: torch.Tensor, crop: Dict[str, Any], device: torch.device
    ) -> torch.Tensor:
        """把单个区域潜 z (d_latent,) 解码为其 bbox 内逐体素 logits。

        Returns:
            float (sx, sy, sz)。
        """
        sx, sy, sz = int(crop["size"][0]), int(crop["size"][1]), int(crop["size"][2])
        dtype = z.dtype
        # 局部归一化坐标网格 [-1, 1]^3（轴序 0,1,2 = X,Y,Z，与 bbox 切片一致）
        gx = torch.linspace(-1.0, 1.0, sx, device=device, dtype=dtype)[:, None, None]
        gy = torch.linspace(-1.0, 1.0, sy, device=device, dtype=dtype)[None, :, None]
        gz = torch.linspace(-1.0, 1.0, sz, device=device, dtype=dtype)[None, None, :]
        coords = torch.cat(
            [
                gx.expand(sx, sy, sz).reshape(-1, 1),
                gy.expand(sx, sy, sz).reshape(-1, 1),
                gz.expand(sx, sy, sz).reshape(-1, 1),
            ],
            dim=-1,
        )  # (sx*sy*sz, 3)
        pe = self._pos_enc(coords)                                 # (N, d_pos)
        zb = z.unsqueeze(0).expand(coords.shape[0], -1)            # (N, d_latent)
        feat = torch.cat([zb, pe], dim=-1)                         # (N, d_latent + d_pos)
        cell = self.mlp(feat).view(sx, sy, sz)                     # (sx, sy, sz)
        return cell

    def forward(
        self,
        z1: torch.Tensor,
        region_meta: Dict[str, Any],
        grid_cfg: Dict[str, Any],
    ) -> torch.Tensor:
        """把 B 个区域潜解码为 B 张体素 logits（各区域只落在自己 bbox 内）。

        Args:
            z1: float (B, d_latent)，区域级生成潜，行序与 region_meta["crops"] 对齐。
            region_meta: dict，含 "crops": list[dict]（extract_regions 产出）。
            grid_cfg: dict，必须含 "grid_size": (X, Y, Z)（体素网格尺寸）；
                可选 "mask_by_region": bool（默认 False，为 True 时用区域局部掩膜
                把 bbox 内非区域体素置 -inf）。
        Returns:
            logits: float (B, X, Y, Z)；区域 bbox 外为 -inf，
                区域间重叠由 combine() 取 max。
        """
        crops = region_meta["crops"]
        X, Y, Z = grid_cfg["grid_size"]
        B = z1.shape[0]
        if len(crops) != B:
            raise ValueError(
                f"区域数 {len(crops)} 与 z1 行数 {B} 不一致（crops 需与 z1 行对齐）"
            )

        device, dtype = z1.device, z1.dtype
        logits = torch.full((B, X, Y, Z), float("-inf"), device=device, dtype=dtype)
        mask_by_region = bool(grid_cfg.get("mask_by_region", False))

        for b, crop in enumerate(crops):
            cell = self._decode_region(z1[b], crop, device)  # (sx, sy, sz)
            if mask_by_region:
                m = np.asarray(crop["mask_local"], dtype=bool)
                mt = torch.as_tensor(m, device=device)
                cell = torch.where(mt, cell, torch.full_like(cell, float("-inf")))
            sl0, sl1, sl2 = crop["bbox"]
            logits[b, sl0, sl1, sl2] = cell
        return logits

    def combine(self, per_region_logits: torch.Tensor) -> torch.Tensor:
        """区域间重叠取 max，合并为单场景体素 logits。

        Args:
            per_region_logits: float (B, X, Y, Z)，self.forward 的输出。
        Returns:
            float (X, Y, Z)；未被任何区域 bbox 覆盖的体素保持 -inf。
        """
        return per_region_logits.max(dim=0).values