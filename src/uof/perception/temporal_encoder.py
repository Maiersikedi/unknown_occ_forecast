"""TemporalEncoder —— 多帧体素特征的时序编码器（v0 轻量版）。

职责：把 (T, C, X, Y, Z) 历史帧特征编码为单帧时空特征 (C', X, Y, Z)，
供 UnknownHead / PerceptionUncertainty 使用。v0 设计：逐帧共享权重的
3D 空间卷积（时间核=1，把 T 当作 batch 维度）+ 沿时间轴的可学习加权聚合
（softmax 权重，等价 Conv3D 时间核 T_in×1×1 的加权和），参数量约 6.4k
（远小于 2M 上限），纯 CPU 可跑。

与契约 §4 一致性：
    TemporalEncoder(d_in, d_out, T_in).forward(
        x (T,C,X,Y,Z) float, mask (X,Y,Z) bool) -> feat (C',X,Y,Z)
- 对任意 T >= T_in 生效：只取最后 T_in 帧（T < T_in 时抛 ValueError，属契约外用法）。
- mask 用法：编码前把不可见体素清零，编码后再按 mask 掩一次（保证不可见区输出为 0）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalEncoder(nn.Module):
    """多帧 -> 单帧的时空特征编码器。

    Args:
        d_in: 输入每帧通道数 C。
        d_out: 输出通道数 C'。
        T_in: 聚合的历史帧数。
    """

    def __init__(self, d_in: int, d_out: int, T_in: int) -> None:
        super().__init__()
        if d_in <= 0 or d_out <= 0 or T_in <= 0:
            raise ValueError(f"d_in/d_out/T_in 必须为正，got ({d_in}, {d_out}, {T_in})")
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.T_in = int(T_in)

        # 逐帧空间特征：时间核=1，同一组权重作用于每一帧（T 当作 batch 维度）
        self.spatial = nn.Sequential(
            nn.Conv3d(self.d_in, 32, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, self.d_out, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.ReLU(inplace=True),
        )
        # 沿时间的可学习加权聚合：softmax(T_in 个权重) 对帧做加权和，
        # 与 Conv3D 时间核 T_in×1×1 (bias=False) 数学等价，规避轴布局歧义。
        self.time_weights = nn.Parameter(torch.zeros(self.T_in))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """编码历史特征。

        Args:
            x: (T, C, X, Y, Z) float，历史帧特征序列。
            mask: (X, Y, Z) bool，评测可见性掩膜（False 的体素视为不可见）。

        Returns:
            feat: (C', X, Y, Z) float。
        """
        T, C, X, Y, Z = x.shape
        if C != self.d_in:
            raise ValueError(f"输入通道数 {C} 与 d_in={self.d_in} 不一致")
        if mask.shape != (X, Y, Z):
            raise ValueError(f"mask 形状 {tuple(mask.shape)} 与网格 {(X, Y, Z)} 不一致")

        if T < self.T_in:
            raise ValueError(
                f"契约要求 T >= T_in，got T={T} < T_in={self.T_in}；"
                "本实现只支持取最后 T_in 帧"
            )
        # 只取最后 T_in 帧（新帧在序列尾部，符合"未来预测用最新上下文"）
        x = x[-self.T_in:]  # (T_in, C, X, Y, Z)

        m5 = mask.to(x.dtype)[None, None]  # (1,1,X,Y,Z) 用于输入掩膜
        x = x * m5

        feat = self.spatial(x)  # (T_in, C', X, Y, Z)
        # 沿时间聚合：softmax 权重 -> 加权和（einsum 'tcxyz,t->cxyz'）
        w = torch.softmax(self.time_weights[: feat.shape[0]], dim=0)  # (T_in,)
        out = torch.einsum("tcxyz,t->cxyz", feat, w)  # (C', X, Y, Z)
        # 不可见体素输出强制为 0（卷积 bias 可能在掩膜外产生非零响应）。
        # 注意用 4D 掩膜 (1,X,Y,Z)，避免与 (C',X,Y,Z) 广播出多余轴。
        out = out * mask.to(out.dtype)[None]
        return out