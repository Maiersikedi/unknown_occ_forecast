"""UnknownHead —— 四态未知占据分类头（v0 轻量版）。

职责：把时空特征 feat (C', X, Y, Z) 逐体素分类为四态
（0=free, 1=background, 2=known_thing, 3=unknown_thing，口径见
PROJECT_CONTRACT.md §1，唯一真源），输出 logits (4, X, Y, Z)。

v0 设计：两层 1×1×1 3D 卷积（逐体素 MLP，等价全连接 + 共享权重的空间不变
head），纯 CPU 可跑，无下采样，保证与输入体素网格一一对齐。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class UnknownHead(nn.Module):
    """体素级四态未知占据分类头。

    Args:
        d_feat: 输入特征通道数 C'（TemporalEncoder 的 d_out）。
        n_state: 状态数，默认 4（四态标签口径）。
    """

    def __init__(self, d_feat: int, n_state: int = 4) -> None:
        super().__init__()
        if n_state <= 0:
            raise ValueError(f"n_state 必须为正，got {n_state}")
        self.d_feat = int(d_feat)
        self.n_state = int(n_state)
        # 1x1x1 卷积：逐体素共享权重的 MLP，输入输出网格严格对齐
        self.net = nn.Sequential(
            nn.Conv3d(self.d_feat, 32, kernel_size=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, self.n_state, kernel_size=(1, 1, 1)),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """预测四态分类 logits。

        Args:
            feat: (C', X, Y, Z) float，感知时空特征。

        Returns:
            logits: (n_state, X, Y, Z) float，未归一化 logits（配合 softmax/CE 使用）。
        """
        if feat.dim() != 4:
            raise ValueError(f"feat 应为 4 维 (C',X,Y,Z)，got dim={feat.dim()}")
        if feat.shape[0] != self.d_feat:
            raise ValueError(f"feat 通道数 {feat.shape[0]} 与 d_feat={self.d_feat} 不一致")
        logits = self.net(feat.unsqueeze(0))  # (1, n_state, X, Y, Z)
        return logits.squeeze(0)  # (n_state, X, Y, Z)