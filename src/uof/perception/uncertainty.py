"""PerceptionUncertainty —— 感知不确定性头（v0）。

职责（契约 §4）：forward(feat (C',X,Y,Z)) -> (percep_unc (1,X,Y,Z),
motion_feat (L,))。
- percep_unc ∈ (0,1)（sigmoid 输出），逐体素：预测"未知占据判断可能错多少"。
- 训练目标（train 侧可访问，见 uncertainty_loss）：
      target = |pred_unknown_softprobs - unknown_gt| （逐体素）
      损失 = 加权 MSE，权重含可选的遮挡/距离调制：
          w = (1 + 0.5 * 归一化距离) * (1 + 2 * 不可见标记)
      即：离网格中心越远、越不可见（mask=False）的体素，不确定性监督越看重。
- motion_feat：场景级运动统计向量（v0 简单但非全零）：通道均值 + 通道方差 +
  空间梯度平均幅度 + 激活比例，长度 L = 2*C' + 2。契约允许"从 features 尾部帧
  差分求"的更强实现留作后续版本（forward 签名只给单帧 feat，差分需历史缓存）。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# 四态标签口径（PROJECT_CONTRACT.md §1）：3 = unknown_thing
UNKNOWN_CLASS_IDX = 3


class PerceptionUncertainty(nn.Module):
    """感知不确定性预测头 + 其训练损失接口。

    Args:
        d_feat: 输入特征通道数 C'。
    """

    def __init__(self, d_feat: int) -> None:
        super().__init__()
        if d_feat <= 0:
            raise ValueError(f"d_feat 必须为正，got {d_feat}")
        self.d_feat = int(d_feat)
        # 逐体素不确定性头：1x1x1 卷积 -> sigmoid
        self.percep_head = nn.Conv3d(self.d_feat, 1, kernel_size=(1, 1, 1))

    # ------------------------------------------------------------------ #
    # 前向
    # ------------------------------------------------------------------ #
    def forward(
        self, feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算感知不确定性与场景级运动统计向量。

        Args:
            feat: (C', X, Y, Z) float。

        Returns:
            percep_unc: (1, X, Y, Z) float，∈(0,1)，逐体素感知不确定性。
            motion_feat: (L,) float，L = 2*C' + 2，场景级运动统计向量。
        """
        if feat.dim() != 4 or feat.shape[0] != self.d_feat:
            raise ValueError(
                f"feat 应为 (C',X,Y,Z)，且 C'={self.d_feat}，got shape={tuple(feat.shape)}"
            )
        percep_unc = torch.sigmoid(self.percep_head(feat.unsqueeze(0)))  # (1,1,X,Y,Z)
        percep_unc = percep_unc.squeeze(0)  # (1, X, Y, Z)
        motion_feat = self._motion_stats(feat)
        return percep_unc, motion_feat

    def _motion_stats(self, feat: torch.Tensor) -> torch.Tensor:
        """从单帧特征中提取简单但非全零的场景级统计向量（长度 L=2*C'+2）。

        组成：[通道均值 (C',), 通道方差 (C',), 空间梯度平均幅度 (1,), 非零激活比例 (1,)]。
        """
        # 通道均值/方差：反应场景整体"能量"与同质性
        mean = feat.mean(dim=(1, 2, 3))  # (C',)
        var = feat.var(dim=(1, 2, 3), unbiased=False)  # (C',)
        # 空间梯度平均幅度：近似场景中特征变化强度（运动物体边界处的代理信号）
        gx = feat[..., 1:, :, :] - feat[..., :-1, :, :]
        gy = feat[..., :, 1:, :] - feat[..., :, :-1, :]
        gz = feat[..., :, :, 1:] - feat[..., :, :, :-1]
        grad_mean = (gx.abs().mean() + gy.abs().mean() + gz.abs().mean()) / 3.0
        # 非零激活比例：场景稀疏度代理
        frac_active = (feat.abs() > 1e-6).float().mean()
        return torch.cat(
            [mean, var, grad_mean.reshape(1), frac_active.reshape(1)]
        )  # (2*C'+2,)

    # ------------------------------------------------------------------ #
    # 训练目标：感知不确定性回归
    # ------------------------------------------------------------------ #
    def uncertainty_loss(
        self,
        feat: torch.Tensor,
        pred_logits: torch.Tensor,
        unknown_gt: torch.Tensor,
        mask: torch.Tensor,
        mode: str = "mse",
        tau: float = 0.1,
    ) -> torch.Tensor:
        """感知不确定性回归损失（可微，train 侧直接调用）。

        Args:
            feat: (C', X, Y, Z) float，感知特征。
            pred_logits: (4, X, Y, Z) float，UnknownHead 输出的四态 logits。
            unknown_gt: (X, Y, Z) bool，未知占据 GT。
            mask: (X, Y, Z) bool，评测可见性掩膜。
            mode: "mse"（v0 基线：|误差| 的加权重回归）或 "bce"（修复：类平衡
                二分类——预测"该体素是否会判错"，错误体素稀有但权重补偿）。
                G2 负结果根因：MSE 目标 |p_unk − gt| 随模型收敛趋于 0，不确定性
                头被压成常数 0（unc 0.126→0.0014，分箱无信息）；BCE 以稀有
                正样本 + 类平衡权重驱动，保持值域区分度。
            tau: mode="bce" 时判定"判错"的概率差阈值。

        Returns:
            loss: 0 维标量 tensor。
        """
        percep_unc, _ = self.forward(feat)  # (1, X, Y, Z)
        X, Y, Z = feat.shape[1:]
        if pred_logits.shape != (4, X, Y, Z):
            raise ValueError(
                f"pred_logits 形状 {tuple(pred_logits.shape)} 与 (4,{X},{Y},{Z}) 不一致"
            )
        if unknown_gt.shape != (X, Y, Z) or mask.shape != (X, Y, Z):
            raise ValueError("unknown_gt/mask 形状必须为 (X,Y,Z) 且与 feat 对齐")

        # 未知类（下标 3，见 UNKNOWN_CLASS_IDX）的软概率
        prob = torch.softmax(pred_logits.float(), dim=0)
        pred_unknown = prob[UNKNOWN_CLASS_IDX]  # (X, Y, Z)
        target = (pred_unknown - unknown_gt.float()).abs()  # (X, Y, Z)

        # 遮挡/距离调制权重
        w = self._modulation_weight(X, Y, Z, mask, device=feat.device)
        if mode == "bce":
            # 修复（G2 负结果）：目标二值化 + 类平衡 BCE——不确定性 = 「该体素
            # 是否会判错」的概率。错误体素稀疏，用 neg/pos 比补偿权重（上限 50）。
            unc = percep_unc.squeeze(0).clamp(1e-6, 1.0 - 1e-6)  # (X,Y,Z)
            pos = (target > float(tau)).float()
            n_pos = pos.sum()
            n_neg = float(pos.numel()) - n_pos
            pos_w = ((n_neg + 1.0) / (n_pos + 1.0)).clamp(max=50.0)
            bce = -(pos_w * pos * torch.log(unc)
                    + (1.0 - pos) * torch.log(1.0 - unc))
            return (bce * w).sum() / (w.sum() + 1e-6)
        err = (percep_unc.squeeze(0) - target) ** 2  # (X, Y, Z)
        return (err * w).sum() / (w.sum() + 1e-6)

    def region_risk_loss(
        self,
        feat: torch.Tensor,
        prob_grid: torch.Tensor,
        gt_fut: np.ndarray,
        crops: list,
    ) -> torch.Tensor:
        """G2 修复：区域级风险监督（把不确定性监督目标换成未来预测误差）。

        原 MSE 目标 |p_unk − unknown_gt| 是当前帧感知误差的代理，模型收敛后
        目标趋 0，区域级 Spearman = −0.23（学成显著性而非风险）。这里改为：
          对每个区域 r:
            u_r = mean(percep_unc over 该区域 voxels)   [有梯度]
            t_r = mean(|prob_grid_r − future_unknown_gt_r|)  [detached 软标签]
            loss_r = (u_r − t_r)^2
          loss = mean_r loss_r
        prob_grid: (R, X, Y, Z) 的 future 预测概率（torch.sigmoid(logits_k)）。
        """
        percep_unc, _ = self.forward(feat)  # (1,X,Y,Z)
        u = percep_unc[0]
        device = u.device
        losses = []
        for i, crop in enumerate(crops):
            m_np = np.asarray(crop["mask_local"], dtype=bool)
            m = torch.as_tensor(m_np, device=device)
            bbox = crop["bbox"]
            u_r = u[bbox][m].mean()
            pv = prob_grid[i][bbox][m].detach().float()
            gv = torch.as_tensor(
                np.asarray(gt_fut)[bbox][m_np], device=device, dtype=torch.float32
            )
            t_r = (pv - gv).abs().mean()
            losses.append((u_r - t_r) ** 2)
        if not losses:
            return u.sum() * 0.0
        return torch.stack(losses).mean()

    def _modulation_weight(
        self, X: int, Y: int, Z: int, mask: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """权重 = (1 + 0.5*归一化距离) * (1 + 2*不可见标记)，形状 (X,Y,Z)。"""
        # 归一化体素坐标，网格中心为 0，边缘为 ±1
        def axis(n: int) -> torch.Tensor:
            denom = max((n - 1) / 2.0, 1.0)
            return (torch.arange(n, dtype=torch.float32, device=device) - (n - 1) / 2.0) / denom

        xs, ys, zs = axis(X), axis(Y), axis(Z)
        # (X,1,1)+(1,Y,1)+(1,1,Z) -> (X,Y,Z)
        d2 = (
            xs[:, None, None] ** 2
            + ys[None, :, None] ** 2
            + zs[None, None, :] ** 2
        )
        dist = torch.sqrt(d2).clamp(max=1.0)  # [0,1]
        invisible = (1.0 - mask.float()).to(device)
        return (1.0 + 0.5 * dist) * (1.0 + 2.0 * invisible)