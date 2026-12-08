# -*- coding: utf-8 -*-
"""unc 通道修复测试：bce 模式（类平衡、值域、无塌缩）。"""
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uof.perception.uncertainty import PerceptionUncertainty  # noqa: E402


def _feat(seed=0, ch=4, g=(8, 8, 4)):
    torch.manual_seed(seed)
    return torch.randn(ch, *g)


def _logits(g=(8, 8, 4), scale=1.0):
    torch.manual_seed(1)
    return torch.randn(4, *g) * scale


def test_bce_mode_runs_and_positive():
    u = PerceptionUncertainty(d_feat=4)
    g = (8, 8, 4)
    feat = _feat()
    logits = _logits(g, scale=2.0)
    gt = torch.zeros(g, dtype=torch.bool)
    gt[:, :, :2] = True
    mask = torch.ones(g, dtype=torch.bool)
    mse = u.uncertainty_loss(feat, logits, gt, mask, mode="mse")
    bce = u.uncertainty_loss(feat, logits, gt, mask, mode="bce", tau=0.1)
    assert torch.isfinite(mse) and torch.isfinite(bce)
    assert float(bce) > 0


def test_bce_gradient_flows_and_unc_not_collapsed():
    """bce 模式下梯度可回传，且 unc 输出不恒为常数（存在区分度）。"""
    u = PerceptionUncertainty(d_feat=4)
    g = (8, 8, 4)
    feat = _feat(3)
    logits = _logits(g, scale=3.0)
    gt = torch.zeros(g, dtype=torch.bool)
    gt[2:5, 2:5, :2] = True
    mask = torch.ones(g, dtype=torch.bool)
    loss = u.uncertainty_loss(feat, logits, gt, mask, mode="bce", tau=0.05)
    loss.backward()
    grad = u.percep_head.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad.abs().sum() > 0
    unc, _ = u.forward(feat)
    assert float(unc.std()) > 1e-6          # 值域有区分度（非常数）


def test_mse_mode_default_unchanged():
    u = PerceptionUncertainty(d_feat=4)
    g = (8, 8, 4)
    feat = _feat(5)
    logits = _logits(g)
    gt = torch.zeros(g, dtype=torch.bool)
    mask = torch.ones(g, dtype=torch.bool)
    a = u.uncertainty_loss(feat, logits, gt, mask)
    b = u.uncertainty_loss(feat, logits, gt, mask, mode="mse")
    assert torch.allclose(a, b)


def test_bce_pos_weight_bounded():
    """错误体素极稀有（0 个）时 pos_weight 有上限，损失有限。"""
    u = PerceptionUncertainty(d_feat=4)
    g = (8, 8, 4)
    feat = _feat(7)
    logits = _logits(g, scale=10.0)   # 极自信 → 目标全 0？
    gt = torch.zeros(g, dtype=torch.bool)
    mask = torch.ones(g, dtype=torch.bool)
    loss = u.uncertainty_loss(feat, logits, gt, mask, mode="bce", tau=1.0)
    assert torch.isfinite(loss)