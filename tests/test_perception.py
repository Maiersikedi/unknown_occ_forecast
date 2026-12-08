"""感知层（perception）模块测试 —— 自包含，不依赖任何其他子代理模块。

覆盖：
1. 形状断言（TemporalEncoder / UnknownHead / PerceptionUncertainty / PromptBank）；
2. 前向检查（有限值、percep_unc∈(0,1)、mask 生效、任意 T>=T_in、参数<2M、
   时序敏感性：只用最后 T_in 帧）；
3. uncertainty_loss 收敛性小实验（1 步梯度下降即可微且严格下降）。

运行：cd 项目根 && .venv/bin/python -m pytest tests/test_perception.py -q
torch 未安装时本文件整体跳过，不报错。
"""

import pathlib
import sys

# 让 "import uof.perception" 在未安装包（无 pyproject/site-packages）时也能解析
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from uof.perception import (
    PerceptionUncertainty,
    PromptBank,
    TemporalEncoder,
    UnknownHead,
)

X, Y, Z = 8, 8, 4  # 冒烟网格（比 configs/smoke.yaml 的 32x32x8 更小，速度快）
C, D_OUT, T_IN = 6, 16, 4


def _full_mask(value=True):
    return torch.full((X, Y, Z), value, dtype=torch.bool)


# --------------------------------------------------------------------------- #
# 1) 形状断言
# --------------------------------------------------------------------------- #
def test_temporal_encoder_shape():
    enc = TemporalEncoder(d_in=C, d_out=D_OUT, T_in=T_IN)
    x = torch.randn(T_IN, C, X, Y, Z)
    feat = enc(x, _full_mask())
    assert feat.shape == (D_OUT, X, Y, Z)
    assert enc.d_in == C and enc.d_out == D_OUT and enc.T_in == T_IN


def test_unknown_head_shape():
    head = UnknownHead(d_feat=D_OUT, n_state=4)
    feat = torch.randn(D_OUT, X, Y, Z)
    logits = head(feat)
    assert logits.shape == (4, X, Y, Z)


def test_uncertainty_shapes():
    unc = PerceptionUncertainty(d_feat=D_OUT)
    feat = torch.randn(D_OUT, X, Y, Z)
    percep_unc, motion_feat = unc(feat)
    assert percep_unc.shape == (1, X, Y, Z)
    assert motion_feat.ndim == 1
    assert motion_feat.numel() == 2 * D_OUT + 2  # L = 2*C' + 2


def test_prompt_bank_shape_and_trainable():
    pb = PromptBank(n_prompts=5, D=64)
    emb = pb()
    assert emb.shape == (5, 64)
    assert emb.requires_grad
    assert pb.group_names == ("known", "unknown", "obstacle", "risk", "free")
    # 五组之间可区分（随机初始化几乎必然互不相同）
    assert emb.unique(dim=0).shape[0] == 5
    # 固定种子可复现
    pb2 = PromptBank(n_prompts=5, D=64, seed=0)
    assert torch.allclose(pb(), pb2())


# --------------------------------------------------------------------------- #
# 2) 前向检查
# --------------------------------------------------------------------------- #
def test_forward_values_finite_and_range():
    enc = TemporalEncoder(C, D_OUT, T_IN)
    head = UnknownHead(D_OUT)
    unc = PerceptionUncertainty(D_OUT)
    x = torch.randn(T_IN + 1, C, X, Y, Z)  # T > T_in
    feat = enc(x, _full_mask())
    assert torch.isfinite(feat).all()

    logits = head(feat)
    assert torch.isfinite(logits).all()

    percep_unc, motion_feat = unc(feat)
    assert ((percep_unc > 0.0) & (percep_unc < 1.0)).all()
    assert torch.isfinite(motion_feat).all()
    assert motion_feat.abs().sum() > 0.0  # 非全零（v0 简单统计但不退化）


def test_encoder_mask_zeros_invisible():
    enc = TemporalEncoder(C, D_OUT, T_IN)
    x = torch.randn(T_IN, C, X, Y, Z)
    feat = enc(x, torch.zeros((X, Y, Z), dtype=torch.bool))
    assert torch.all(feat == 0.0)


def test_encoder_parameter_budget():
    enc = TemporalEncoder(C, D_OUT, T_IN)
    n_params = sum(p.numel() for p in enc.parameters())
    assert n_params < 2_000_000  # 契约上限 2M


def test_encoder_uses_only_last_T_in_frames():
    enc = TemporalEncoder(C, D_OUT, T_IN)
    T_long = T_IN + 3
    mask = _full_mask()
    x = torch.randn(T_long, C, X, Y, Z)

    base = enc(x, mask)
    # 改动第 0 帧（远离尾部）不影响输出
    x_early = x.clone()
    x_early[0] = x_early[0] + 100.0
    assert torch.equal(base, enc(x_early, mask))
    # 改动最后一帧必然影响输出
    x_last = x.clone()
    x_last[-1] = x_last[-1] + 100.0
    assert not torch.allclose(base, enc(x_last, mask))


# --------------------------------------------------------------------------- #
# 3) uncertainty_loss 收敛性小实验（1 步梯度下降可微）
# --------------------------------------------------------------------------- #
def test_uncertainty_loss_differentiable_and_one_step_converges():
    unc = PerceptionUncertainty(d_feat=D_OUT)
    # 初始化感知头输出为 sigmoid(0)=0.5：把权重/bias 清零
    for m in unc.modules():
        if isinstance(m, nn.Conv3d):
            m.weight.data.zero_()
            m.bias.data.zero_()

    # feat 全 0（带 requires_grad 验证梯度流），pred_logits 全 0 -> softmax 每类 0.25
    # -> 未知类(3) 概率 0.25；unknown_gt 全 False -> 逐体素目标 t=0.25
    feat = torch.zeros(D_OUT, X, Y, Z, requires_grad=True)
    pred_logits = torch.zeros((4, X, Y, Z))
    unknown_gt = torch.zeros((X, Y, Z), dtype=torch.bool)
    mask = _full_mask()

    loss_before = unc.uncertainty_loss(feat, pred_logits, unknown_gt, mask)
    assert loss_before.ndim == 0 and torch.isfinite(loss_before)

    opt = torch.optim.SGD([{"params": list(unc.parameters())}], lr=0.5)
    opt.zero_grad()
    loss_before.backward()  # 可微：无异常即通过
    assert unc.percep_head.bias.grad is not None
    assert torch.isfinite(unc.percep_head.bias.grad).all()
    opt.step()

    loss_after = unc.uncertainty_loss(feat, pred_logits, unknown_gt, mask).detach()
    assert loss_after < loss_before  # 1 步严格下降（收敛性冒烟）