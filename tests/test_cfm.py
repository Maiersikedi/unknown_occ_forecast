"""uof.forecast 预测层自包含单测（契约 §4 forecast/* 对应部分）。

覆盖：区域提取（连通域/过滤/统计）、FiLM 条件构造与维度、
CFM loss 下降（极小规模百步）、euler 采样形状、decoder 稀疏性
（bbox 外 -inf / 重叠取 max / 可选区域掩膜）、sample_topk 多样性。
"""

import sys
from pathlib import Path

# 自包含：保证从任意 cwd 运行 pytest 时 src 可导入
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from uof.forecast import (
    CFMNet,
    Conditioning,
    Decoder,
    euler_sample,
    extract_regions,
    make_cond,
    sample_topk,
)
from uof.io import cc


# ---------------------------------------------------------------------------
# 区域提取（依赖 io.cc，numpy-only 路径）
# ---------------------------------------------------------------------------
def test_label_components_26_neighborhood():
    """26 邻域：对角相邻体素为同一分量；距离 4 的孤立体素为不同分量。"""
    m = np.zeros((3, 3, 3), dtype=bool)
    m[0, 0, 0] = True
    m[1, 1, 1] = True   # 与 (0,0,0) 对角相邻（Δ=(1,1,1)）→ 6 邻域不连通、26 邻域连通
    m[2, 2, 2] = True   # 与 (1,1,1) 对角相邻
    ids = cc.label_components(m)
    assert ids.ndim == 3 and ids.dtype == np.int64
    assert ids[0, 0, 0] == ids[2, 2, 2] != 0
    assert len(np.unique(ids[m])) == 1  # 三个体素同一分量

    m2 = np.zeros((5, 1, 1), dtype=bool)
    m2[0, 0, 0] = True
    m2[4, 0, 0] = True  # 距离 4 > 1 → 两个独立分量
    ids2 = cc.label_components(m2)
    assert len(np.unique(ids2[m2])) == 2
    assert ids2[0, 0, 0] != ids2[4, 0, 0]


def test_extract_regions_basic():
    """区域提取：连通域聚类 / 小区域过滤 / 统计字段。"""
    X, Y, Z = 4, 4, 4
    prob = np.zeros((X, Y, Z), dtype=np.float32)
    # 区域 A：z=0 平面 2x2=4 体素；区域 B：z=3 平面 1x3=3 体素（与 A 相距 3 层，26 邻域不连通）
    prob[1:3, 1:3, 0:1] = 0.9
    prob[3:4, 0:3, 3:4] = 0.8
    unc = np.full((X, Y, Z), 0.2, dtype=np.float32)

    region_ids, n_regions, crops = extract_regions(
        prob, min_voxels=3, region_meta={"percep_unc": unc}
    )
    assert n_regions == 2
    assert region_ids.dtype == np.int64
    assert set(np.unique(region_ids)) == {0, 1, 2}
    # 区域值与 crops 对齐（id == i+1）
    assert crops[0]["id"] == 1 and crops[1]["id"] == 2
    # 尺寸 / 体素数 / 统计
    assert crops[0]["size"] == (2, 2, 1) and crops[0]["n_voxels"] == 4
    assert crops[1]["size"] == (1, 3, 1) and crops[1]["n_voxels"] == 3
    assert abs(crops[0]["mean_unknown_prob"] - 0.9) < 1e-5
    assert abs(crops[1]["mean_unknown_prob"] - 0.8) < 1e-5
    assert abs(crops[0]["mean_percep_unc"] - 0.2) < 1e-5
    # bbox 切片 / 局部掩膜
    assert crops[0]["bbox"] == (slice(1, 3), slice(1, 3), slice(0, 1))
    assert crops[0]["mask_local"].shape == (2, 2, 1)
    assert crops[0]["mask_local"].sum() == 4

    # 小区域过滤：min_voxels=4 → 区域 B（3 体素）被滤除
    _, n2, crops2 = extract_regions(prob, min_voxels=4)
    assert n2 == 1 and len(crops2) == 1
    assert crops2[0]["id"] == 1

    # 空场景
    rid, n3, c3 = extract_regions(np.zeros((X, Y, Z), np.float32), min_voxels=3)
    assert n3 == 0 and c3 == [] and rid.sum() == 0


# ---------------------------------------------------------------------------
# 条件构造与 FiLM
# ---------------------------------------------------------------------------
def test_make_cond_and_film_dims():
    d_latent, L = 8, 4
    c = make_cond(0.3, np.linspace(0.1, 0.4, L), 0.05, d_latent)
    assert c.shape == (3 + L + d_latent,)  # d_cond = 3 + L + d_latent
    assert c[0] == 0.3 and c[1] == 0.05 and c[2] == 0.0  # 槽位 [unc, frac, 占位]
    assert np.allclose(c[3:7], np.linspace(0.1, 0.4, L))
    assert np.all(c[7:] == 0.0)  # 潜自条件占位段

    cond = Conditioning(d_latent, 3 + L + d_latent)
    gamma, beta = cond(torch.from_numpy(c).float())
    assert gamma.shape == (d_latent,) and beta.shape == (d_latent,)

    # 批量形式 (B, d_cond) -> (B, d_latent)，且与单区域一致
    cb = torch.from_numpy(np.tile(c, (5, 1))).float()
    g2, b2 = cond(cb)
    assert g2.shape == (5, d_latent) and b2.shape == (5, d_latent)
    assert torch.allclose(gamma, g2[0]) and torch.allclose(beta, b2[0])


# ---------------------------------------------------------------------------
# 条件流匹配
# ---------------------------------------------------------------------------
def test_cfm_loss_decreases():
    torch.manual_seed(0)
    d_latent, d_cond = 4, 13
    net = CFMNet(d_latent, d_cond, d_hidden=16, n_hidden=2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)

    z0 = torch.randn(16, d_latent)
    z1 = z0 + 0.5 * torch.randn(16, d_latent)
    c = torch.randn(16, d_cond)

    loss_init = net.loss_ot(z0, z1, c).item()
    for _ in range(100):  # 极小规模百步
        opt.zero_grad()
        loss = net.loss_ot(z0, z1, c)
        loss.backward()
        opt.step()
    loss_final = net.loss_ot(z0, z1, c).item()
    assert loss_final < loss_init


# ---------------------------------------------------------------------------
# ODE 采样
# ---------------------------------------------------------------------------
def test_euler_sample_shape():
    torch.manual_seed(0)
    net = CFMNet(4, 13, d_hidden=16, n_hidden=2)
    # 单区域 (d_latent,) + (d_cond,)
    z1 = euler_sample(net, torch.randn(4), torch.randn(13), n_steps=8)
    assert z1.shape == (4,)
    assert torch.isfinite(z1).all()
    # 批量 (B, d_latent) + (B, d_cond)
    B = 5
    z1b = euler_sample(net, torch.randn(B, 4), torch.randn(B, 13), n_steps=4)
    assert z1b.shape == (B, 4)
    assert torch.isfinite(z1b).all()


def test_sample_topk_diversity():
    torch.manual_seed(1)
    net = CFMNet(4, 13, d_hidden=16, n_hidden=2)
    c = torch.randn(13)
    zs = sample_topk(net, None, c, k=8, n_steps=8)
    assert zs.shape == (8, 4)
    assert torch.isfinite(zs).all()
    # k 个样本两两差异 > 0（独立噪声先验起点 + 确定性积分，连续分布下几乎必然成立）
    diffs = torch.cdist(zs, zs)
    iu, ju = torch.triu_indices(8, 8, 1)
    assert diffs[iu, ju].min().item() > 0.0


# ---------------------------------------------------------------------------
# 解码器
# ---------------------------------------------------------------------------
def _make_crops() -> list:
    """两个 bbox 在 (2,2,2) 处重叠的区域（4x4x4 网格）。"""
    return [
        {
            "id": 1,
            "bbox": (slice(1, 3), slice(1, 3), slice(1, 3)),
            "bounds": ((1, 3), (1, 3), (1, 3)),
            "size": (2, 2, 2),
            "n_voxels": 8,
            "mean_unknown_prob": 0.9,
            "mean_percep_unc": 0.3,
            "mask_local": np.ones((2, 2, 2), dtype=bool),
        },
        {
            "id": 2,
            "bbox": (slice(2, 4), slice(2, 4), slice(2, 4)),
            "bounds": ((2, 4), (2, 4), (2, 4)),
            "size": (2, 2, 2),
            "n_voxels": 8,
            "mean_unknown_prob": 0.8,
            "mean_percep_unc": 0.4,
            "mask_local": np.ones((2, 2, 2), dtype=bool),
        },
    ]


def test_decoder_sparsity_and_combine():
    torch.manual_seed(0)
    dec = Decoder(d_latent=4, d_hidden=16, n_hidden=2, pos_enc_freqs=2)
    crops = _make_crops()
    z1 = torch.randn(2, 4)
    logits = dec(z1, {"crops": crops}, {"grid_size": (4, 4, 4)})
    assert logits.shape == (2, 4, 4, 4)

    # bbox 外 -inf；bbox 内有限
    assert torch.isneginf(logits[0, 0, 0, 0])       # 区域1 bbox 外
    assert torch.isneginf(logits[0, 3, 3, 3])       # 区域1 bbox 外（但在区域2 内）
    assert torch.isfinite(logits[0, 1, 1, 1])       # 区域1 bbox 内
    assert torch.isneginf(logits[1, 0, 0, 0])       # 区域2 bbox 外
    assert torch.isfinite(logits[1, 3, 3, 3])       # 区域2 bbox 内
    assert torch.isneginf(logits[1, 1, 1, 1])       # 区域2 bbox 外（但在区域1 内）

    # 区域间重叠取 max（combine）
    combined = dec.combine(logits)
    assert combined.shape == (4, 4, 4)
    assert torch.isfinite(combined[2, 2, 2])        # 重叠体素
    assert combined[2, 2, 2] == torch.maximum(logits[0, 2, 2, 2], logits[1, 2, 2, 2])
    assert torch.isneginf(combined[0, 0, 0])        # 无区域覆盖 -> -inf


def test_decoder_mask_by_region():
    torch.manual_seed(0)
    dec = Decoder(d_latent=4, d_hidden=16, n_hidden=2, pos_enc_freqs=2)
    crops = _make_crops()
    # 区域1 只保留 (0,0,0) 一个单元（bbox 内其余置 -inf）
    m = np.zeros((2, 2, 2), dtype=bool)
    m[0, 0, 0] = True
    crops[0]["mask_local"] = m
    z1 = torch.randn(2, 4)
    logits = dec(z1, {"crops": crops}, {"grid_size": (4, 4, 4), "mask_by_region": True})
    assert torch.isfinite(logits[0, 1, 1, 1])       # bbox 内、掩膜内 -> 有限
    assert torch.isneginf(logits[0, 1, 1, 2])       # bbox 内、掩膜外 -> -inf
    assert torch.isfinite(logits[1, 3, 3, 3])       # 区域2 掩膜全 True -> 有限