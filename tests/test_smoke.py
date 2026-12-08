"""训练链路冒烟单测（集成代理新增）。

覆盖链路上层：RegionEncoder 形状 / horizon 条件槽位 / 模型装配与
compute_losses 端到端一步反向（区域为空时链路靠 unc/cls 自举不崩）。
运行：.venv/bin/python -m pytest tests/test_smoke.py -q
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from uof.forecast import RegionEncoder, extract_regions  # noqa: E402
from uof.io.synthetic import make_synthetic_scene  # noqa: E402
from uof.train import UOFTrainableModel, compute_losses  # noqa: E402
from uof.train.losses import make_horizon_cond  # noqa: E402

CFG = {
    "grid_size": (32, 32, 8),
    "voxel_size": 0.2,
    "origin": (-3.2, -3.2, -0.8),
    "T": 4,
    "T_fut": 4,
    "C": 6,
    "held_out_class": 9,
    "latent": 16,
    "d_feat": 16,
    "min_voxels": 8,
    "lambda": {"fm": 1.0, "occ": 1.0, "temp": 0.1, "geo": 0.0},
    "lambda_unc": 0.1,
    "lambda_cls": 1.0,
    "batch": 2,
}


def test_region_encoder_shape():
    """RegionEncoder：GT 未来占据 bbox 切片 -> (B, d_latent) 有限。"""
    sc = make_synthetic_scene(seed=0, cfg=CFG)
    prob = np.zeros(sc.semantics.shape, dtype=np.float32)
    prob[sc.unknown_gt] = 0.9
    _, n, crops = extract_regions(prob, min_voxels=8)
    assert n >= 1, "合成场景应有未知区域"
    enc = RegionEncoder(d_latent=16)
    z1 = enc(crops, sc.future_unknown_gt[0])
    assert z1.shape == (n, 16)
    assert torch.isfinite(z1).all()
    # 空 crops -> (0, d_latent)
    z0 = enc([], sc.future_unknown_gt[0])
    assert z0.shape == (0, 16)


def test_horizon_cond_slot_is_fraction():
    """条件第 3 标量槽（下标 2）= horizon_fraction = k / T_fut。"""
    L = 2 * CFG["d_feat"] + 2
    d_latent = CFG["latent"]
    fake_crop = {
        "size": (4, 4, 4),
        "n_voxels": 8,
        "mean_percep_unc": 0.3,
        "bbox": (slice(0, 4), slice(0, 4), slice(0, 4)),
        "mask_local": np.ones((4, 4, 4), dtype=bool),
    }
    c = make_horizon_cond([fake_crop], np.zeros(L, np.float32), 2, 4, d_latent, "cpu")
    assert c.shape == (1, 3 + L + d_latent)
    assert float(c[0, 0]) == pytest.approx(0.3)   # percep_unc_mean
    assert float(c[0, 1]) == pytest.approx(8 / 64)  # unknown_frac
    assert float(c[0, 2]) == pytest.approx(0.5)   # horizon_fraction = 2/4


def test_model_build_and_one_step_backward():
    """模型装配 + compute_losses 端到端可反向（区域为空也不崩）。"""
    model = UOFTrainableModel(CFG)
    scenes = [make_synthetic_scene(seed=0, cfg=CFG), make_synthetic_scene(seed=1, cfg=CFG)]
    losses = compute_losses(scenes, model, CFG, "cpu")
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    # 至少感知段的参数拿到梯度（链路可学习）
    grads = [p.grad for p in model.temporal_encoder.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)


def test_train_one_epoch_smoke():
    """最小 fit 循环：1 epoch 跑通，损失有限。"""
    from uof.train import SceneLoader, fit

    cfg = {**CFG, "epochs": 1, "batch": 2, "lr": 1e-3}
    model = UOFTrainableModel(cfg)
    scenes = [make_synthetic_scene(seed=i, cfg=cfg) for i in range(2)]
    log = fit(model, SceneLoader(scenes, 2, seed=0), cfg, "cpu")
    assert log["steps"] == 1
    assert np.isfinite(log["final"]["total"])