# -*- coding: utf-8 -*-
"""G3 判死实验测试：回归头 / 回归损失 / 回归 eval 分支。"""
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uof.train.model import UOFTrainableModel  # noqa: E402


def _mini_cfg(mode="regression"):
    return dict(C=18, T=4, T_fut=4, latent=4, grid_size=(8, 8, 4), d_feat=4,
                flow_steps=2, z1_norm=True, motion_feat_norm=True, min_voxels=1,
                forecast_mode=mode, reg_hidden=8)


def _mini_scene(seed=0):
    rng = np.random.default_rng(seed)
    g = (8, 8, 4)
    sem = rng.integers(0, 18, size=g).astype(np.int16)
    return SimpleNamespace(
        semantics=sem,
        mask_camera=np.ones(g, dtype=bool),
        unknown_gt=(sem == 9),
        future_unknown_gt=np.stack([rng.random(g) > 0.85 for _ in range(4)]),
        features=rng.standard_normal((4, 18) + g).astype(np.float32),
        meta={"held_out_class": 9,
              "history_semantics": rng.integers(0, 18, size=(4,) + g).astype(np.int64),
              "scene_id": f"g3-{seed}"},
    )


def test_reg_head_shape():
    m = UOFTrainableModel(_mini_cfg())
    assert m.forecast_mode == "regression"
    assert m.reg_head is not None
    c = torch.zeros(3, m.d_cond)
    z = m.reg_head(c)
    assert z.shape == (3, m.d_latent)
    assert torch.isfinite(z).all()


def test_reg_head_absent_in_flow_mode():
    m = UOFTrainableModel(_mini_cfg(mode="flow"))
    assert m.reg_head is None


def test_regression_loss_runs():
    from uof.train.losses import compute_losses
    m = UOFTrainableModel(_mini_cfg())
    cfg = _mini_cfg()
    cfg["lambda"] = {"fm": 1.0, "occ": 1.0, "temp": 0.1, "geo": 0.0}
    cfg["lambda_unc"] = 0.1
    cfg["lambda_cls"] = 1.0
    losses = compute_losses([_mini_scene()], m, cfg, torch.device("cpu"))
    assert np.isfinite(float(losses["total"].detach()))
    assert float(losses["fm"]) >= 0.0


def test_regression_eval_branch():
    from uof.cli.eval import evaluate_scene
    m = UOFTrainableModel(_mini_cfg())
    m.eval()
    cfg = _mini_cfg()
    cfg.update({"eval_samples": 2, "region_thresh": 0.5, "region_thresh_fallback": 0.3})
    res = evaluate_scene(m, _mini_scene(1), cfg, torch.device("cpu"))
    assert "per_horizon" in res
    assert len(res["per_horizon"]) == 4
    # 回归无多样性：K 样本相同 → div 应为 0
    m0 = res["per_horizon"][1]
    if res["n_regions"] > 0:
        assert m0["div"] == 0.0


def test_resume_strict_false_compat():
    m = UOFTrainableModel(_mini_cfg())
    ref = UOFTrainableModel(_mini_cfg(mode="flow"))
    sd = {k: v for k, v in ref.state_dict().items() if not k.startswith("reg_head.")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert any("reg_head" in k for k in missing)