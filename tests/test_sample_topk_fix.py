import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uof.cli.eval import _z0_fn  # noqa: E402
from uof.forecast.sampler import sample_topk  # noqa: E402


class _FakeVNet(torch.nn.Module):
    """最小 vnet 桩：sample_topk 用到 d_latent/d_cond/velocity/parameters。"""

    def __init__(self, d_latent=4, d_cond=5):
        super().__init__()
        self.d_latent = d_latent
        self.d_cond = d_cond
        self.register_parameter("dummy", torch.nn.Parameter(torch.zeros(1)))

    def velocity(self, z, s, c):
        return z * 0.0


def test_sample_topk_z0_dist_positional_ok():
    """eval 端 z0_dist 以位置参数传入不再触发 multiple values（回归）。"""
    v = _FakeVNet()
    fn = _z0_fn({"z1_norm": True}, torch.device("cpu"))
    zs = sample_topk(v, fn, torch.zeros(v.d_cond), k=3, n_steps=2)
    assert zs.shape == (3, v.d_latent)
    assert torch.isfinite(zs).all()


def test_sample_topk_none_baseline():
    v = _FakeVNet()
    zs = sample_topk(v, None, torch.zeros(v.d_cond), k=3, n_steps=2)
    assert zs.shape == (3, v.d_latent)
    assert torch.isfinite(zs).all()