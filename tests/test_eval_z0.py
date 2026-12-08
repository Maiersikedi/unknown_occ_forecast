"""cli.eval._z0_fn 的 S1 配方适配测试（z1_norm 开关下 z0 先验值域）。"""
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uof.cli.eval import _z0_fn  # noqa: E402


def test_z0_fn_uniform_when_z1_norm():
    fn = _z0_fn({"z1_norm": True}, torch.device("cpu"))
    z = fn((8, 4))
    assert z.shape == (8, 4)
    assert float(z.abs().max()) <= 1.0
    assert float(z.min()) >= -1.0


def test_z0_fn_randn_baseline():
    fn = _z0_fn({}, torch.device("cpu"))
    z = fn((8, 4))
    assert z.shape == (8, 4)
    assert z.dtype == torch.float32
    # 标准正态应几乎必然出现超出 [-1,1] 的样本
    assert float(z.abs().max()) > 1.0


def test_z0_fn_shape_variants():
    fn = _z0_fn({"z1_norm": True}, torch.device("cpu"))
    assert fn((3, 16)).shape == (3, 16)
    assert fn((1, 1)).shape == (1, 1)