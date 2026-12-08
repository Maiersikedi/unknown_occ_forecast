# -*- coding: utf-8 -*-
"""G2 秩分箱测试：_rank01 性质与 _nll_eval bins_mode 差异。"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uof.cli.eval import _rank01, _nll_eval  # noqa: E402


def test_rank01_monotone_and_range():
    x = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    r = _rank01(x)
    assert r.min() == 0.0 and r.max() == 1.0
    # 保序
    order = np.argsort(x)
    assert np.all(np.diff(r[order]) > 0)


def test_rank01_handles_constant():
    x = np.zeros(100)
    r = _rank01(x)
    assert np.all(np.isfinite(r))


def test_nll_eval_rank_vs_linear_differs():
    rng = np.random.default_rng(0)
    n = 2000
    gt = rng.random(n) > 0.8
    # prob 与错误相关（gt）
    prob = np.where(gt, 0.7, 0.2) + rng.normal(0, 0.02, n)
    prob = np.clip(prob, 0.01, 0.99)
    # unc 值域塌缩（0~0.01）但与错误同序
    unc = np.where(gt, 0.009, 0.001) + rng.normal(0, 1e-4, n)
    lin = _nll_eval(None, prob, gt, unc, n_bins=10, bins_mode="lin")
    rank = _nll_eval(None, prob, gt, unc, n_bins=10, bins_mode="rank")
    # 等宽分箱时 unc 全在首箱 → ECE 记为单箱误差；秩分箱应产生不同 ECE
    assert lin["ece"] != rank["ece"]
    assert np.isfinite(rank["ece"]) and np.isfinite(lin["ece"])