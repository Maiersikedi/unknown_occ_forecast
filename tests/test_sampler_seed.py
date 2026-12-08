# -*- coding: utf-8 -*-
"""sample_per_epoch 每 epoch 抽样不同（seed bug 回归测试）。"""
import pathlib
import sys
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uof.train.trainer import SceneLoader  # noqa: E402


def _scenes(n):
    return [SimpleNamespace(i=i) for i in range(n)]


def _epoch_indices(loader):
    out = []
    for batch in loader:
        out.append(batch[0].i)
    return out


def test_sample_per_epoch_varies_across_epochs():
    loader = SceneLoader(_scenes(20), batch_size=1, seed=0, sample_per_epoch=5)
    ep1 = _epoch_indices(loader)
    ep2 = _epoch_indices(loader)
    assert len(ep1) == 5 and len(ep2) == 5
    # 不同 epoch 抽样集合不同（固定 seed 时会完全相同）
    assert ep1 != ep2
    # 两轮合计应出现超过 5 个不同帧（覆盖池）
    assert len(set(ep1) | set(ep2)) > 5


def test_deterministic_with_same_seed_constructed():
    # 同一 SceneLoader 实例内，第 1 轮结果只由 seed+1 决定（可复现）
    l1 = SceneLoader(_scenes(20), batch_size=1, seed=7, sample_per_epoch=5)
    l2 = SceneLoader(_scenes(20), batch_size=1, seed=7, sample_per_epoch=5)
    assert _epoch_indices(l1) == _epoch_indices(l2)


def test_no_sampling_full_traversal_each_epoch():
    loader = SceneLoader(_scenes(6), batch_size=1, seed=0)
    a = _epoch_indices(loader)
    b = _epoch_indices(loader)
    assert sorted(a) == list(range(6)) and sorted(b) == list(range(6))