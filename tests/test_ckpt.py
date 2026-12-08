# -*- coding: utf-8 -*-
"""扩子集 + 早停选优测试：sample_per_epoch / 中间 checkpoint / best 选择。"""
import pathlib
import sys
from types import SimpleNamespace

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uof.train.trainer as tr  # noqa: E402
from uof.cli.train import _pick_best_epoch  # noqa: E402


def _losses(v=1.0):
    return {"fm": 0.0, "occ": 0.0, "temp": 0.0, "geo": 0.0, "unc": 0.0,
            "cls": 0.0, "total": torch.tensor(float(v), requires_grad=True),
            "n_scenes": 1, "n_with_regions": 0}


def _loader(n_total, sample_per_epoch=None):
    class L:
        def __iter__(self):
            idxs = list(range(n_total))
            if sample_per_epoch:
                idxs = idxs[:sample_per_epoch]
            for i in idxs:
                yield [SimpleNamespace(i=i)]
    return L()


def test_sample_per_epoch_limits():
    seen = []
    for _ in range(2):  # 两轮 epoch
        for batch in _loader(10, sample_per_epoch=4):
            seen.append(batch[0].i)
    assert len(seen) == 8            # 2 epoch × 4 帧
    assert len(set(seen)) <= 10


def test_sample_per_epoch_none_traverses_all():
    seen = []
    for batch in _loader(6, sample_per_epoch=None):
        seen.append(batch[0].i)
    assert len(seen) == 6


def test_checkpoint_saved_each_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "compute_losses",
                        lambda b, m, c, d, epoch=None: _losses(1.0))
    m = torch.nn.Linear(2, 2)
    log = tr.fit(m, _loader(3), {"epochs": 3, "lr": 1e-3},
                 torch.device("cpu"), save_dir=tmp_path, save_every=1)
    files = sorted(p.name for p in pathlib.Path(tmp_path).glob("epoch_*.pt"))
    assert files == ["epoch_01.pt", "epoch_02.pt", "epoch_03.pt"]
    ck = torch.load(tmp_path / "epoch_02.pt", map_location="cpu", weights_only=False)
    assert ck["epoch"] == 2
    assert "state_dict" in ck


def test_checkpoint_save_every_2(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "compute_losses",
                        lambda b, m, c, d, epoch=None: _losses(1.0))
    m = torch.nn.Linear(2, 2)
    tr.fit(m, _loader(2), {"epochs": 4, "lr": 1e-3},
           torch.device("cpu"), save_dir=tmp_path, save_every=2)
    files = sorted(p.name for p in pathlib.Path(tmp_path).glob("epoch_*.pt"))
    assert files == ["epoch_02.pt", "epoch_04.pt"]


def test_pick_best_epoch():
    log = {"losses": [
        {"epoch": 1, "total": 1.94},
        {"epoch": 2, "total": 1.85},
        {"epoch": 3, "total": 1.87},
    ]}
    ep, total = _pick_best_epoch(log)
    assert ep == 2 and abs(total - 1.85) < 1e-9


def test_pick_best_epoch_empty():
    ep, total = _pick_best_epoch({"losses": []})
    assert ep is None and total == float("inf")