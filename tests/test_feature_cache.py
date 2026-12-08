import pathlib
import sys
from types import SimpleNamespace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uof.train.dataset import FeatureCache, make_history_features  # noqa: E402
from uof.train.trainer import SceneLoader  # noqa: E402


def _fake_scene(seed_i: int, grid=(8, 8, 4), t_hist=4, n_classes=18):
    """小型伪造 SceneData（meta.history_semantics 随机类码；无预置 features）。"""
    rng = np.random.default_rng(seed_i)
    hist = rng.integers(0, n_classes, size=(t_hist,) + tuple(grid), dtype=np.int64)
    return SimpleNamespace(
        features=None,
        meta={"history_semantics": hist, "scene_id": f"s{seed_i}"},
        semantics=np.full(grid, 17, dtype=np.int16),
    )


def test_ensure_builds_and_assigns():
    sc = _fake_scene(1)
    cache = FeatureCache(4, 18, max_scenes=8)
    feats = cache.ensure(sc)
    assert sc.features is not None
    assert np.array_equal(feats, make_history_features(sc, 4, 18))
    assert feats.shape == (4, 18, 8, 8, 4)

    feats2 = cache.ensure(sc)
    assert feats2 is feats


def test_lru_eviction_releases():
    cache = FeatureCache(4, 18, max_scenes=3)
    scenes = [_fake_scene(i) for i in range(5)]
    for sc in scenes:
        cache.ensure(sc)
    assert scenes[0].features is None
    assert scenes[4].features is not None
    assert len(cache._holder) == 3

    cache.ensure(scenes[0])
    assert scenes[0].features is not None
    assert scenes[1].features is None
    assert len(cache._holder) == 3


def test_touch_refreshes_recency():
    cache = FeatureCache(4, 18, max_scenes=3)
    scenes = [_fake_scene(i) for i in range(4)]
    for sc in scenes[:3]:
        cache.ensure(sc)
    cache.ensure(scenes[0])
    cache.ensure(scenes[3])
    assert scenes[0].features is not None
    assert scenes[1].features is None
    assert scenes[2].features is not None


def test_scene_loader_two_epochs_reuse():
    scenes = [_fake_scene(i) for i in range(6)]
    cache = FeatureCache(4, 18, max_scenes=4)
    loader = SceneLoader(scenes, batch_size=1, seed=0, feature_cache=cache)
    for _ in range(2):
        for batch in loader:
            assert batch[0].features is not None
    alive = sum(1 for sc in scenes if sc.features is not None)
    assert alive <= 4


def test_loader_without_cache_untouched():
    scenes = [_fake_scene(i) for i in range(3)]
    scenes[0].features = np.zeros((4, 18, 8, 8, 4), dtype=np.float32)
    loader = SceneLoader(scenes, batch_size=1, seed=0)
    for batch in loader:
        pass
    assert scenes[0].features is not None


def test_eval_releases_after_scene():
    """evaluate() 每场景评估后释放 features（防 val 全量常驻内存）。"""
    import uof.cli.eval as ev
    from unittest import mock

    scenes = [_fake_scene(i) for i in range(3)]
    dummy_model = SimpleNamespace(eval=lambda: None, train=lambda: None)
    calls = []

    def _fake_eval_scene(m, sc, cfg, device):
        calls.append(sc)
        return {"scene_id": sc.meta["scene_id"], "n_regions": 1,
                "per_horizon": {1: {"iou": 0.5}}, "tsc": 1.0,
                "stratified": {}}

    with mock.patch.object(ev, "evaluate_scene", side_effect=_fake_eval_scene):
        res = ev.evaluate(dummy_model, scenes, {"T": 4, "C": 18}, "cpu")
    assert len(calls) == 3
    assert all(sc.features is None for sc in scenes)
    assert res["aggregate"]["per_horizon"][1]["iou"] == 0.5