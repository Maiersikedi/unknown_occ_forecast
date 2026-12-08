# -*- coding: utf-8 -*-
"""场景级语义缓存（sem_cache/_preload_scene_semantics）与无缓存路径的一致性测试。

对 io.annotations.frame_semantics / build_future_unknown_annotations 与
cli.dataset._history_aligned_annotations 分别做 cache=None vs cache=预加载的
逐数组相等断言——保证 C 的 IO 优化不改任何语义（数据质量红线）。
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uof.cli.dataset as ds  # noqa: E402
from uof.io.annotations import build_future_unknown_annotations, frame_semantics  # noqa: E402

GRID = {"grid_size": (200, 200, 16), "voxel_size": 0.4, "origin": (-40.0, -40.0, -1.0)}
HELD = 2  # bicycle


def _fake(root: pathlib.Path, n_scenes: int = 2, missing_label: bool = False):
    """伪造 annotations（每 scene 4 帧链）+ gts 树（17 背景 + 标记 9）；可缺一帧 labels。"""
    scenes = {f"s{i}": ["f0", "f1", "f2", "f3"] for i in range(n_scenes)}
    poses = {"f0": 0.5, "f1": 0.9, "f2": 1.7, "f3": 2.5}
    scene_infos = {}
    for sc, toks in scenes.items():
        info = {}
        for idx, t in enumerate(toks):
            info[t] = {"ego_pose": {"translation": [poses[t], 0.0, 0.0],
                                    "rotation": [1.0, 0.0, 0.0, 0.0]},
                       "prev": toks[idx - 1] if idx > 0 else "EOF",
                       "next": toks[idx + 1] if idx < len(toks) - 1 else "EOF",
                       "gt_path": f"gts/{sc}/{t}/labels.npz",
                       "timestamp": idx * 500000, "camera_sensor": {}}
        scene_infos[sc] = info
    ann = {"train_split": list(scenes), "val_split": [], "scene_infos": scene_infos}
    g = root / "gts"
    for sc, toks in scenes.items():
        for j, t in enumerate(toks):
            if missing_label and sc == "s0" and t == "f2":
                continue  # 缺 labels.npz（gts 树缺帧分支）
            sem = np.full(GRID["grid_size"], 17, dtype=np.int16)
            sem[80 + j, 5, 2] = 9          # held-out 类标记（随未来帧移动）
            sem[50, 10, 2] = 0             # GO
            d = g / sc / t
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "labels.npz", semantics=sem,
                                mask_lidar=np.ones_like(sem, dtype=bool),
                                mask_camera=np.ones_like(sem, dtype=bool))
    return ann, g


def test_frame_semantics_cache_vs_disk(tmp_path):
    ann, g = _fake(tmp_path)
    cache = ds._preload_scene_semantics(g / "s0")
    for t in ("f0", "f1", "f3"):
        a = frame_semantics(g, "s0", t, None)
        b = frame_semantics(g, "s0", t, cache)
        assert a is not None and np.array_equal(a, b)


def test_frame_semantics_missing_label(tmp_path):
    ann, g = _fake(tmp_path, missing_label=True)
    cache = ds._preload_scene_semantics(g / "s0")
    assert "f2" not in cache            # 缺 labels 的帧不入 cache
    assert frame_semantics(g, "s0", "f2", None) is None
    assert frame_semantics(g, "s0", "f2", cache) is None   # 与无 cache 一致


def test_history_aligned_cache_consistency(tmp_path):
    ann, g = _fake(tmp_path)
    for token in ("f0", "f1", "f2", "f3"):
        cache = ds._preload_scene_semantics(g / "s0")
        a = ds._history_aligned_annotations(ann, g, "s0", token,
                                            GRID["grid_size"], t_hist=4, grid_cfg=GRID)
        b = ds._history_aligned_annotations(ann, g, "s0", token,
                                            GRID["grid_size"], t_hist=4, grid_cfg=GRID,
                                            sem_cache=cache)
        assert np.array_equal(a, b), f"history token={token} 不一致"


def test_future_unknown_cache_consistency(tmp_path):
    ann, g = _fake(tmp_path)
    for token in ("f0", "f1"):
        cache = ds._preload_scene_semantics(g / "s0")
        a = build_future_unknown_annotations(ann, g, "s0", token, HELD, GRID, n_fut=3)
        b = build_future_unknown_annotations(ann, g, "s0", token, HELD, GRID, n_fut=3,
                                             sem_cache=cache)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert np.array_equal(x, y), f"future token={token} 不一致"


def test_missing_label_consistency(tmp_path):
    ann, g = _fake(tmp_path, missing_label=True)
    cache = ds._preload_scene_semantics(g / "s0")
    for token in ("f0", "f1", "f2", "f3"):
        a = ds._history_aligned_annotations(ann, g, "s0", token,
                                            GRID["grid_size"], t_hist=2, grid_cfg=GRID)
        b = ds._history_aligned_annotations(ann, g, "s0", token,
                                            GRID["grid_size"], t_hist=2, grid_cfg=GRID,
                                            sem_cache=cache)
        assert np.array_equal(a, b)
    a = build_future_unknown_annotations(ann, g, "s0", "f1", HELD, GRID, n_fut=2)
    b = build_future_unknown_annotations(ann, g, "s0", "f1", HELD, GRID, n_fut=2,
                                         sem_cache=cache)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)