# -*- coding: utf-8 -*-
"""run_real annotations 分支 scene 级语义预加载缓存测试（真数据全量构建 IO 优化）。

a) 同一伪造数据：无 cache（monkeypatch _preload_scene_semantics -> None，旧行为）
   与带 cache 各跑一次 run_real，产物 npz 逐文件逐数组相等（np.array_equal），
   val_split / manifest 统计一致；
b) 事务性：gts 树缺帧（labels.npz 缺失）时 cache 与无 cache 行为一致（帧被跳过）；
c) 缓存确实生效：build_future_unknown_annotations 带 cache 时零 np.load 调用。
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uof.cli.dataset as ds  # noqa: E402
from uof.io.annotations import build_future_unknown_annotations, load_annotations  # noqa: E402
from uof.io.occ3d_loader import OCC3D_CLASSES  # noqa: E402

# run_real real 模式内部硬编码网格（与 test_scene_slice 同手法）
GRID = {"grid_size": (200, 200, 16), "voxel_size": 0.4, "origin": (-40.0, -40.0, -1.0)}
HELD = OCC3D_CLASSES.index("bicycle")  # 2


def _fake_ann(root: pathlib.Path, scenes: dict, poses: dict,
              val=()) -> pathlib.Path:
    scene_infos = {}
    for sc, toks in scenes.items():
        info = {}
        for idx, t in enumerate(toks):
            info[t] = {
                "ego_pose": {"translation": [poses[t], 0.0, 0.0],
                             "rotation": [1.0, 0.0, 0.0, 0.0]},
                "prev": toks[idx - 1] if idx > 0 else "EOF",
                "next": toks[idx + 1] if idx < len(toks) - 1 else "EOF",
                "gt_path": f"gts/{sc}/{t}/labels.npz",
                "timestamp": idx * 500000,
                "camera_sensor": {"sensor_token": "STOP"},
            }
        scene_infos[sc] = info
    p = root / "annotations.json"
    p.write_text(json.dumps({"train_split": list(scenes), "val_split": list(val),
                             "scene_infos": scene_infos}), encoding="utf-8")
    return p


def _fake_gts(root: pathlib.Path, scenes: dict, markers: dict) -> pathlib.Path:
    g = root / "gts"
    for sc, toks in scenes.items():
        for t in toks:
            sem = np.full(GRID["grid_size"], 17, dtype=np.int16)
            for (ix, iy, iz), cls in (markers.get(sc, {}).get(t) or {}).items():
                sem[ix, iy, iz] = cls
            d = g / sc / t
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "labels.npz", semantics=sem,
                                mask_lidar=np.ones_like(sem, dtype=bool),
                                mask_camera=np.ones_like(sem, dtype=bool))
    return g


def _run(tmp_path, gts, ann_p, out_name):
    out = tmp_path / out_name
    ds.run_real(gts, None, HELD, out, split="val", scene_filter=None,
                max_frames=None, t_hist=4, t_fut=1, annotations=str(ann_p))
    return out


def test_run_real_cache_parity(tmp_path, monkeypatch):
    """无 cache 全流程 vs 带 cache 全流程：产物逐帧逐数组相等（含缺帧事务性）。"""
    scenes = {f"s{i}": ["f0", "f1", "f2"] for i in range(3)}
    poses = {"f0": 0.5, "f1": 0.9, "f2": 1.7}
    ann_p = _fake_ann(tmp_path, scenes, poses, val=["s1"])
    markers = {f"s{i}": {"f0": {(10, 5, 2): HELD},
                         "f1": {(80, 5, 2): HELD},
                         "f2": {(100, 5, 2): HELD, (50, 10, 2): 0}}
               for i in range(3)}
    gts = _fake_gts(tmp_path, scenes, markers)
    # 事务性：s1/f1 的 labels.npz 缺失（gts 树缺帧）——cache 与无 cache 都应跳过相关帧
    (gts / "s1" / "f1" / "labels.npz").unlink()

    out_nocache = tmp_path / "out_nocache"
    with monkeypatch.context() as m:
        m.setattr(ds, "_preload_scene_semantics", lambda sd: None)   # 关闭缓存（旧行为）
        ds.run_real(gts, None, HELD, out_nocache, split="val", scene_filter=None,
                    max_frames=None, t_hist=4, t_fut=1, annotations=str(ann_p))
    out_cache = tmp_path / "out_cache"
    ds.run_real(gts, None, HELD, out_cache, split="val", scene_filter=None,
                max_frames=None, t_hist=4, t_fut=1, annotations=str(ann_p))

    a = sorted(p.name for p in out_nocache.glob("*.npz"))
    b = sorted(p.name for p in out_cache.glob("*.npz"))
    assert a == b and a, (a, b)  # 缺帧导致 s1 零产出，两 run 一致
    for name in a:
        za, zb = np.load(out_nocache / name), np.load(out_cache / name)
        assert set(za.files) == set(zb.files), name
        for k in za.files:
            assert np.array_equal(za[k], zb[k]), (name, k)
    # val_split + manifest 统计一致（created_at 除外）
    assert json.loads((out_cache / "val_split.json").read_text(encoding="utf-8")) == \
        json.loads((out_nocache / "val_split.json").read_text(encoding="utf-8"))
    ma = json.loads((out_nocache / "manifest.json").read_text(encoding="utf-8"))
    mb = json.loads((out_cache / "manifest.json").read_text(encoding="utf-8"))
    assert ma["meta"] == mb["meta"] and ma["n_scenes"] == mb["n_scenes"]
    assert ma["scenes"] == mb["scenes"]


def test_cache_skips_np_load(tmp_path, monkeypatch):
    """带 cache 时 build_future_unknown_annotations 零 np.load；无 cache 时 1 次（未来帧）。"""
    ann_p = _fake_ann(tmp_path, {"s0": ["f0", "f1", "f2"]},
                      {"f0": 0.5, "f1": 0.9, "f2": 1.7})
    gts = _fake_gts(tmp_path, {"s0": ["f0", "f1", "f2"]},
                    {"s0": {"f1": {(80, 5, 2): HELD}}})
    ann = load_annotations(ann_p)
    # 手工预加载（与 run_real._preload_scene_semantics 同口径：int16）
    cache = {}
    for fr in (gts / "s0").iterdir():
        npz = fr / "labels.npz"
        if npz.exists():
            cache[fr.name] = np.asarray(np.load(npz)["semantics"], dtype=np.int16)
    assert "f1" in cache and "f0" in cache

    calls = []
    orig_load = np.load

    def spy(*args, **kw):
        calls.append(str(args[0]))
        return orig_load(*args, **kw)

    monkeypatch.setattr(np, "load", spy)
    fut = build_future_unknown_annotations(ann, gts, "s0", "f0", HELD, GRID,
                                           n_fut=1, sem_cache=cache)
    assert len(fut) == 1 and fut[0][81, 5, 2]      # f1 标记 80 -> 81（Δ0.4m）
    assert calls == []                              # 缓存全部命中，零盘 IO
    calls.clear()
    fut2 = build_future_unknown_annotations(ann, gts, "s0", "f0", HELD, GRID, n_fut=1)
    assert fut2[0][81, 5, 2]
    assert len(calls) == 1                          # 无 cache：需读 1 个未来帧 labels.npz