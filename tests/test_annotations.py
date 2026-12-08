# -*- coding: utf-8 -*-
"""annotations.json 驱动的 M1 real 升级测试：

a) build_future_unknown_annotations：next 链 + 未来帧 gts 语义对齐到 t0（已知平移断言）；
b) run_real --annotations：产物 npz + val_split.json（scene 名前缀）输出 +
   load_dataset_dir 前缀切分（val 只含该 scene 的帧；train 反之）；
c) 无 --annotations 时旧 nuScenes-box 路径回归不受影响。
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uof.cli.dataset as ds  # noqa: E402
from uof.io.annotations import (  # noqa: E402
    build_future_unknown_annotations,
    load_annotations,
    next_token,
    prev_token,
    scene_ego_pose,
)
from uof.train.dataset import load_dataset_dir  # noqa: E402

GRID = {"grid_size": (200, 200, 16), "voxel_size": 0.4, "origin": (-40.0, -40.0, -1.0)}
HELD = 9  # trailer（OCC3D_CLASSES[9]）


def _fake_ann(root: pathlib.Path, scenes: dict, poses: dict,
              val=(), train=()) -> pathlib.Path:
    """构造小型 annotations.json；scenes: {scene: [token 链]}，链推导 next/prev（"EOF" 结尾）。"""
    scene_infos = {}
    for sc, toks in scenes.items():
        info = {}
        for idx, t in enumerate(toks):
            info[t] = {
                "ego_pose": {
                    "translation": [poses[t], 0.0, 0.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                },
                "prev": toks[idx - 1] if idx > 0 else "EOF",
                "next": toks[idx + 1] if idx < len(toks) - 1 else "EOF",
                "gt_path": f"gts/{sc}/{t}/labels.npz",
                "timestamp": idx * 500000,
                "camera_sensor": {},
            }
        scene_infos[sc] = info
    ann = {"train_split": list(train), "val_split": list(val), "scene_infos": scene_infos}
    p = root / "annotations.json"
    p.write_text(json.dumps(ann), encoding="utf-8")
    return p


def _fake_gts(root: pathlib.Path, gts: dict) -> pathlib.Path:
    """gts: {scene: {token: {体素索引: 类号}}}；未标注体素背景 = 17（free）。"""
    g = root / "gts"
    for sc, frames in gts.items():
        for tok, marks in frames.items():
            sem = np.full(GRID["grid_size"], 17, dtype=np.int16)
            for (ix, iy, iz), cls in marks.items():
                sem[ix, iy, iz] = cls
            d = g / sc / tok
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "labels.npz", semantics=sem,
                                mask_lidar=np.ones_like(sem, dtype=bool),
                                mask_camera=np.ones_like(sem, dtype=bool))
    return g


# ---------------------------------------------------------------------------
# a) future 对齐落点（前向采样口径，参照 test_real_history 手法）
# ---------------------------------------------------------------------------

def test_future_unknown_aligned(tmp_path):
    # 链 k0(t0) -> k1 -> k2；T: 0.5 / 0.9 / 1.7 -> Δ=0.4m / 1.2m
    # k1 标记 i_s=80 -> t0 索引 80+1=81；k2 标记 i_s=100 -> t0 索引 100+3=103
    ann_p = _fake_ann(tmp_path, {"scene-ann": ["k0", "k1", "k2"]},
                      poses={"k0": 0.5, "k1": 0.9, "k2": 1.7})
    ann = load_annotations(ann_p)
    gts = _fake_gts(tmp_path, {"scene-ann": {
        "k1": {(80, 5, 2): HELD, (50, 10, 2): 0},   # held 标记 + GO 单元
        "k2": {(100, 5, 2): HELD},
    }})
    fut = build_future_unknown_annotations(ann, gts, "scene-ann", "k0", HELD, GRID, n_fut=2)
    assert len(fut) == 2
    for f in fut:
        assert f.dtype == bool and f.shape == tuple(GRID["grid_size"])
    # k1：标记 80 -> 81；GO 50 -> 51
    assert fut[0][81, 5, 2] and fut[0][51, 10, 2]
    assert not fut[0][80, 5, 2] and not fut[0][50, 10, 2]  # 移位后原位置空
    assert fut[0].sum() == 2
    # k2：标记 100 -> 103
    assert fut[1][103, 5, 2] and not fut[1][100, 5, 2]
    assert fut[1].sum() == 1
    # 链断：n_fut=3 -> fut[2] is None（调用方跳过）
    fut3 = build_future_unknown_annotations(ann, gts, "scene-ann", "k0", HELD, GRID, n_fut=3)
    assert fut3[0] is not None and fut3[1] is not None and fut3[2] is None


def test_chain_helpers(tmp_path):
    ann_p = _fake_ann(tmp_path, {"scene-x": ["a", "b", "c"]},
                      poses={"a": 0.0, "b": 0.4, "c": 0.8})
    ann = load_annotations(ann_p)
    assert prev_token(ann, "scene-x", "a") == ""
    assert prev_token(ann, "scene-x", "b") == "a"
    assert next_token(ann, "scene-x", "c") == ""
    T, R = scene_ego_pose(ann, "scene-x", "b")
    assert list(T) == [0.4, 0.0, 0.0] and R[0] == 1.0


# ---------------------------------------------------------------------------
# b) run_real --annotations：npz 产物 + val_split.json（scene 名前缀）+ 切分
# ---------------------------------------------------------------------------

def test_run_real_annotations_val_split(tmp_path):
    # 两 scene：scene-ann（val）2 帧可处理 + scene-other（train）1 帧 = 共 3 帧
    ann_p = _fake_ann(
        tmp_path,
        {"scene-ann": ["a0", "a1", "a2"], "scene-other": ["b0", "b1"]},
        poses={"a0": 0.5, "a1": 0.9, "a2": 1.7, "b0": 0.5, "b1": 0.9},
        val=["scene-ann"], train=["scene-other"],
    )
    _fake_gts(tmp_path, {
        "scene-ann": {"a0": {(80, 5, 2): HELD}, "a1": {(90, 5, 2): HELD},
                      "a2": {(100, 5, 2): HELD}},
        "scene-other": {"b0": {(40, 5, 2): HELD}, "b1": {(50, 5, 2): HELD}},
    })
    out = tmp_path / "out"
    ds.run_real(tmp_path / "gts", None, HELD, out, split="val",
                scene_filter=None, max_frames=None, t_hist=4, t_fut=1,
                annotations=str(ann_p))
    npzs = sorted(p.name for p in out.glob("*.npz"))
    # n_fut=1：a0（未来 a1）、a1（未来 a2）处理；a2 链尾跳过；b0 处理；b1 跳过
    assert npzs == ["scene-ann__a0.npz", "scene-ann__a1.npz", "scene-other__b0.npz"]
    # val_split.json：纯 scene 名（交集）
    vs = json.loads((out / "val_split.json").read_text(encoding="utf-8"))
    assert vs == ["scene-ann"]
    # 前缀切分：val 只含 scene-ann 的帧；train 反之
    train, val = load_dataset_dir(str(out))
    assert sorted(s.meta["scene_id"] for s in val) == ["scene-ann/a0", "scene-ann/a1"]
    assert [s.meta["scene_id"] for s in train] == ["scene-other/b0"]
    # 每个 npz 的 future_unknown_gt 存在（n_fut=1），且 a0 的 future（a1 标记 90）落点 91
    d = np.load(out / "scene-ann__a0.npz")
    assert d["future_unknown_gt"].shape == (1,) + tuple(GRID["grid_size"])
    assert d["future_unknown_gt"][0, 91, 5, 2] == 1 and d["future_unknown_gt"][0].sum() == 1


def test_load_dir_val_scene_prefix(tmp_path):
    # 伪造 dataset 产物目录：3 帧两 scene（real 命名 <scene>__<token>.npz）+ 纯 scene 名 val_split
    d = tmp_path / "ds"
    d.mkdir()
    for sc, toks in (("scene-a", ["t0", "t1"]), ("scene-b", ["t0"])):
        for t in toks:
            sem = np.zeros((4, 4, 4), dtype=np.int16)
            np.savez_compressed(d / f"{sc}__{t}.npz", semantics=sem,
                                mask_camera=np.ones_like(sem, dtype=bool),
                                unknown_gt=np.zeros_like(sem, dtype=bool))
    (d / "val_split.json").write_text(json.dumps(["scene-a"]), encoding="utf-8")
    train, val = load_dataset_dir(str(d))
    assert sorted(s.meta["scene_id"] for s in val) == ["scene-a/t0", "scene-a/t1"]
    assert [s.meta["scene_id"] for s in train] == ["scene-b/t0"]
    # 反例：val 全含 -> train 空
    (d / "val_split.json").write_text(json.dumps(["scene-a", "scene-b"]), encoding="utf-8")
    train2, val2 = load_dataset_dir(str(d))
    assert len(train2) == 0 and len(val2) == 3


# ---------------------------------------------------------------------------
# c) 无 --annotations：旧 nuScenes-box 路径回归不受影响
# ---------------------------------------------------------------------------

def test_run_real_without_annotations_old_path(tmp_path):
    gts = _fake_gts(tmp_path, {"scene-old": {
        "s0": {(5, 2, 2): HELD}, "s1": {(7, 2, 2): HELD}, "s2": {(9, 2, 2): HELD},
    }})
    nusc = tmp_path / "nusc"
    nusc.mkdir()
    poses = {"s0": 0.0, "s1": 0.4, "s2": 0.8}
    toks = list(poses)
    samples = [{"token": t, "prev": toks[i - 1] if i > 0 else "",
                "next": toks[i + 1] if i < 2 else "", "scene_token": "scene0",
                "data": {"LIDAR_TOP": f"sd_{t}"}} for i, t in enumerate(toks)]
    json.dump(samples, open(nusc / "sample.json", "w"))
    json.dump([{"token": f"sd_{t}", "sample_token": t, "channel": "LIDAR_TOP",
                "ego_pose_token": f"ego_{t}"} for t in toks],
              open(nusc / "sample_data.json", "w"))
    json.dump([{"token": f"ego_{t}", "translation": [poses[t], 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0]} for t in toks],
              open(nusc / "ego_pose.json", "w"))
    json.dump([{"token": f"a{i}", "sample_token": t, "category_token": "ct",
                "translation": [-1.2 + 0.4 * i, 0.0, 0.2], "size": [1.6, 0.6, 0.8],
                "rotation": [1.0, 0.0, 0.0, 0.0], "category_name": "vehicle.trailer"}
               for i, t in enumerate(("s1", "s2"))],
              open(nusc / "sample_annotation.json", "w"))
    json.dump([{"token": "ct", "name": "vehicle.trailer"}], open(nusc / "category.json", "w"))
    out = tmp_path / "out_old"
    ds.run_real(gts, nusc, HELD, out, split="val", scene_filter=None,
                max_frames=None, t_hist=4, t_fut=2, annotations=None)
    npzs = sorted(p.name for p in out.glob("*.npz"))
    # 旧路径行为：仅当未来帧数为 0 时跳过（s2 被跳）；s1 只有 1 帧未来也保留
    assert npzs == ["scene-old__s0.npz", "scene-old__s1.npz"]
    d0 = np.load(out / "scene-old__s0.npz")
    assert d0["future_unknown_gt"].shape == (2,) + tuple(GRID["grid_size"])
    assert d0["future_unknown_gt"].sum() > 0          # box 路径有未来未知
    d1 = np.load(out / "scene-old__s1.npz")
    assert d1["future_unknown_gt"].shape == (1,) + tuple(GRID["grid_size"])
    assert not (out / "val_split.json").exists()     # 旧路径不写 val_split